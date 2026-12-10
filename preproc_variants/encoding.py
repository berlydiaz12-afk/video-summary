"""Codificación de todos los miniclips de un video y variante con **un solo** proceso ffmpeg.

``preproc.storage.ClipWriter`` lanza un ffmpeg por miniclip; con cientos de miles de
miniclips, arrancar el proceso e inicializar x264 cuesta más que codificar 32 cuadros
de 224 × 224. ``StreamClipWriter`` mantiene un ffmpeg abierto por video y variante:

* recibe los miniclips seguidos por la tubería (RGB24, en orden 0, 1, 2…);
* fuerza un IDR cada 32 cuadros (``-force_key_frames`` + ``-forced-idr 1``), de modo que
  cada miniclip es una GOP cerrada que no referencia a sus vecinos;
* el muxer ``segment`` corta en esos IDR y escribe ``<id>_000.mp4``, ``<id>_001.mp4``…
  con marcas de tiempo desde 0 y ``+faststart``, igual que el resumen;
* x264 con ``threads`` hilos (1 por defecto): el paralelismo lo dan los trabajadores;
* un hilo escribe en la tubería mientras el proceso principal sigue decodificando.

Códec, crf, preset, ``yuv420p``, etiquetas BT.601, tamaño y fps de reproducción son los
del resumen; la sección ``salida`` del meta la escribe ``ClipWriter.commit`` (mismo
texto en ``salida.formato``). Al cerrar se comprueba en el ``stsz`` de cada mp4 que
tenga exactamente 32 cuadros.
"""

from __future__ import annotations

import math
import queue
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from preproc.ffmpeg_io import _BT601_TAGS, FfmpegError, FfmpegInfo, _rate, _tail
from preproc.storage import ClipWriter, OutputLayout, clip_filename
from preproc.structs import VideoFailed

ENCODER_THREADS = 1   # hilos de x264 por proceso codificador
QUEUE_CLIPS = 4       # miniclips en espera por codificador (~4,8 MB cada uno a 224 × 224)

_STOP = object()


class StreamClipWriter(ClipWriter):
    """``ClipWriter`` con un único ffmpeg por video (misma interfaz: ``write`` / ``commit`` / ``abort``).

    ``n_clips`` y ``fps`` (de reproducción, común a todos los miniclips) deben conocerse
    al crearlo: el muxer necesita los puntos de corte antes de empezar.
    """

    def __init__(self, layout: OutputLayout, video_id: str, ff: FfmpegInfo, *,
                 n_clips: int, frames_per_clip: int, fps: float,
                 crf: int = 18, preset: str = "medium", threads: int = ENCODER_THREADS) -> None:
        if not ff.has_libx264:
            raise FfmpegError("el ffmpeg instalado no tiene el codificador libx264, necesario para guardar los miniclips")
        if n_clips < 1 or frames_per_clip < 1:
            raise ValueError(f"n_clips = {n_clips}, frames_per_clip = {frames_per_clip}")
        super().__init__(layout, video_id, ff, crf=crf, preset=preset)
        self.n_clips, self.frames_per_clip = int(n_clips), int(frames_per_clip)
        self.fps, self.threads = float(fps), max(1, int(threads))
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr: Any = None
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=QUEUE_CLIPS)
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._written = 0
        self._clip_shape: tuple[int, ...] | None = None

    # ------------------------------------------------------------------ interfaz

    def write(self, index: int, frames: np.ndarray, fps: float) -> None:
        """Encola el miniclip ``index`` (en orden: 0, 1, 2, …); no espera a que se codifique."""
        if index != self._written:
            raise ValueError(f"se esperaba el miniclip {self._written}, llegó el {index}")
        if index >= self.n_clips:
            raise ValueError(f"{self.video_id}: se anunciaron {self.n_clips} miniclips, llegó el {index}")
        if not math.isclose(float(fps), self.fps, rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"{self.video_id}: fps de reproducción {fps} distinto del común {self.fps}")
        frames = np.ascontiguousarray(frames, dtype=np.uint8)
        if frames.ndim != 4 or frames.shape[0] != self.frames_per_clip or frames.shape[-1] != 3:
            raise ValueError(f"se esperaban ({self.frames_per_clip}, H, W, 3), forma recibida {frames.shape}")
        if self._clip_shape is None:
            self._clip_shape = frames.shape
            self._start(frames.shape[2], frames.shape[1])
        elif frames.shape != self._clip_shape:
            raise ValueError(f"forma {frames.shape} distinta de la de los miniclips anteriores {self._clip_shape}")
        self._raise_if_failed()
        self._queue.put(frames)
        self._written += 1

    def commit(self, meta: dict[str, Any]) -> None:
        """Cierra el codificador, comprueba los mp4 y publica la carpeta y el meta (``ClipWriter.commit``)."""
        if self._written != self.n_clips or self._clip_shape is None:
            raise ValueError(f"{self.video_id}: se escribieron {self._written} de {self.n_clips} miniclips")
        self._finish()
        sizes = []
        for k in range(self.n_clips):
            path = self.tmp_dir / clip_filename(self.video_id, k)
            if not path.is_file() or path.stat().st_size == 0:
                raise VideoFailed(f"el codificador no produjo {path.name}")
            samples = mp4_video_samples(path)
            if samples != [self.frames_per_clip]:
                raise VideoFailed(f"{path.name}: cuadros por pista {samples}, se esperaba [{self.frames_per_clip}]")
            sizes.append(path.stat().st_size)
        extra = len(list(self.tmp_dir.glob("*.mp4"))) - self.n_clips
        if extra:
            raise VideoFailed(f"el codificador produjo {extra} mp4 de más")
        # Lo que ClipWriter.commit necesita para escribir ``salida``.
        self.sizes = sizes
        self.rates = [self.fps] * self.n_clips
        self.shape = self._clip_shape
        meta["codificacion"] = {
            "modo": "un proceso libx264 por video y variante (muxer segment, IDR cada "
                    f"{self.frames_per_clip} cuadros)",
            "hilos_x264": self.threads,
        }
        super().commit(meta)

    def abort(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.kill()
        self._stop_thread()
        if self._proc is not None:
            self._proc.wait()
            self._proc = None
        self._close_stderr()
        super().abort()

    # ------------------------------------------------------------------ internos

    def _command(self, width: int, height: int) -> list[str]:
        t, n = self.frames_per_clip, self.n_clips
        # = clip_filename; '%' se duplica en toda la ruta porque el muxer la trata como plantilla.
        pattern = Path(str(self.tmp_dir).replace("%", "%%")) / (self.video_id.replace("%", "%%") + "_%03d.mp4")
        cmd = [self.ff.ffmpeg, "-hide_banner", "-v", "error", "-y",
               "-filter_threads", str(self.threads),
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-video_size", f"{width}x{height}",
               "-framerate", _rate(self.fps), "-i", "pipe:0",
               "-an", "-c:v", "libx264", "-preset", self.preset, "-crf", str(self.crf),
               "-threads", str(self.threads), "-pix_fmt", "yuv420p", *_BT601_TAGS,
               *self.ff.passthrough_args,   # ni duplicar ni descartar cuadros: n del IDR = 32·k exacto
               "-force_key_frames", f"expr:eq(mod(n,{t}),0)", "-forced-idr", "1",
               "-f", "segment", "-segment_format", "mp4",
               "-segment_format_options", "movflags=+faststart",
               "-reset_timestamps", "1", "-segment_start_number", "0",
               # Siempre se pasa la lista (también con N_V = 1): sin ella el muxer corta por
               # tiempo cada 2 s (segment_time por defecto) en cualquier IDR por cambio de escena.
               # El último valor (32·N_V) nunca se alcanza: solo hay cortes en 32, 64, …
               "-segment_frames", ",".join(str(t * k) for k in range(1, n + 1))]
        return [*cmd, str(pattern)]

    def _start(self, width: int, height: int) -> None:
        self._stderr = tempfile.TemporaryFile()
        self._proc = subprocess.Popen(self._command(width, height), stdin=subprocess.PIPE,
                                      stdout=subprocess.DEVNULL, stderr=self._stderr)
        self._thread = threading.Thread(target=self._feed, name=f"x264-{self.video_id}", daemon=True)
        self._thread.start()

    def _feed(self) -> None:
        """Hilo escritor: pasa cada miniclip a la tubería; tras un error sigue vaciando la cola."""
        assert self._proc is not None and self._proc.stdin is not None
        stdin = self._proc.stdin
        while True:
            item = self._queue.get()
            if item is _STOP:
                break
            if self._error is None:
                try:
                    stdin.write(memoryview(item).cast("B"))
                except BaseException as exc:  # noqa: BLE001 - se informa en el hilo principal
                    self._error = exc
        try:
            stdin.close()
        except BaseException as exc:  # noqa: BLE001
            if self._error is None:
                self._error = exc

    def _stop_thread(self) -> None:
        if self._thread is not None:
            self._queue.put(_STOP)
            self._thread.join()
            self._thread = None

    def _finish(self) -> None:
        self._stop_thread()
        assert self._proc is not None
        code = self._proc.wait()
        self._proc = None
        if code != 0 or self._error is not None:
            raise FfmpegError(f"no se pudo codificar {self.video_id}: código {code}; {self._stderr_tail()}")
        self._close_stderr()

    def _raise_if_failed(self) -> None:
        if self._error is not None or (self._proc is not None and self._proc.poll() not in (None, 0)):
            if self._proc is not None:
                self._proc.kill()
            self._stop_thread()
            code = self._proc.wait() if self._proc is not None else None
            self._proc = None
            raise FfmpegError(f"el codificador de {self.video_id} terminó (código {code}): {self._stderr_tail()}")

    def _stderr_tail(self) -> str:
        if self._stderr is None:
            return "(sin mensaje)"
        self._stderr.seek(0)
        return _tail(self._stderr.read().decode("utf-8", "replace"))

    def _close_stderr(self) -> None:
        if self._stderr is not None:
            self._stderr.close()
            self._stderr = None


def mp4_video_samples(path: str | Path) -> list[int]:
    """Cantidad de muestras (``stsz.sample_count``) de cada pista de un mp4, sin decodificar."""
    data = Path(path).read_bytes()
    counts: list[int] = []
    for typ, start, end in _boxes(data, 0, len(data)):
        if typ != b"moov":
            continue
        for ttyp, ts, te in _boxes(data, start, end):
            if ttyp != b"trak":
                continue
            stbl = _find(data, ts, te, (b"mdia", b"minf", b"stbl"))
            if stbl is None:
                continue
            for styp, ss, se in _boxes(data, *stbl):
                if styp == b"stsz" and se - ss >= 12:
                    counts.append(int.from_bytes(data[ss + 8:ss + 12], "big"))
    return counts


def _find(data: bytes, start: int, end: int, path: tuple[bytes, ...]) -> tuple[int, int] | None:
    for name in path:
        found = next(((s, e) for typ, s, e in _boxes(data, start, end) if typ == name), None)
        if found is None:
            return None
        start, end = found
    return start, end


def _boxes(data: bytes, start: int, end: int) -> Iterator[tuple[bytes, int, int]]:
    """Cajas ISO-BMFF en ``[start, end)``: ``(tipo, inicio del contenido, fin)``."""
    pos = start
    while pos + 8 <= end:
        size = int.from_bytes(data[pos:pos + 4], "big")
        typ = bytes(data[pos + 4:pos + 8])
        header = 8
        if size == 1:
            if pos + 16 > end:
                return
            size = int.from_bytes(data[pos + 8:pos + 16], "big")
            header = 16
        elif size == 0:
            size = end - pos
        if size < header or pos + size > end:
            return
        yield typ, pos + header, pos + size
        pos += size
