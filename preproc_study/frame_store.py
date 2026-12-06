"""Cuadros reales para mostrar, leídos con ffmpeg sobre la misma línea de tiempo a ``fps`` del análisis."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Iterable

import numpy as np

from preproc.ffmpeg_io import FfmpegInfo, _iter_raw_frames, _thread_args
from preproc.structs import VideoFailed, VideoInfo


class FrameStore:
    """Entrega cuadros RGB uint8 ``(alto, ancho, 3)`` de los índices pedidos.

    Usa el mismo ``fps=<fps>`` que la pasada de análisis, sin ``-ss``, para que el
    índice ``i`` sea exactamente el cuadro ``i`` de los procedimientos. El ancho es
    ``width`` y el alto respeta la proporción de pantalla (SAR y rotación).
    Cada pedido de cuadros nuevos decodifica el video desde el inicio, así que
    conviene pedir varios índices juntos (``get``).
    """

    def __init__(
        self,
        path: str | Path,
        ff: FfmpegInfo,
        fps: int,
        info: VideoInfo,
        n_frames: int,
        *,
        width: int = 320,
        threads: int = 0,
        max_cache: int = 4000,
        max_terms: int = 300,
    ) -> None:
        self.path = Path(path)
        self.ff = ff
        self.fps = fps
        self.n_frames = n_frames
        self.width = _even(width)
        self.height = _even(max(2, round(self.width / info.display_aspect)))
        self.threads = threads
        self.max_cache = max_cache
        self.max_terms = max_terms
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def get(self, indices: Iterable[int]) -> np.ndarray:
        """Cuadros ``(len(indices), alto, ancho, 3)`` en el orden pedido."""
        idx = [int(i) for i in indices]
        if not idx:
            return np.empty((0, self.height, self.width, 3), dtype=np.uint8)
        bad = [i for i in idx if not 0 <= i < self.n_frames]
        if bad:
            raise IndexError(f"índices fuera de la línea de tiempo [0, {self.n_frames}): {bad[:5]}")
        missing = sorted({i for i in idx if i not in self._cache})
        if missing:
            self._load(missing)
        for i in idx:
            self._cache.move_to_end(i)
        out = np.stack([self._cache[i] for i in idx])
        self._evict()
        return out

    def frame(self, index: int) -> np.ndarray:
        return self.get([index])[0]

    def prefetch(self, indices: Iterable[int]) -> None:
        """Carga en una sola pasada los cuadros que se usarán después."""
        missing = sorted({int(i) for i in indices if 0 <= int(i) < self.n_frames} - set(self._cache))
        if missing:
            self._load(missing)
            self._evict()

    def _load(self, indices: list[int]) -> None:
        for batch in _batches(indices, self.max_terms):
            expr = select_expr(batch)
            vf = (f"fps={self.fps},select='{expr}',"
                  f"scale={self.width}:{self.height}:flags=area,format=rgb24")
            cmd = [self.ff.ffmpeg, "-nostdin", "-hide_banner", "-v", "error",
                   *_thread_args(self.threads, complex_graph=False),
                   "-i", str(self.path), "-an", "-sn", "-dn", "-vf", vf,
                   *self.ff.passthrough_args, "-frames:v", str(len(batch)),
                   "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
            got = 0
            for chunk in _iter_raw_frames(cmd, (self.height, self.width, 3), 64):
                for frame in chunk:
                    if got >= len(batch):
                        raise VideoFailed("ffmpeg devolvió más cuadros de los pedidos")
                    self._cache[batch[got]] = frame.copy()
                    got += 1
            if got != len(batch):
                raise VideoFailed(f"ffmpeg devolvió {got} de {len(batch)} cuadros pedidos")

    def _evict(self) -> None:
        while len(self._cache) > self.max_cache:
            self._cache.popitem(last=False)


def select_expr(indices: list[int]) -> str:
    """Expresión de ``select`` para índices ordenados: tramos contiguos como ``between``."""
    terms = [f"between(n,{a},{b})" if b > a else f"eq(n,{a})" for a, b in _runs(indices)]
    return f"gt({'+'.join(terms)},0)"


def _runs(indices: list[int]) -> list[tuple[int, int]]:
    """Tramos contiguos ``[a, b]`` (inclusive) de una lista ordenada sin repetidos."""
    runs: list[tuple[int, int]] = []
    for i in indices:
        if runs and i == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], i)
        else:
            runs.append((i, i))
    return runs


def _batches(indices: list[int], max_terms: int) -> list[list[int]]:
    """Divide los índices para que cada expresión tenga a lo sumo ``max_terms`` tramos."""
    batches: list[list[int]] = []
    current: list[int] = []
    terms = 0
    for a, b in _runs(indices):
        if terms == max_terms:
            batches.append(current)
            current, terms = [], 0
        current.extend(range(a, b + 1))
        terms += 1
    if current:
        batches.append(current)
    return batches


def _even(x: int) -> int:
    x = int(x)
    return x if x % 2 == 0 else x + 1
