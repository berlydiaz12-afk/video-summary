"""``VideoStudy``: el resumen de ``preproc`` sobre un solo video, procedimiento por procedimiento.

Cada ``run_*`` llama a las mismas funciones que ``preproc.process_video``, guarda el
resultado, describe lo que hizo y (con ``show=True``) muestra los cuadros
involucrados. Volver a ejecutar un procedimiento invalida los siguientes.
"""
from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from preproc.config import Config
from preproc.detector import ShotDetector
from preproc.ffmpeg_io import FfmpegInfo, check_ffmpeg, decode_analysis, encode_clip, probe
from preproc.filtering import filter_frames, frame_differences, frame_stats
from preproc.normalize import normalize, scale_filter, visible_region
from preproc.phash import hamming_array
from preproc.pipeline import alignment_error, clip_stride, iter_miniclip_frames
from preproc.redundancy import filter_redundant, signature_offsets, window_signatures
from preproc.selection import plan_miniclips
from preproc.shots import candidate_windows, probs_to_shots, short_shot_windows
from preproc.storage import clip_filename
from preproc.structs import Segment, Shot, VideoFailed, true_runs

from . import (
    phash_view,
    views_decoding,
    views_filtering,
    views_miniclips,
    views_redundancy,
    views_shots,
    views_swin,
)
from .frame_store import FrameStore
from .notebook import Display
from .results import (
    REASON_BLANK,
    REASON_STATIC,
    Comparison,
    DecodingResult,
    FrameFilteringResult,
    MiniclipsResult,
    RedundancyRemovalResult,
    RemovedRun,
    ShotDetectionResult,
    SwinClip,
    SwinInputResult,
    Transition,
)

PROCEDURES = ("decoding", "frame_filtering", "shot_detection", "redundancy_removal", "miniclips", "swin_input")


class VideoStudy:
    """Estudio de un video.

    Parámetros:
        path: video a estudiar.
        cfg: configuración de ``preproc`` (``load_config``) con θ_L, θ_σ, θ_E y θ_H.
        detector: ``TransNetDetector`` ya cargado; si es None se crea al detectar tomas.
        device: dispositivo para el detector creado aquí (None = ``cuda:0`` si hay, si no ``cpu``).
        display_width: ancho de los cuadros reales que se muestran (el alto respeta la proporción).
        save_dir: si se indica, cada imagen se guarda como PNG junto con ``reporte.md``.
    """

    def __init__(
        self,
        path: str | Path,
        cfg: Config,
        detector: ShotDetector | None = None,
        *,
        ff: FfmpegInfo | None = None,
        device: str | None = None,
        threads: int = 0,
        display_width: int = 320,
        save_dir: str | Path | None = None,
    ) -> None:
        f, s = cfg.filter, cfg.summary
        missing = [name for name, v in (("filter.luma_threshold", f.luma_threshold),
                                        ("filter.std_threshold", f.std_threshold),
                                        ("filter.static_threshold", f.static_threshold),
                                        ("summary.hamming_threshold", s.hamming_threshold)) if v is None]
        if missing:
            raise ValueError("faltan umbrales en la configuración: " + ", ".join(missing))
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"no existe el video: {self.path}")
        self.cfg = cfg
        self.ff = ff or check_ffmpeg(cfg.ffmpeg.ffmpeg, cfg.ffmpeg.ffprobe)
        self.threads = threads
        self.display_width = display_width
        self.display = Display(save_dir)
        self._detector = detector
        self._device = device
        self.frames: FrameStore | None = None
        self.decoding: DecodingResult | None = None
        self.frame_filtering: FrameFilteringResult | None = None
        self.shot_detection: ShotDetectionResult | None = None
        self.redundancy_removal: RedundancyRemovalResult | None = None
        self.miniclips: MiniclipsResult | None = None
        self.swin_input: SwinInputResult | None = None

    # ------------------------------------------------------------------ procedimientos

    def run_decoding(self, show: bool = True, **view: Any) -> DecodingResult:
        """Decodificación: ffprobe + pasada de análisis a ``fps`` (gris de baja resolución y 48×27)."""
        t = perf_counter()
        info = probe(self.path, self.ff)
        analysis = decode_analysis(self.path, self.ff, self.cfg, info, self.threads)
        if len(analysis.gray) == 0:
            raise VideoFailed(f"ffmpeg no devolvió cuadros a {self.cfg.fps} fps")
        self.decoding = DecodingResult(info, analysis.gray, analysis.rgb48, self.cfg.fps, perf_counter() - t)
        self.frames = FrameStore(self.path, self.ff, self.cfg.fps, info, len(analysis.gray),
                                 width=self.display_width, threads=self.threads)
        self._invalidate_after("decoding")
        self.display.markdown(views_decoding.describe(self))
        if show:
            self.show_decoding(**view)
        return self.decoding

    def run_frame_filtering(self, show: bool = True, **view: Any) -> FrameFilteringResult:
        """Filtrado de cuadros: negros/uniformes y pantallas fijas → segmentos."""
        d = self._need("decoding")
        t = perf_counter()
        filt = filter_frames(d.gray, self.cfg.filter)
        elapsed = perf_counter() - t
        mean, std = frame_stats(d.gray)
        diff = frame_differences(d.gray)
        runs = [RemovedRun(a, b, REASON_BLANK) for a, b in true_runs(filt.blank)]
        runs += [RemovedRun(a, b, REASON_STATIC) for a, b in true_runs(filt.static)]
        runs.sort(key=lambda r: (r.start, r.reason))
        self.frame_filtering = FrameFilteringResult(filt, mean, std, diff, runs, elapsed)
        self._invalidate_after("frame_filtering")
        self.display.markdown(views_filtering.describe(self))
        if show:
            self.show_frame_filtering(**view)
        return self.frame_filtering

    def run_shot_detection(self, show: bool = True, **view: Any) -> ShotDetectionResult:
        """Detección de tomas: TransNet V2 por segmento → tomas → ventanas candidatas."""
        d = self._need("decoding")
        ffr = self._need("frame_filtering")
        sc = self.cfg.summary
        L, T = sc.window_length, sc.frames_per_clip
        t = perf_counter()
        segments = ffr.segments
        detector = self._get_detector()
        probs = detector.predict_segments([d.rgb48[s.start:s.end] for s in segments]) if segments else []
        threshold = self.cfg.transnet.threshold
        shots = probs_to_shots(segments, probs, threshold)
        windows = candidate_windows(shots, L)
        short = short_shot_windows(shots, T, L) if sc.short_shot_windows else []
        elapsed = perf_counter() - t
        line = np.full(d.n_frames, np.nan, dtype=np.float32)
        for seg, p in zip(segments, probs):
            line[seg.start:seg.end] = p
        transitions = _transitions(segments, probs, shots, threshold)
        self.shot_detection = ShotDetectionResult(probs, line, shots, windows, short, transitions,
                                                  L, T, sc.short_shot_windows, elapsed)
        self._invalidate_after("shot_detection")
        self.display.markdown(views_shots.describe(self))
        if show:
            self.show_shot_detection(**view)
        return self.shot_detection

    def run_redundancy_removal(self, show: bool = True, **view: Any) -> RedundancyRemovalResult:
        """Eliminación de redundancia: pHash de cada ventana contra la última conservada de su toma."""
        d = self._need("decoding")
        sd = self._need("shot_detection")
        sc = self.cfg.summary
        t = perf_counter()
        red = filter_redundant(sd.windows, d.gray, sc)
        elapsed = perf_counter() - t
        offsets = signature_offsets(sc.window_length, sc.phash_step)
        sigs = window_signatures(d.gray, sd.windows, sc.window_length, sc.phash_step)
        comparisons = _comparisons(sd.windows, sigs, offsets, sc.hamming_threshold)
        kept_logged = [c.candidate for c in comparisons if c.kept]
        if kept_logged != list(red.kept):
            raise RuntimeError("el registro de comparaciones no coincide con preproc.filter_redundant")
        n_win = len(sd.windows)
        short_kept = list(range(n_win, n_win + len(sd.short_windows)))
        self.redundancy_removal = RedundancyRemovalResult(
            offsets=offsets, signatures=sigs, comparisons=comparisons,
            kept=list(red.kept) + short_kept, discarded=[x.candidate for x in red.discarded],
            short_kept=short_kept, threshold=float(sc.hamming_threshold), seconds=elapsed,
        )
        self._invalidate_after("redundancy_removal")
        self.display.markdown(views_redundancy.describe(self))
        if show:
            self.show_redundancy_removal(**view)
        return self.redundancy_removal

    def run_miniclips(self, show: bool = True, **view: Any) -> MiniclipsResult:
        """Miniclips: cada candidata conservada → T índices con separación r (o respaldo N = 0)."""
        d = self._need("decoding")
        sd = self._need("shot_detection")
        rr = self._need("redundancy_removal")
        t = perf_counter()
        sel = plan_miniclips(sd.all_candidates, rr.kept, sd.shots, d.gray, self.cfg.summary)
        self.miniclips = MiniclipsResult(sel.miniclips, sel.case, perf_counter() - t)
        self._invalidate_after("miniclips")
        self.display.markdown(views_miniclips.describe(self))
        if show:
            self.show_miniclips(**view)
        return self.miniclips

    def run_swin_input(
        self,
        show: bool = True,
        *,
        clips_dir: str | Path | None = None,
        keep_frames: int | None = None,
        **view: Any,
    ) -> SwinInputResult:
        """Entrada de Swin: extracción a ``size × size``, verificación de alineación y normalización.

        ``clips_dir``: escribe cada miniclip como .mp4 (mismo formato que ``preproc``).
        ``keep_frames``: conserva en memoria los cuadros de los primeros N miniclips (None = todos).
        """
        d = self._need("decoding")
        mc = self._need("miniclips")
        cfg = self.cfg
        t = perf_counter()
        info = d.info
        region = visible_region(cfg.output, info.display_aspect)
        vf = scale_filter(cfg.output, info.display_aspect)
        out_dir = Path(clips_dir) if clips_dir is not None else None
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
        clips: list[SwinClip] = []
        for k, frames in iter_miniclip_frames(self.path, self.ff, cfg, info, mc.miniclips, self.threads):
            clip = mc.miniclips[k]
            idx = np.asarray(clip.frame_indices, dtype=np.int64)
            err = alignment_error(frames, d.gray[idx], region)
            x = normalize(frames, cfg.output.mean, cfg.output.std)
            stride = clip_stride(clip)
            path = None
            if out_dir is not None:
                path = out_dir / clip_filename(self.path.stem, k)
                encode_clip(frames, path, cfg.fps / (stride or cfg.summary.stride), self.ff,
                            crf=cfg.output.crf, preset=cfg.output.preset)
            keep = keep_frames is None or k < keep_frames
            clips.append(SwinClip(
                order=k, clip=clip, stride=stride, alignment_error=err,
                norm_mean=tuple(float(v) for v in x.mean(axis=(0, 1, 2))),
                norm_std=tuple(float(v) for v in x.std(axis=(0, 1, 2))),
                frames=frames.copy() if keep else None, path=path,
            ))
            del x
        warnings = []
        result = SwinInputResult(clips, vf, region, cfg.analysis.alignment_tolerance, perf_counter() - t, warnings)
        if result.alignment_max > result.tolerance:
            warnings.append(f"posible desalineación entre pasadas: error {result.alignment_max:.2f} > "
                            f"tolerancia {result.tolerance:.2f}")
        self.swin_input = result
        self.display.markdown(views_swin.describe(self))
        if show:
            self.show_swin_input(**view)
        return result

    def run_all(self, show: bool = True, **swin: Any) -> None:
        self.run_decoding(show)
        self.run_frame_filtering(show)
        self.run_shot_detection(show)
        self.run_redundancy_removal(show)
        self.run_miniclips(show)
        self.run_swin_input(show, **swin)
        self.summary()

    # ------------------------------------------------------------------ vistas

    def show_decoding(self, **kw: Any) -> None:
        self._need("decoding")
        views_decoding.show(self, **kw)

    def show_frame_filtering(self, **kw: Any) -> None:
        self._need("frame_filtering")
        views_filtering.show(self, **kw)

    def show_removed_run(self, run: int, **kw: Any) -> None:
        """Todos los cuadros de un tramo eliminado (índice en ``frame_filtering.runs``)."""
        self._need("frame_filtering")
        views_filtering.show_run(self, run, **kw)

    def show_shot_detection(self, **kw: Any) -> None:
        self._need("shot_detection")
        views_shots.show(self, **kw)

    def show_shot(self, shot: int, **kw: Any) -> None:
        """Una toma en detalle: sus ventanas, el sobrante descartado y la candidata corta."""
        self._need("shot_detection")
        views_shots.show_shot(self, shot, **kw)

    def show_transition(self, transition: int, **kw: Any) -> None:
        """Todos los cuadros de una transición, con su probabilidad y la entrada 48×27 de TransNet."""
        self._need("shot_detection")
        views_shots.show_transition(self, transition, **kw)

    def show_redundancy_removal(self, **kw: Any) -> None:
        self._need("redundancy_removal")
        views_redundancy.show(self, **kw)

    def show_comparison(self, candidate: int, **kw: Any) -> None:
        """Una comparación del filtro de redundancia (índice de la ventana candidata)."""
        self._need("redundancy_removal")
        views_redundancy.show_comparison(self, candidate, **kw)

    def show_phash(self, frame: int, other: int | None = None) -> None:
        """Cálculo del pHash de un cuadro, etapa por etapa; con ``other``, la comparación entre ambos."""
        self._need("decoding")
        phash_view.show(self, frame, other)

    def show_miniclips(self, **kw: Any) -> None:
        self._need("miniclips")
        views_miniclips.show(self, **kw)

    def show_swin_input(self, **kw: Any) -> None:
        self._need("swin_input")
        views_swin.show(self, **kw)

    def show_frames(self, indices: Sequence[int], cols: int = 6) -> None:
        """Cuadros arbitrarios de la línea de tiempo con su estado en cada procedimiento."""
        self._need("decoding")
        views_decoding.show_frames(self, indices, cols)

    # ------------------------------------------------------------------ resumen

    def summary(self) -> dict[str, Any]:
        """Cuadros y conteos tras cada procedimiento (mismos campos que el JSON de ``preproc``)."""
        d = self._need("decoding")
        ffr, sd, rr, mc = self.frame_filtering, self.shot_detection, self.redundancy_removal, self.miniclips
        T = self.cfg.summary.frames_per_clip
        frames: dict[str, Any] = {"decodificacion": d.n_frames}
        counts: dict[str, Any] = {}
        if ffr is not None:
            frames.update(negros_uniformes=ffr.filt.n_blank, pantalla_fija=ffr.filt.n_static,
                          eliminados_filtrado=ffr.filt.n_removed, filtrado=ffr.filt.n_kept)
            counts["segmentos"] = len(ffr.segments)
        if sd is not None:
            n3 = sum(s.length for s in sd.shots)
            frames.update(transicion=ffr.filt.n_kept - n3, tomas=n3,
                          en_ventanas=sum(w.length for w in sd.all_candidates))
            counts.update(tomas=len(sd.shots), ventanas_candidatas=len(sd.all_candidates),
                          tomas_cortas_candidatas=len(sd.short_windows))
        if rr is not None:
            frames["en_ventanas_conservadas"] = sum(sd.all_candidates[i].length for i in rr.kept)
            counts.update(ventanas_conservadas=len(rr.kept), ventanas_descartadas=len(rr.discarded))
        if mc is not None:
            frames.update(miniclips=len(mc.miniclips) * T, miniclips_unicos=mc.n_unique)
            counts.update(miniclips=len(mc.miniclips), respaldo=mc.case)
        self.display.markdown("### Resumen del video")
        self.display.table(["etapa", "cuadros", "% de la decodificación"],
                           [[k, v, f"{100 * v / d.n_frames:.1f} %"] for k, v in frames.items()])
        self.display.table(["conteo", "valor"], [[k, v] for k, v in counts.items()])
        return {"cuadros": frames, "conteos": counts}

    # ------------------------------------------------------------------ internos

    def _need(self, name: str) -> Any:
        value = getattr(self, name)
        if value is None:
            raise RuntimeError(f"primero ejecute run_{name}()")
        return value

    def _invalidate_after(self, name: str) -> None:
        for later in PROCEDURES[PROCEDURES.index(name) + 1:]:
            setattr(self, later, None)

    def _get_detector(self) -> ShotDetector:
        if self._detector is None:
            from preproc.transnet import TransNetDetector

            device = self._device
            if device is None:
                import torch

                device = "cuda:0" if torch.cuda.is_available() else "cpu"
            self._detector = TransNetDetector(self.cfg.transnet, device=device)
        return self._detector


def _transitions(segments: Sequence[Segment], probs: Sequence[np.ndarray], shots: Sequence[Shot],
                 threshold: float) -> list[Transition]:
    by_end = {(s.segment, s.end): s.index for s in shots}
    by_start = {(s.segment, s.start): s.index for s in shots}
    out: list[Transition] = []
    for si, (seg, p) in enumerate(zip(segments, probs)):
        p = np.asarray(p)
        for a, b in true_runs(p > threshold):
            start, end = seg.start + a, seg.start + b
            out.append(Transition(start, end, si, by_end.get((si, start)), by_start.get((si, end)),
                                  float(p[a:b].max())))
    return out


def _comparisons(windows: Sequence, sigs: np.ndarray, offsets: np.ndarray, threshold: float) -> list[Comparison]:
    """Repite la regla de ``filter_redundant`` registrando también las distancias por posición."""
    out: list[Comparison] = []
    last_kept: dict[int, int] = {}
    for i, w in enumerate(windows):
        positions = tuple(int(w.start + o) for o in offsets)
        ref = last_kept.get(w.shot)
        if ref is None:
            out.append(Comparison(i, None, w.shot, positions, (), (), None, True))
            last_kept[w.shot] = i
            continue
        per = hamming_array(sigs[i], sigs[ref])
        dist = float(per.mean())
        kept = dist > threshold
        ref_pos = tuple(int(windows[ref].start + o) for o in offsets)
        out.append(Comparison(i, ref, w.shot, positions, ref_pos, tuple(int(v) for v in per), dist, kept))
        if kept:
            last_kept[w.shot] = i
    return out
