"""Entrada de Swin: cuadro original → size × size y comprobación contra el cuadro de análisis."""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import numpy as np

from preproc.ffmpeg_io import luma

from .imaging import GREEN, RED, as_rgb, grid, hconcat, labeled, resize_to, vconcat
from .views_common import frame_tile, timecode, with_title

if TYPE_CHECKING:
    from .study import VideoStudy


def show(study: "VideoStudy", max_clips: int = 3, clips: Sequence[int] | None = None,
         per_row: int = 8, thumb: int = 112, videos: bool = False) -> None:
    """Por miniclip: original | salida size×size | gris de análisis | luminancia de la salida
    (deben coincidir), y debajo los T cuadros tal como los recibe Swin."""
    si = study.swin_input
    order = list(clips) if clips is not None else list(range(min(max_clips, len(si.clips))))
    for k in order:
        sc = si.clips[k]
        if sc.frames is None:
            continue  # cuadros no conservados en memoria (keep_frames)
        study.display.image(_clip_image(study, k, per_row, thumb), f"swin_{k:03d}")
        if videos and sc.path is not None:
            study.display.video(sc.path)


def _clip_image(study: "VideoStudy", k: int, per_row: int, thumb: int) -> np.ndarray:
    si, cfg = study.swin_input, study.cfg
    sc = si.clips[k]
    frames = sc.frames
    S = cfg.output.size
    first = sc.clip.frame_indices[0]
    color = GREEN if sc.alignment_error <= si.tolerance else RED

    original = frame_tile(study, first, [f"original #{first}", f"t={timecode(first, cfg.fps)}"])
    out = labeled(frames[0], [f"salida {S}x{S}", cfg.output.resize_mode], border=color, thickness=2)
    ref = labeled(_analysis_region(study, first, S), ["gris de analisis", "(mismo indice)"])
    ext = labeled(as_rgb(luma(frames[0])), ["luminancia de la salida", (f"error {sc.alignment_error:.2f}", color)])
    top = hconcat([original, out, ref, ext], pad=10)

    tiles = [labeled(resize_to(f, thumb, thumb), [f"{j}: #{i}"], border=color, thickness=2)
             for j, (f, i) in enumerate(zip(frames, sc.clip.frame_indices))]
    strip = grid(tiles, cols=per_row, pad=3)

    T = len(frames)
    stats = ", ".join(f"{n} {m:+.2f}/{s:.2f}" for n, m, s in zip("RGB", sc.norm_mean, sc.norm_std))
    return with_title(vconcat([top, strip], pad=10),
                      f"Entrada de Swin, miniclip {k}: {T} cuadros {S}x{S} "
                      f"(r={sc.stride if sc.stride is not None else 'variable'})"
                      + (f" -> {sc.path.name}" if sc.path is not None else ""),
                      f"{si.scale_filter}; alineacion con el analisis: error {sc.alignment_error:.2f} "
                      f"(tolerancia {si.tolerance:g})",
                      f"tras normalizar (media/desv por canal): {stats}; tensor (3, {T}, {S}, {S})",
                      color=color)


def _analysis_region(study: "VideoStudy", index: int, size: int) -> np.ndarray:
    """Parte del gris de análisis que corresponde a la región visible de la salida, a ``size × size``."""
    g = study.decoding.gray[index]
    h, w = g.shape
    y0, y1, x0, x1 = study.swin_input.region
    r0, c0 = int(round(y0 * h)), int(round(x0 * w))
    r1, c1 = max(int(round(y1 * h)), r0 + 1), max(int(round(x1 * w)), c0 + 1)
    return resize_to(as_rgb(g[r0:r1, c0:c1]), size, size, nearest=True)
