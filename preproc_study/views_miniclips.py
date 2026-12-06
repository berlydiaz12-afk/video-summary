"""Miniclips: los T cuadros reales de cada miniclip, en orden temporal."""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import numpy as np

from preproc.pipeline import clip_stride
from preproc.selection import FALLBACK_EMPTY, KIND_LONGEST, KIND_SHORT

from .imaging import GREEN, ORANGE, PURPLE, grid
from .views_common import frame_tiles, timecode, with_title

if TYPE_CHECKING:
    from .study import VideoStudy

KIND_COLORS = {KIND_SHORT: PURPLE, KIND_LONGEST: ORANGE}


def show(study: "VideoStudy", max_clips: int = 6, clips: Sequence[int] | None = None,
         thumb_width: int = 120, per_row: int = 8) -> None:
    """Una imagen por miniclip: sus T cuadros reales con su posición j y su índice en la línea de tiempo."""
    mc = study.miniclips
    order = list(clips) if clips is not None else list(range(min(max_clips, len(mc.miniclips))))
    for k in order:
        study.display.image(miniclip_sheet(study, k, thumb_width, per_row), f"miniclip_{k:03d}")


def miniclip_sheet(study: "VideoStudy", k: int, thumb_width: int = 120, per_row: int = 8) -> np.ndarray:
    mc, sd, fps = study.miniclips, study.shot_detection, study.cfg.fps
    T = study.cfg.summary.frames_per_clip
    c = mc.miniclips[k]
    color = KIND_COLORS.get(c.kind, GREEN)
    stride = clip_stride(c)
    idx = list(c.frame_indices)
    tiles = frame_tiles(study, idx, [[f"{j}: #{i}", f"t={timecode(i, fps)}"] for j, i in enumerate(idx)],
                        [color] * len(idx), width=thumb_width)
    window = f"ventana {c.candidate_index}" if c.candidate_index is not None else "sin ventana"
    if mc.case == FALLBACK_EMPTY:
        how = (f"respaldo N=0: ninguna candidata sobrevivio; {T} cuadros repartidos en la toma mas larga "
               f"({sd.shots[c.shot].length} cuadros)")
    elif stride is not None:
        how = f"{T} cuadros, 1 de cada r={stride} desde #{c.start}: {T * stride / fps:.2f} s reales"
    else:
        how = f"{T} cuadros"
    return with_title(grid(tiles, cols=per_row, pad=3),
                      f"Miniclip {k} de {len(mc.miniclips)}: {window}, {c.kind}, toma {c.shot}, "
                      f"t={timecode(c.start, fps)}",
                      f"{how}; movimiento m_j={c.motion:.3f}",
                      color=color)
