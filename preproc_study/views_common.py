"""Piezas compartidas por las vistas: miniaturas de cuadros reales con su etiqueta."""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import numpy as np

from .imaging import Line, as_rgb, labeled, resize_to, resize_to_width, title, vconcat

if TYPE_CHECKING:
    from .study import VideoStudy


def timecode(index: int, fps: int) -> str:
    s = index / fps
    mm, ss = divmod(s, 60)
    return f"{int(mm):02d}:{ss:05.2f}"


def frame_tiles(
    study: "VideoStudy",
    indices: Sequence[int],
    labels: Sequence[Sequence[Line]],
    borders: Sequence[tuple[int, int, int] | None] | None = None,
    width: int | None = None,
) -> list[np.ndarray]:
    """Cuadros reales (lectura en una sola pasada) con encabezado y borde."""
    frames = study.frames.get(indices)
    out = []
    for k, frame in enumerate(frames):
        img = frame if width is None else resize_to_width(frame, width)
        border = borders[k] if borders is not None else None
        out.append(labeled(img, labels[k], border=border))
    return out


def frame_tile(study: "VideoStudy", index: int, lines: Sequence[Line],
               border: tuple[int, int, int] | None = None, width: int | None = None) -> np.ndarray:
    return frame_tiles(study, [index], [lines], [border], width)[0]


def analysis_gray_tile(study: "VideoStudy", index: int, lines: Sequence[Line], width: int | None = None) -> np.ndarray:
    """Gris de análisis (p. ej. 64×36) ampliado sin suavizar, para ver lo que realmente se midió."""
    g = study.decoding.gray[index]
    w = width or study.frames.width
    h = max(1, round(g.shape[0] * w / g.shape[1]))
    return labeled(resize_to(as_rgb(g), w, h, nearest=True), lines)


def transnet_tile(study: "VideoStudy", index: int, lines: Sequence[Line], width: int | None = None) -> np.ndarray:
    """Entrada de TransNet V2 (48×27 RGB) ampliada sin suavizar."""
    x = study.decoding.rgb48[index]
    w = width or study.frames.width
    h = max(1, round(x.shape[0] * w / x.shape[1]))
    return labeled(resize_to(x, w, h, nearest=True), lines)


def spaced_extremes(values: np.ndarray, mask: np.ndarray, k: int, min_gap: int, largest: bool = False) -> list[int]:
    """Hasta ``k`` índices con los valores más extremos dentro de ``mask``, separados al menos ``min_gap``."""
    idx = np.flatnonzero(mask)
    if idx.size == 0 or k <= 0:
        return []
    v = values[idx]
    order = idx[np.argsort(-v if largest else v, kind="stable")]
    chosen: list[int] = []
    for i in order:
        if all(abs(int(i) - c) >= min_gap for c in chosen):
            chosen.append(int(i))
            if len(chosen) == k:
                break
    return chosen


def pick_three(start: int, end: int) -> list[int]:
    """Primer, medio y último cuadro de ``[start, end)`` (sin repetir)."""
    return sorted({start, (start + end - 1) // 2, end - 1})


def shown_note(shown: int, total: int, what: str) -> str:
    """Texto corto para el título de una imagen: ``(3 de 10 tramos)``."""
    return f"({shown} de {total} {what})" if shown < total else f"({total} {what})"


def with_title(body: np.ndarray, *lines: str, color: tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    """Antepone a la imagen una o más franjas de título (la primera más grande)."""
    width = body.shape[1]
    bars = [title(line, width, font_scale=0.55 if k == 0 else 0.42, color=color if k == 0 else (0, 0, 0))
            for k, line in enumerate(lines) if line]
    return vconcat([*bars, body], pad=0) if bars else body
