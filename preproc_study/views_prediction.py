"""Predicción de Video Swin: cada miniclip por separado y el promedio que decide el video.

Una sola imagen: una fila por miniclip (algunos de sus cuadros 224×224 tal como entran al modelo y una
barra con su probabilidad de la clase positiva) y, al final, la barra del promedio con la decisión.
No depende de torch: recibe los cuadros y las probabilidades ya calculadas (``vswin.predict_clips``).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import cv2
import numpy as np

from .imaging import BLACK, BLUE, FONT, GRAY, ORANGE, ascii_text, hconcat, labeled, resize_to, vconcat
from .views_common import timecode, with_title

if TYPE_CHECKING:
    from .study import VideoStudy

BAR_W = 320


def show(study: "VideoStudy", clips: np.ndarray, clip_probs: np.ndarray, threshold: float = 0.5,
         class_names: Sequence[str] = ("no_explicito", "explicito"), frames_shown: int = 4,
         thumb: int = 96) -> None:
    """``clips``: uint8 (K, T, 224, 224, 3), los miniclips que recibió el modelo, en orden.
    ``clip_probs``: (K, 2) probabilidades por miniclip (columna 1 = clase positiva)."""
    P = np.asarray(clip_probs, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 2:
        raise ValueError(f"se esperaban probabilidades (K, 2), llegó {P.shape}")
    if len(clips) != len(P):
        raise ValueError(f"{len(clips)} miniclips pero {len(P)} predicciones")
    p = P[:, 1]
    mean = float(p.mean())
    label = int(mean > threshold)
    neg, pos = (ascii_text(c) for c in class_names)

    rows = [_clip_row(study, k, clips[k], float(p[k]), threshold, pos, neg, frames_shown, thumb)
            for k in range(len(p))]
    body = vconcat([*rows, _mean_row(p, mean, threshold, label, pos, neg, rows[0].shape[1])], pad=10)
    decision = pos if label else neg
    study.display.image(
        with_title(body,
                   f"Prediccion de Video Swin: {len(p)} miniclips -> promedio p({pos}) = {mean:.3f} "
                   f"-> {decision}",
                   f"Cada miniclip ({clips.shape[1]} cuadros {clips.shape[3]}x{clips.shape[2]}) pasa por el "
                   f"mismo modelo y da p({pos}).",
                   f"La prediccion del video es el promedio de las {len(p)} probabilidades; "
                   f"{pos} si el promedio > {threshold:g}.",
                   color=_class_color(label)),
        "prediccion")


def _clip_row(study: "VideoStudy", k: int, clip: np.ndarray, p: float, threshold: float, pos: str, neg: str,
              frames_shown: int, thumb: int) -> np.ndarray:
    T = len(clip)
    picks = np.linspace(0, T - 1, frames_shown).round().astype(int)
    color = _class_color(int(p > threshold))
    tiles = [labeled(resize_to(clip[j], thumb, thumb), [f"cuadro {j}"], border=color, thickness=2) for j in picks]
    strip = hconcat(tiles, pad=3)
    head = f"Miniclip {k}"
    mc = study.miniclips.miniclips[k] if study.miniclips is not None and k < len(study.miniclips.miniclips) else None
    if mc is not None:
        head += f"  t={timecode(mc.start, study.cfg.fps)}  toma {mc.shot}"
    bar = _bar(p, threshold, BAR_W, strip.shape[0], f"p({pos}) = {p:.3f}",
               f"-> {pos if p > threshold else neg}")
    return with_title(hconcat([strip, bar], pad=10), head, color=color)


def _mean_row(p: np.ndarray, mean: float, threshold: float, label: int, pos: str, neg: str,
              width: int) -> np.ndarray:
    height = 150
    marks = _marks(p, mean, threshold, max(width - BAR_W - 10, 200), height)
    bar = _bar(mean, threshold, BAR_W, height, f"promedio = {mean:.3f}", f"VIDEO: {pos if label else neg}",
               big=True)
    return with_title(hconcat([marks, bar], pad=10),
                      f"Promedio de los {len(p)} miniclips: ({' + '.join(f'{v:.2f}' for v in p[:6])}"
                      f"{' + ...' if len(p) > 6 else ''}) / {len(p)} = {mean:.3f}",
                      color=_class_color(label))


def _bar(value: float, threshold: float, width: int, height: int, line1: str, line2: str,
         big: bool = False) -> np.ndarray:
    """Barra horizontal 0–1 con la probabilidad y la línea del umbral."""
    canvas = np.full((max(height, 70), width, 3), 255, dtype=np.uint8)
    color = _class_color(int(value > threshold))
    x0, x1 = 12, width - 12
    y0 = canvas.shape[0] // 2 - 10
    y1 = y0 + 22
    cv2.rectangle(canvas, (x0, y0), (x1, y1), GRAY, 1)
    cv2.rectangle(canvas, (x0, y0), (x0 + int(round((x1 - x0) * value)), y1), color, -1)
    xt = x0 + int(round((x1 - x0) * threshold))
    for y in range(y0 - 8, y1 + 8, 4):
        cv2.line(canvas, (xt, y), (xt, y + 2), BLACK, 1)
    cv2.putText(canvas, f"{threshold:g}", (xt - 10, y1 + 20), FONT, 0.4, BLACK, 1, cv2.LINE_AA)
    cv2.putText(canvas, "0", (x0 - 4, y1 + 20), FONT, 0.4, GRAY, 1, cv2.LINE_AA)
    cv2.putText(canvas, "1", (x1 - 4, y1 + 20), FONT, 0.4, GRAY, 1, cv2.LINE_AA)
    scale, thick = (0.7, 2) if big else (0.5, 1)
    cv2.putText(canvas, ascii_text(line1), (x0, y0 - 14), FONT, scale, BLACK, thick, cv2.LINE_AA)
    cv2.putText(canvas, ascii_text(line2), (x0, min(y1 + 44, canvas.shape[0] - 6)), FONT, scale, color, thick,
                cv2.LINE_AA)
    return canvas


def _marks(p: np.ndarray, mean: float, threshold: float, width: int, height: int) -> np.ndarray:
    """Eje 0–1 con un punto por miniclip, el umbral (punteado) y el promedio (línea gruesa)."""
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    x0, x1, y = 20, width - 20, height // 2
    cv2.line(canvas, (x0, y), (x1, y), GRAY, 1)
    for v, txt in ((0.0, "0"), (threshold, f"{threshold:g}"), (1.0, "1")):
        x = x0 + int(round((x1 - x0) * v))
        cv2.putText(canvas, txt, (x - 8, y + 50), FONT, 0.4, BLACK, 1, cv2.LINE_AA)
    xt = x0 + int(round((x1 - x0) * threshold))
    for yy in range(y - 40, y + 35, 5):
        cv2.line(canvas, (xt, yy), (xt, yy + 2), BLACK, 1)
    for k, v in enumerate(p):   # puntos con un pequeño desfase vertical para que no se tapen
        x = x0 + int(round((x1 - x0) * float(v)))
        cv2.circle(canvas, (x, y - 12 + 8 * (k % 4)), 5, _class_color(int(v > threshold)), -1, cv2.LINE_AA)
    xm = x0 + int(round((x1 - x0) * mean))
    cv2.line(canvas, (xm, y - 40), (xm, y + 32), _class_color(int(mean > threshold)), 3)
    cv2.putText(canvas, "promedio", (min(xm + 4, x1 - 70), y - 30), FONT, 0.45,
                _class_color(int(mean > threshold)), 1, cv2.LINE_AA)
    cv2.putText(canvas, "un punto por miniclip", (x0, 18), FONT, 0.42, BLACK, 1, cv2.LINE_AA)
    return canvas


def _class_color(label: int) -> tuple[int, int, int]:
    return ORANGE if label else BLUE
