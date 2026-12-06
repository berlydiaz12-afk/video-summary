"""Composición de imágenes con OpenCV: etiquetas, bordes, rejillas y mapas.

Todas las imágenes son RGB uint8. El texto dibujado usa las fuentes Hershey de
OpenCV, que solo tienen ASCII: los acentos se quitan automáticamente.
"""
from __future__ import annotations

import unicodedata
from typing import Sequence, Union

import cv2
import numpy as np

GREEN = (40, 160, 60)
RED = (215, 40, 40)
ORANGE = (245, 130, 20)
BLUE = (30, 110, 200)
PURPLE = (150, 90, 190)
CYAN = (20, 170, 190)
GRAY = (150, 150, 150)
LIGHT = (225, 225, 225)
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
SHOT_COLORS = (BLUE, CYAN, PURPLE, (120, 150, 40), (140, 90, 70))

FONT = cv2.FONT_HERSHEY_SIMPLEX
Line = Union[str, tuple[str, tuple[int, int, int]]]


def ascii_text(text: object) -> str:
    return unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")


def as_rgb(img: np.ndarray) -> np.ndarray:
    x = np.asarray(img)
    if x.dtype != np.uint8:
        x = np.clip(x, 0, 255).astype(np.uint8)
    if x.ndim == 2:
        x = np.repeat(x[..., None], 3, axis=2)
    return np.ascontiguousarray(x)


def resize_to_width(img: np.ndarray, width: int, nearest: bool = False) -> np.ndarray:
    img = as_rgb(img)
    h, w = img.shape[:2]
    if w == width:
        return img
    height = max(1, round(h * width / w))
    interp = cv2.INTER_NEAREST if nearest else (cv2.INTER_AREA if width < w else cv2.INTER_LINEAR)
    return cv2.resize(img, (width, height), interpolation=interp)


def resize_to(img: np.ndarray, width: int, height: int, nearest: bool = False) -> np.ndarray:
    img = as_rgb(img)
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_AREA
    return cv2.resize(img, (width, height), interpolation=interp)


def labeled(
    img: np.ndarray,
    lines: Sequence[Line] = (),
    *,
    border: tuple[int, int, int] | None = None,
    thickness: int = 3,
    font_scale: float = 0.38,
) -> np.ndarray:
    """Agrega un encabezado con texto sobre la imagen y, opcionalmente, un borde de color."""
    img = as_rgb(img)
    if border is not None:
        img = cv2.copyMakeBorder(img, thickness, thickness, thickness, thickness,
                                 cv2.BORDER_CONSTANT, value=border)
    items = [(ascii_text(l), BLACK) if isinstance(l, str) else (ascii_text(l[0]), l[1]) for l in lines if l]
    if not items:
        return img
    h, w = img.shape[:2]
    (_, th), base = cv2.getTextSize("Ag", FONT, font_scale, 1)
    line_h = th + base + 4
    header = line_h * len(items) + 2
    canvas = np.full((h + header, w, 3), 255, dtype=np.uint8)
    canvas[header:] = img
    for k, (text, color) in enumerate(items):
        text = _fit(text, w - 4, font_scale)
        cv2.putText(canvas, text, (2, k * line_h + th + 3), FONT, font_scale, color, 1, cv2.LINE_AA)
    return canvas


def title(text: str, width: int, *, font_scale: float = 0.55, color: tuple[int, int, int] = BLACK,
          background: tuple[int, int, int] = LIGHT) -> np.ndarray:
    """Franja de título del ancho indicado; si el texto no cabe, se parte en varias líneas."""
    width = max(width, 10)
    pieces = _wrap(ascii_text(text), width - 8, font_scale)
    (_, th), base = cv2.getTextSize("Ag", FONT, font_scale, 1)
    line_h = th + base + 6
    canvas = np.full((line_h * len(pieces) + 4, width, 3), background, dtype=np.uint8)
    for k, piece in enumerate(pieces):
        cv2.putText(canvas, _fit(piece, width - 8, font_scale), (4, k * line_h + th + 5), FONT, font_scale,
                    color, 1, cv2.LINE_AA)
    return canvas


def text_block(
    lines: Sequence[Line],
    width: int,
    height: int | None = None,
    *,
    font_scale: float = 0.45,
    thickness: int = 1,
    background: tuple[int, int, int] = WHITE,
) -> np.ndarray:
    """Recuadro de texto (las líneas largas se parten); ``height`` fija el alto para alinearlo con cuadros."""
    (_, th), base = cv2.getTextSize("Ag", FONT, font_scale, thickness)
    line_h = th + base + 6
    rows: list[tuple[str, tuple[int, int, int]]] = []
    for item in lines:
        text, color = (item, BLACK) if isinstance(item, str) else item
        rows += [(piece, color) for piece in _wrap(ascii_text(text), width - 12, font_scale)]
    h = height or line_h * len(rows) + 10
    canvas = np.full((h, width, 3), background, dtype=np.uint8)
    y = 6 + th
    for text, color in rows:
        if y > h - 2:
            break
        cv2.putText(canvas, text, (6, y), FONT, font_scale, color, thickness, cv2.LINE_AA)
        y += line_h
    return canvas


def _wrap(text: str, width: int, font_scale: float) -> list[str]:
    out: list[str] = []
    cur = ""
    for word in text.split(" "):
        cand = f"{cur} {word}".strip()
        if cur and cv2.getTextSize(cand, FONT, font_scale, 1)[0][0] > width:
            out.append(cur)
            cur = word
        else:
            cur = cand
    out.append(cur)
    return out


def hconcat(images: Sequence[np.ndarray], pad: int = 4, bg: int = 255) -> np.ndarray:
    images = [as_rgb(i) for i in images]
    if not images:
        return np.full((1, 1, 3), bg, dtype=np.uint8)
    h = max(i.shape[0] for i in images)
    parts: list[np.ndarray] = []
    for k, img in enumerate(images):
        if k:
            parts.append(np.full((h, pad, 3), bg, dtype=np.uint8))
        if img.shape[0] < h:
            img = np.vstack([img, np.full((h - img.shape[0], img.shape[1], 3), bg, dtype=np.uint8)])
        parts.append(img)
    return np.hstack(parts)


def vconcat(images: Sequence[np.ndarray], pad: int = 4, bg: int = 255) -> np.ndarray:
    images = [as_rgb(i) for i in images]
    if not images:
        return np.full((1, 1, 3), bg, dtype=np.uint8)
    w = max(i.shape[1] for i in images)
    parts: list[np.ndarray] = []
    for k, img in enumerate(images):
        if k:
            parts.append(np.full((pad, w, 3), bg, dtype=np.uint8))
        if img.shape[1] < w:
            img = np.hstack([img, np.full((img.shape[0], w - img.shape[1], 3), bg, dtype=np.uint8)])
        parts.append(img)
    return np.vstack(parts)


def grid(images: Sequence[np.ndarray], cols: int, pad: int = 4) -> np.ndarray:
    rows = [hconcat(images[a:a + cols], pad) for a in range(0, len(images), cols)]
    return vconcat(rows, pad)


def framed(img: np.ndarray, color: tuple[int, int, int], thickness: int = 3) -> np.ndarray:
    return cv2.copyMakeBorder(as_rgb(img), thickness, thickness, thickness, thickness,
                              cv2.BORDER_CONSTANT, value=color)


def timeline(
    n: int,
    spans: Sequence[tuple[int, int, tuple[int, int, int]]],
    *,
    fps: int = 25,
    width: int = 960,
    height: int = 18,
    marks: Sequence[tuple[int, tuple[int, int, int]]] = (),
    background: tuple[int, int, int] = LIGHT,
) -> np.ndarray:
    """Franja temporal: ``spans`` = ``(inicio, fin, color)`` en índices de cuadro; ``marks`` = líneas."""
    bar = np.full((height, width, 3), background, dtype=np.uint8)
    n = max(n, 1)
    for a, b, color in spans:
        x0 = int(a * width / n)
        x1 = max(x0 + 1, int(b * width / n))
        bar[:, x0:x1] = color
    for i, color in marks:
        x = min(width - 1, int(i * width / n))
        bar[:, x] = color
    ticks = np.full((14, width, 3), 255, dtype=np.uint8)
    duration = n / fps
    step = _tick_step(duration)
    t = 0.0
    while t <= duration:
        x = min(width - 1, int(t * fps * width / n))
        ticks[:4, x] = BLACK
        mm, ss = divmod(int(round(t)), 60)
        cv2.putText(ticks, f"{mm}:{ss:02d}", (min(x + 2, width - 30), 12), FONT, 0.3, BLACK, 1, cv2.LINE_AA)
        t += step
    return np.vstack([bar, ticks])


def legend(items: Sequence[tuple[str, tuple[int, int, int]]], font_scale: float = 0.4) -> np.ndarray:
    parts = []
    for text, color in items:
        text = ascii_text(text)
        (tw, th), base = cv2.getTextSize(text, FONT, font_scale, 1)
        box = np.full((th + base + 6, tw + 24, 3), 255, dtype=np.uint8)
        box[3:3 + th + base, 2:16] = color
        cv2.putText(box, text, (20, th + 2), FONT, font_scale, BLACK, 1, cv2.LINE_AA)
        parts.append(box)
    return hconcat(parts, pad=10)


def diff_map(a: np.ndarray, b: np.ndarray, gain: float = 4.0) -> np.ndarray:
    """|a − b| amplificado ``gain`` veces, en mapa de color (negro = sin cambio)."""
    x = np.abs(np.asarray(a, dtype=np.int16) - np.asarray(b, dtype=np.int16)).astype(np.float32)
    if x.ndim == 3:
        x = x.mean(axis=2)
    v = np.clip(x * gain, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(v, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)


def heatmap(values: np.ndarray, vmin: float | None = None, vmax: float | None = None) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    lo = float(np.nanmin(x)) if vmin is None else vmin
    hi = float(np.nanmax(x)) if vmax is None else vmax
    v = np.zeros_like(x) if hi <= lo else (x - lo) / (hi - lo)
    v = np.clip(np.nan_to_num(v) * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(v, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)


def bit_grid(bits: np.ndarray, cell: int = 12, highlight: np.ndarray | None = None) -> np.ndarray:
    """Bits 8×8 del pHash: blanco = 1, negro = 0; ``highlight`` marca en rojo los bits distintos."""
    bits = np.asarray(bits, dtype=bool)
    img = np.where(bits[..., None], np.uint8(255), np.uint8(0)).repeat(3, axis=2).astype(np.uint8)
    img = cv2.resize(img, (bits.shape[1] * cell, bits.shape[0] * cell), interpolation=cv2.INTER_NEAREST)
    if highlight is not None:
        for r, c in zip(*np.nonzero(np.asarray(highlight, dtype=bool))):
            y, x = r * cell, c * cell
            cv2.rectangle(img, (x + 1, y + 1), (x + cell - 2, y + cell - 2), RED, 2)
    for k in range(1, bits.shape[0]):
        img[k * cell, :] = GRAY
    for k in range(1, bits.shape[1]):
        img[:, k * cell] = GRAY
    return img


def to_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(as_rgb(img), cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("no se pudo codificar la imagen en PNG")
    return buf.tobytes()


def _fit(text: str, width: int, font_scale: float) -> str:
    while len(text) > 1 and cv2.getTextSize(text, FONT, font_scale, 1)[0][0] > width:
        text = text[:-2] + "~"
    return text


def _tick_step(duration: float) -> float:
    for step in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600):
        if duration / step <= 12:
            return float(step)
    return 7200.0
