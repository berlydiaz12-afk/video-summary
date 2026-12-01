"""Posiciones de los miniclips de control (``uniforme`` y ``aleatorio``), sin ffmpeg.

Todas las posiciones son índices sobre la línea de tiempo a 25 fps del resumen
(``cuadros.paso1`` = T cuadros, índices 0 … T−1), sobre el video completo:
sin filtrado de cuadros, sin TransNet V2 y sin pHash.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from preproc.selection import miniclip_indices, uniform_indices

FRAMES_PER_CLIP = 32                       # cuadros por miniclip
STRIDE = 2                                 # r
WINDOW_LENGTH = FRAMES_PER_CLIP * STRIDE   # L = 64
SHORT_STRIDE = 1                           # 32 ≤ T < 64: 32 cuadros consecutivos


@dataclass(frozen=True)
class ClipPlan:
    """Un miniclip: sus 32 índices de cuadro."""

    frames: tuple[int, ...]
    stride: int | None   # r; None en el miniclip de respaldo (paso no constante)
    fallback: bool       # índices de ``preproc.selection.uniform_indices`` (T < 32)

    @property
    def start(self) -> int:
        return self.frames[0]


@dataclass(frozen=True)
class PositionPlan:
    """Miniclips de un video, ordenados por cuadro inicial."""

    clips: tuple[ClipPlan, ...]
    overlap: bool        # alguna ventana comparte cuadros con la siguiente
    stride: int | None   # r común a todos los miniclips (None si es respaldo)

    @property
    def fallback(self) -> bool:
        return any(c.fallback for c in self.clips)


def clip_geometry(total_frames: int) -> tuple[int, int] | None:
    """``(r, L)`` según T: (2, 64) si T ≥ 64; (1, 32) si 32 ≤ T < 64; None si T < 32 (respaldo)."""
    if total_frames >= WINDOW_LENGTH:
        return STRIDE, WINDOW_LENGTH
    if total_frames >= FRAMES_PER_CLIP:
        return SHORT_STRIDE, FRAMES_PER_CLIP * SHORT_STRIDE
    return None


def uniform_positions(total_frames: int, n_clips: int) -> PositionPlan:
    """Variante ``uniforme``: la ventana k va centrada en el tramo k de ``[0, T)`` partido en N_V tramos iguales.

    ``s_k = round((k + 0.5) · T / N_V − L / 2)`` limitado a ``[0, T − L]``. El redondeo es
    hacia arriba en .5 y se calcula con enteros (sin error de coma flotante):
    ``s_k = ⌊((2k + 1)·T − N_V·L + N_V) / (2·N_V)⌋``.
    """
    _check_inputs(total_frames, n_clips)
    geometry = clip_geometry(total_frames)
    if geometry is None:
        return _fallback_plan(total_frames, n_clips)
    stride, length = geometry
    k = np.arange(n_clips, dtype=np.int64)
    starts = ((2 * k + 1) * total_frames - n_clips * length + n_clips) // (2 * n_clips)
    starts = np.clip(starts, 0, total_frames - length)
    return _window_plan(starts, stride, length)


def random_positions(total_frames: int, n_clips: int, seed: int) -> PositionPlan:
    """Variante ``aleatorio`` con un generador propio del video (``seed`` de ``video_seed``).

    * Si N_V · L ≤ T: N_V ventanas sin solaparse. Con ``m = T − N_V·L`` se sortean N_V
      enteros uniformes en ``[0, m]`` (con reemplazo), se ordenan y ``s_k = g_k + L·k``.
    * Si N_V · L > T: cada inicio se sortea de forma independiente en ``[0, T − L]``.
    * Si T < 32: el miniclip de respaldo, sin azar.
    """
    _check_inputs(total_frames, n_clips)
    geometry = clip_geometry(total_frames)
    if geometry is None:
        return _fallback_plan(total_frames, n_clips)
    stride, length = geometry
    rng = np.random.default_rng(seed)
    free = total_frames - n_clips * length
    if free >= 0:
        gaps = np.sort(rng.integers(0, free, size=n_clips, endpoint=True))
        starts = gaps + length * np.arange(n_clips, dtype=np.int64)
    else:
        starts = rng.integers(0, total_frames - length, size=n_clips, endpoint=True)
    return _window_plan(starts, stride, length)


def video_seed(global_seed: int, video_id: str) -> int:
    """Semilla de 64 bits estable entre ejecuciones: SHA-256 de ``"<semilla global>:<id>"``."""
    digest = hashlib.sha256(f"{int(global_seed)}:{video_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def fallback_indices(total_frames: int) -> tuple[int, ...]:
    """Índices de respaldo del resumen (``preproc.selection.uniform_indices``) sobre el video completo."""
    return tuple(uniform_indices(0, total_frames, FRAMES_PER_CLIP).tolist())


def _window_plan(starts: np.ndarray, stride: int, length: int) -> PositionPlan:
    starts = np.sort(np.asarray(starts, dtype=np.int64), kind="stable")
    clips = tuple(
        ClipPlan(tuple(miniclip_indices(int(s), FRAMES_PER_CLIP, stride).tolist()), stride, False)
        for s in starts
    )
    overlap = bool(np.any(np.diff(starts) < length))
    return PositionPlan(clips, overlap, stride)


def _fallback_plan(total_frames: int, n_clips: int) -> PositionPlan:
    # El resumen nunca da N_V > 1 con T < 32; si ocurriera, se repite el miniclip para no cambiar N_V.
    clip = ClipPlan(fallback_indices(total_frames), None, True)
    return PositionPlan((clip,) * n_clips, n_clips > 1, None)


def _check_inputs(total_frames: int, n_clips: int) -> None:
    if int(total_frames) != total_frames or total_frames < 1:
        raise ValueError(f"T debe ser un entero >= 1, se recibió {total_frames!r}")
    if int(n_clips) != n_clips or n_clips < 1:
        raise ValueError(f"N_V debe ser un entero >= 1, se recibió {n_clips!r}")
