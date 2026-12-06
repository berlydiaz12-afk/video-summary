"""Resultados de cada procedimiento, con lo necesario para mostrar qué se hizo."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from preproc.filtering import FilterResult
from preproc.structs import Miniclip, Segment, Shot, VideoInfo, Window

REASON_BLANK = "negro_uniforme"
REASON_STATIC = "pantalla_fija"


@dataclass
class DecodingResult:
    """Pasada de análisis: línea de tiempo a ``fps`` con gris de baja resolución y entrada de TransNet."""

    info: VideoInfo
    gray: np.ndarray    # (n, gray_height, gray_width) uint8
    rgb48: np.ndarray   # (n, 27, 48, 3) uint8
    fps: int
    seconds: float

    @property
    def n_frames(self) -> int:
        return len(self.gray)

    @property
    def duration_s(self) -> float:
        return self.n_frames / self.fps


@dataclass(frozen=True)
class RemovedRun:
    """Tramo contiguo de cuadros eliminados por un mismo motivo."""

    start: int
    end: int
    reason: str  # REASON_BLANK | REASON_STATIC

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass
class FrameFilteringResult:
    filt: FilterResult
    mean: np.ndarray   # media de intensidad por cuadro
    std: np.ndarray    # desviación estándar por cuadro
    diff: np.ndarray   # d_k (d_0 = inf)
    runs: list[RemovedRun]
    seconds: float

    @property
    def segments(self) -> list[Segment]:
        return self.filt.segments

    @property
    def kept_mask(self) -> np.ndarray:
        return ~self.filt.removed


@dataclass(frozen=True)
class Transition:
    """Tramo de cuadros con p > umbral dentro de un segmento (corte o transición gradual)."""

    start: int
    end: int
    segment: int
    prev_shot: int | None
    next_shot: int | None
    peak: float

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass
class ShotDetectionResult:
    probs: list[np.ndarray]       # probabilidades por segmento
    prob_line: np.ndarray         # float32[n] sobre toda la línea (NaN fuera de los segmentos)
    shots: list[Shot]
    windows: list[Window]         # ventanas de L cuadros
    short_windows: list[Window]   # candidatas de tomas cortas (r = 1)
    transitions: list[Transition]
    window_length: int
    frames_per_clip: int
    short_enabled: bool
    seconds: float

    @property
    def all_candidates(self) -> list[Window]:
        return self.windows + self.short_windows

    def windows_of_shot(self, shot: int) -> list[int]:
        """Índices (entre ``all_candidates``) de las candidatas de una toma."""
        return [i for i, w in enumerate(self.all_candidates) if w.shot == shot]

    def remainder(self, shot: Shot) -> tuple[int, int] | None:
        """Cuadros finales de la toma que no caben en una ventana de L (se descartan)."""
        if shot.length < self.window_length:
            return None
        used = (shot.length // self.window_length) * self.window_length
        return (shot.start + used, shot.end) if used < shot.length else None

    def shot_status(self, shot: Shot) -> str:
        if shot.length >= self.window_length:
            return f"{shot.length // self.window_length} ventana(s)"
        if self.short_enabled and shot.length >= self.frames_per_clip:
            return "candidata corta (r=1)"
        return "sin candidata"


@dataclass(frozen=True)
class Comparison:
    """Decisión del filtro de redundancia sobre una candidata."""

    candidate: int                 # índice entre las candidatas de L cuadros
    reference: int | None          # última conservada de la misma toma (None = primera de la toma)
    shot: int
    positions: tuple[int, ...]     # cuadros de la firma de la candidata
    ref_positions: tuple[int, ...]
    distances: tuple[int, ...]     # Hamming por posición
    distance: float | None         # media
    kept: bool


@dataclass
class RedundancyRemovalResult:
    offsets: np.ndarray             # desplazamientos de la firma dentro de la ventana
    signatures: np.ndarray          # uint64 (n_ventanas, n_posiciones)
    comparisons: list[Comparison]
    kept: list[int]                 # índices entre all_candidates (incluye las cortas)
    discarded: list[int]
    short_kept: list[int]           # candidatas cortas, conservadas sin comparar
    threshold: float
    seconds: float

    def comparison_of(self, candidate: int) -> Comparison | None:
        for c in self.comparisons:
            if c.candidate == candidate:
                return c
        return None


@dataclass
class MiniclipsResult:
    miniclips: list[Miniclip]
    case: str   # "ninguno" | "N=0"
    seconds: float

    @property
    def n_unique(self) -> int:
        return len({i for c in self.miniclips for i in c.frame_indices})

    @property
    def kinds(self) -> Counter:
        return Counter(c.kind for c in self.miniclips)


@dataclass
class SwinClip:
    order: int
    clip: Miniclip
    stride: int | None
    alignment_error: float
    norm_mean: tuple[float, float, float]
    norm_std: tuple[float, float, float]
    frames: np.ndarray | None = None   # (T, S, S, 3) uint8, si se conservaron
    path: Path | None = None           # .mp4 escrito, si se pidió


@dataclass
class SwinInputResult:
    clips: list[SwinClip]
    scale_filter: str
    region: tuple[float, float, float, float]
    tolerance: float
    seconds: float
    warnings: list[str] = field(default_factory=list)

    @property
    def alignment_max(self) -> float:
        return max((c.alignment_error for c in self.clips), default=0.0)
