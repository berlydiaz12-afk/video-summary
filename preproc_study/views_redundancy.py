"""Eliminación de redundancia: una imagen por toma.

Cada fila es una ventana que se queda (verde) seguida de las ventanas que se descartaron
por parecerse a ella (rojo). Un cuadro por ventana (su inicio).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import numpy as np

from .imaging import GREEN, PURPLE, RED, grid, hconcat, vconcat
from .views_common import frame_tiles, shown_note, timecode, with_title

if TYPE_CHECKING:
    from .study import VideoStudy


def show(study: "VideoStudy", max_shots: int = 6, shots: Sequence[int] | None = None, width: int = 200) -> None:
    rr, sd = study.redundancy_removal, study.shot_detection
    multi = [s.index for s in sd.shots if sum(1 for w in sd.windows if w.shot == s.index) > 1]
    for shot in (list(shots) if shots is not None else multi[:max_shots]):
        study.display.image(shot_image(study, shot, width), f"redundancia_toma_{shot}")

    if rr.short_kept:
        short = [sd.all_candidates[i] for i in rr.short_kept][:16]
        tiles = frame_tiles(study, [w.start for w in short], [[f"toma {w.shot}  #{w.start}"] for w in short],
                            [PURPLE] * len(short), width=width)
        study.display.image(with_title(grid(tiles, cols=6, pad=6),
                                       f"Tomas cortas: se quedan siempre {shown_note(len(short), len(rr.short_kept), 'tomas')}"),
                            "redundancia_cortas")


def shot_image(study: "VideoStudy", shot: int, width: int = 200) -> np.ndarray:
    rr, sd, fps = study.redundancy_removal, study.shot_detection, study.cfg.fps
    comps = [c for c in rr.comparisons if c.shot == shot]
    kept = [c for c in comps if c.kept]
    rows = []
    for k in kept:
        dups = [c for c in comps if not c.kept and c.reference == k.candidate]
        specs = [k] + dups
        labels = [[(f"v{k.candidate}  SE QUEDA", GREEN), f"t={timecode(k.positions[0], fps)}"]]
        labels += [[(f"v{c.candidate}  igual a v{k.candidate}", RED), f"d={c.distance:.1f}"] for c in dups]
        tiles = frame_tiles(study, [c.positions[0] for c in specs], labels,
                            [GREEN] + [RED] * len(dups), width=width)
        rows.append(hconcat(tiles, pad=6))
    return with_title(vconcat(rows, pad=12),
                      f"Toma {shot}: {len(comps)} ventanas -> quedan {len(kept)}",
                      "verde = se queda;  rojo = se descarta por ser igual a la verde de su fila")


def show_comparison(study: "VideoStudy", candidate: int, width: int = 220) -> None:
    """Los 3 cuadros comparados: arriba la ventana verde de referencia, abajo la evaluada."""
    c = study.redundancy_removal.comparison_of(candidate)
    if c is None or c.reference is None:
        raise ValueError(f"la ventana {candidate} no se comparo con ninguna")
    color = GREEN if c.kept else RED
    ref = frame_tiles(study, c.ref_positions, [[f"v{c.reference} #{i}"] for i in c.ref_positions],
                      [GREEN] * len(c.ref_positions), width=width)
    cand = frame_tiles(study, c.positions, [[f"v{c.candidate} #{i}", (f"d={d}", color)]
                                           for i, d in zip(c.positions, c.distances)],
                       [color] * len(c.positions), width=width)
    study.display.image(with_title(vconcat([hconcat(ref, pad=6), hconcat(cand, pad=6)], pad=10),
                                   f"v{c.candidate} vs v{c.reference}: d={c.distance:.1f} -> "
                                   f"{'se queda' if c.kept else 'se descarta'}", color=color),
                        f"redundancia_v{candidate}")
