"""Eliminación de redundancia: cada ventana frente a la última conservada de su toma, cuadro a cuadro."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .imaging import GREEN, PURPLE, RED, grid, hconcat, labeled, vconcat
from .results import Comparison
from .views_common import frame_tiles, shown_note, timecode, with_title

if TYPE_CHECKING:
    from .study import VideoStudy


def show(study: "VideoStudy", max_examples: int = 6, max_shots: int = 10, which: str = "closest") -> None:
    """Primero, cada toma con varias ventanas: el primer cuadro de cada ventana con su decisión.
    Después, comparaciones en detalle: los cuadros de la firma de ambas ventanas, lado a lado.

    ``which``: ``"closest"`` (las más cercanas a θ_H), ``"discarded"`` o ``"kept"``.
    """
    rr, sd, disp, sc = study.redundancy_removal, study.shot_detection, study.display, study.cfg.summary
    rule = (f"pHash en los cuadros {', '.join(str(int(o)) for o in rr.offsets)} de cada ventana; "
            f"media de Hamming contra la ultima conservada de la toma <= {rr.threshold:g} -> descartada")
    totals = (f"{len(sd.windows)} ventanas: {len(rr.kept) - len(rr.short_kept)} conservadas, "
              f"{len(rr.discarded)} descartadas"
              + (f"; {len(rr.short_kept)} cortas conservadas sin comparar" if rr.short_kept else ""))

    multi = [s for s in sd.shots if sum(1 for w in sd.windows if w.shot == s.index) > 1]
    rows = []
    for s in multi[:max_shots]:
        comps = [c for c in rr.comparisons if c.shot == s.index]
        labels, borders = [], []
        for c in comps:
            if c.reference is None:
                labels.append([f"v{c.candidate} #{c.positions[0]}", ("primera de la toma", GREEN)])
            else:
                op = ">" if c.kept else "<="
                labels.append([f"v{c.candidate} #{c.positions[0]}",
                               (f"d={c.distance:.1f} {op} {rr.threshold:g} vs v{c.reference}", GREEN if c.kept else RED)])
            borders.append(GREEN if c.kept else RED)
        tiles = frame_tiles(study, [c.positions[0] for c in comps], labels, borders, width=min(study.frames.width, 160))
        rows.append(with_title(grid(tiles, cols=8, pad=4), "",
                               f"toma {s.index}: {len(comps)} ventanas, {sum(c.kept for c in comps)} conservadas"))
    if rows:
        disp.image(with_title(vconcat(rows, pad=14),
                              f"Redundancia por toma {shown_note(len(rows), len(multi), 'tomas con varias ventanas')}",
                              "primer cuadro de cada ventana; verde = conservada, rojo = descartada",
                              rule, totals),
                   "redundancia_tomas")

    compared = [c for c in rr.comparisons if c.reference is not None]
    if which == "discarded":
        chosen = [c for c in compared if not c.kept]
    elif which == "kept":
        chosen = sorted((c for c in compared if c.kept), key=lambda c: c.distance)
    else:
        chosen = sorted(compared, key=lambda c: abs(c.distance - rr.threshold))
    for c in chosen[:max_examples]:
        disp.image(comparison_image(study, c), f"redundancia_v{c.candidate}")

    if rr.short_kept:
        short = [sd.all_candidates[i] for i in rr.short_kept][:max_examples * 2]
        tiles = frame_tiles(study, [w.start for w in short],
                            [[f"corta {k} toma {w.shot}", f"#{w.start}-{w.end - 1} r=1"]
                             for k, w in zip(rr.short_kept, short)],
                            [PURPLE] * len(short), width=min(study.frames.width, 160))
        disp.image(with_title(grid(tiles, cols=8, pad=4),
                              f"Candidatas cortas {shown_note(len(short), len(rr.short_kept), 'candidatas')}",
                              f"tomas de {sc.frames_per_clip} a {sc.window_length - 1} cuadros: unica candidata de "
                              "su toma, se conserva sin comparar"),
                   "redundancia_cortas")


def show_comparison(study: "VideoStudy", candidate: int) -> None:
    c = study.redundancy_removal.comparison_of(candidate)
    if c is None:
        raise ValueError(f"la ventana {candidate} no es una ventana de L cuadros (las cortas no se comparan)")
    if c.reference is None:
        tiles = frame_tiles(study, c.positions, [[f"#{i}"] for i in c.positions], [GREEN] * len(c.positions))
        study.display.image(with_title(hconcat(tiles), f"Ventana {candidate}: primera de la toma {c.shot}",
                                       "se conserva sin comparar"), f"redundancia_v{candidate}")
        return
    study.display.image(comparison_image(study, c, width=min(study.frames.width, 240)), f"redundancia_v{candidate}")


def comparison_image(study: "VideoStudy", c: Comparison, width: int | None = None) -> np.ndarray:
    """Fila de arriba: cuadros de la firma de la referencia. Abajo: los de la candidata, con H por posición."""
    rr, fps = study.redundancy_removal, study.cfg.fps
    width = width or min(study.frames.width, 200)
    color = GREEN if c.kept else RED
    ref_tiles = frame_tiles(study, c.ref_positions,
                            [[f"referencia v{c.reference} #{i}", f"t={timecode(i, fps)}"] for i in c.ref_positions],
                            [GREEN] * len(c.ref_positions), width=width)
    cand_tiles = frame_tiles(study, c.positions,
                             [[f"candidata v{c.candidate} #{i}", (f"Hamming {d} de 64", color)]
                              for i, d in zip(c.positions, c.distances)],
                             [color] * len(c.positions), width=width)
    body = vconcat([hconcat(ref_tiles, pad=8), hconcat(cand_tiles, pad=8)], pad=8)
    decision = "CONSERVADA" if c.kept else "DESCARTADA (redundante)"
    op = ">" if c.kept else "<="
    return labeled(with_title(body, f"v{c.candidate} vs v{c.reference} (toma {c.shot}): {decision}",
                              f"media de Hamming {c.distance:.2f} {op} {rr.threshold:g}", color=color),
                   [], border=color)
