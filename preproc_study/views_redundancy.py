"""Eliminación de redundancia, una toma por imagen y una ventana por fila.

Cada fila se lee de izquierda a derecha:
    decisión | los 3 cuadros de la ventana | "comparada con vX" | los 3 cuadros de vX
debajo de cada cuadro de la ventana va cuántos bits del pHash cambian respecto al cuadro
equivalente de vX (0 = idénticos, 64 = nada que ver).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import numpy as np

from .imaging import GRAY, GREEN, PURPLE, RED, grid, hconcat, text_block, vconcat
from .results import Comparison
from .views_common import frame_tiles, shown_note, timecode, with_title

if TYPE_CHECKING:
    from .study import VideoStudy

VERDICT_WIDTH = 200
LINK_WIDTH = 120


def show(study: "VideoStudy", max_shots: int = 4, shots: Sequence[int] | None = None, width: int = 180) -> None:
    """Una imagen por toma con varias ventanas (``shots`` elige cuáles; por defecto las primeras ``max_shots``)."""
    rr, sd = study.redundancy_removal, study.shot_detection
    multi = [s.index for s in sd.shots if sum(1 for w in sd.windows if w.shot == s.index) > 1]
    chosen = list(shots) if shots is not None else multi[:max_shots]
    for shot in chosen:
        study.display.image(shot_image(study, shot, width), f"redundancia_toma_{shot}")

    if rr.short_kept:
        short = [sd.all_candidates[i] for i in rr.short_kept][:16]
        tiles = frame_tiles(study, [w.start for w in short],
                            [[f"toma {w.shot}: cuadros {w.start}-{w.end - 1}", ("se queda (no se compara)", PURPLE)]
                             for w in short],
                            [PURPLE] * len(short), width=width)
        study.display.image(with_title(grid(tiles, cols=6, pad=6),
                                       f"Tomas cortas {shown_note(len(short), len(rr.short_kept), 'tomas')}",
                                       "Estas tomas duran menos de una ventana completa: aportan una sola ventana de "
                                       "32 cuadros seguidos, que se queda siempre porque no hay otra con que compararla."),
                            "redundancia_cortas")


def show_comparison(study: "VideoStudy", candidate: int, width: int = 220) -> None:
    """Una sola ventana, con el mismo formato de fila."""
    c = study.redundancy_removal.comparison_of(candidate)
    if c is None:
        raise ValueError(f"la ventana {candidate} es de una toma corta: no se compara")
    study.display.image(with_title(_window_row(study, c, width), f"Ventana v{candidate} (toma {c.shot})",
                                   _explanation(study)), f"redundancia_v{candidate}")


def shot_image(study: "VideoStudy", shot: int, width: int = 180) -> np.ndarray:
    rr, sd, fps = study.redundancy_removal, study.shot_detection, study.cfg.fps
    s = sd.shots[shot]
    comps = [c for c in rr.comparisons if c.shot == shot]
    kept = sum(c.kept for c in comps)
    rows = [_window_row(study, c, width) for c in comps]
    return with_title(vconcat(rows, pad=10),
                      f"Toma {shot} (cuadros {s.start}-{s.end - 1}, {s.length / fps:.1f} s): {len(comps)} ventanas "
                      f"-> se quedan {kept}, se descartan {len(comps) - kept}",
                      _explanation(study))


def _explanation(study: "VideoStudy") -> str:
    rr, fps = study.redundancy_removal, study.cfg.fps
    secs = ", ".join(f"+{int(o) / fps:g} s" for o in rr.offsets)
    return (f"Cada ventana se compara con la ULTIMA ventana que se quedo en su toma, usando 3 cuadros "
            f"({secs} desde su inicio). Bajo cada cuadro: cuantos de los 64 bits del pHash cambian (0 = identicos, "
            f"64 = nada que ver). Si el promedio es <= {rr.threshold:g}, la ventana se considera repetida y se "
            f"descarta; si es mayor, se queda y pasa a ser la referencia de las siguientes.")


def _window_row(study: "VideoStudy", c: Comparison, width: int) -> np.ndarray:
    rr, sd, fps = study.redundancy_removal, study.shot_detection, study.cfg.fps
    w = sd.windows[c.candidate]
    color = GREEN if c.kept else RED
    offsets = [int(o) for o in rr.offsets]

    if c.reference is None:
        labels = [[f"#{i}  (+{o / fps:g} s)"] for i, o in zip(c.positions, offsets)]
    else:
        labels = [[f"#{i}  (+{o / fps:g} s)", (f"cambian {d} de 64 bits", color)]
                  for i, o, d in zip(c.positions, offsets, c.distances)]
    cand = frame_tiles(study, c.positions, labels, [color] * len(c.positions), width=width)
    h = cand[0].shape[0]

    head = [(f"VENTANA v{c.candidate}", color), f"cuadros {w.start}-{w.end - 1}", f"t={timecode(w.start, fps)}"]
    if c.reference is None:
        verdict = text_block(head + [("SE QUEDA", color), "es la primera de la toma"], VERDICT_WIDTH, h)
        link = text_block([("no se compara con nada", GRAY)], LINK_WIDTH * 2, h)
        return hconcat([verdict, *cand, link], pad=6)

    op = "<=" if not c.kept else ">"
    outcome = ([("SE DESCARTA", RED), f"repetida de v{c.reference}"] if not c.kept
               else [("SE QUEDA", GREEN), f"distinta de v{c.reference}"])
    verdict = text_block(head + [f"promedio {c.distance:.1f} {op} {rr.threshold:g}"] + outcome, VERDICT_WIDTH, h)
    link = text_block(["comparada con", (f"v{c.reference}", GREEN), "(ultima que", "se quedo)", "  -->"],
                      LINK_WIDTH, h)
    ref = frame_tiles(study, c.ref_positions, [[f"v{c.reference} #{i}"] for i in c.ref_positions],
                      [GRAY] * len(c.ref_positions), width=int(width * 0.75))
    return hconcat([verdict, *cand, link, *ref], pad=6)
