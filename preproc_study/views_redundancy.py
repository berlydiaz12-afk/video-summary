"""Eliminación de redundancia, contada con cuadros.

Una imagen por toma, una fila por ventana en orden temporal:

    [qué ventana es] [sus 3 cuadros de comparación] [con qué se comparó y qué se decidió]

Cada ventana se compara con la última ventana CONSERVADA de su toma (una fila verde anterior).
Bajo cada cuadro se indica cuántos de los 64 bits de su pHash difieren del cuadro en la misma
posición de esa ventana. Si la media es <= θ_H, la ventana repite contenido y se descarta.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .imaging import GRAY, GREEN, PURPLE, RED, grid, hconcat, labeled, text_tile, vconcat
from .results import Comparison
from .views_common import frame_tiles, timecode, with_title

if TYPE_CHECKING:
    from .study import VideoStudy

INFO_WIDTH = 230
DECISION_WIDTH = 330


def show(study: "VideoStudy", max_shots: int = 8, shots: list[int] | None = None, width: int = 170) -> None:
    """Una imagen por toma con más de una ventana (o las tomas pedidas en ``shots``)."""
    rr, sd = study.redundancy_removal, study.shot_detection
    multi = [s.index for s in sd.shots if sum(1 for c in rr.comparisons if c.shot == s.index) > 1]
    chosen = list(shots) if shots is not None else multi[:max_shots]
    study.frames.prefetch(p for c in rr.comparisons if c.shot in chosen for p in c.positions)
    for shot in chosen:
        study.display.image(shot_image(study, shot, width), f"redundancia_toma_{shot}")

    if rr.short_kept:
        _short_candidates(study, width)


def shot_image(study: "VideoStudy", shot: int, width: int = 170) -> np.ndarray:
    rr, sd, fps = study.redundancy_removal, study.shot_detection, study.cfg.fps
    L = sd.window_length
    comps = [c for c in rr.comparisons if c.shot == shot]
    local = {c.candidate: k + 1 for k, c in enumerate(comps)}   # numeración dentro de la toma: 1, 2, 3…
    secs = [f"+{o / fps:.0f} s" for o in rr.offsets]
    s = sd.shots[shot]

    rows = []
    for c in comps:
        color = GREEN if c.kept else RED
        labels = []
        for k, i in enumerate(c.positions):
            if c.reference is None:
                labels.append([f"{secs[k]} de la ventana  #{i}", ("(no se compara)", GRAY)])
            else:
                d = c.distances[k]
                labels.append([f"{secs[k]} de la ventana  #{i}",
                               (f"{d} de 64 bits distintos de la v{local[c.reference]}", color)])
        tiles = frame_tiles(study, c.positions, labels, [color] * len(c.positions), width=width)
        frames = hconcat(tiles, pad=4)
        h = frames.shape[0]
        info = text_tile([f"VENTANA {local[c.candidate]} de {len(comps)}",
                          f"cuadros {c.positions[0]}-{c.positions[0] + L - 1}",
                          f"t = {timecode(c.positions[0], fps)} a {timecode(c.positions[0] + L, fps)}"],
                         INFO_WIDTH, h, border=color)
        decision = text_tile(_decision_lines(c, local, rr.threshold), DECISION_WIDTH, h, border=color)
        rows.append(hconcat([info, frames, decision], pad=6))

    kept = sum(c.kept for c in comps)
    offsets = ", ".join(secs)
    return with_title(
        vconcat(rows, pad=8),
        f"Eliminacion de redundancia - toma {shot} ({s.length} cuadros, {s.length / fps:.2f} s): "
        f"{len(comps)} ventanas de {L} cuadros -> se conservan {kept}, se descartan {len(comps) - kept}",
        f"De cada ventana se toman 3 cuadros ({offsets}) y se comparan con los mismos 3 de la ULTIMA ventana "
        f"CONSERVADA (verde) de la toma.",
        f"Bits distintos del pHash (huella de 64 bits): 0 = misma imagen, ~32 = sin relacion. "
        f"Media <= {rr.threshold:g}: repite contenido y se descarta (rojo). Media > {rr.threshold:g}: se conserva.",
    )


def show_comparison(study: "VideoStudy", candidate: int, width: int | None = None) -> None:
    """Una comparación en grande: la ventana con la que se comparó arriba, la evaluada abajo."""
    rr = study.redundancy_removal
    c = rr.comparison_of(candidate)
    if c is None:
        raise ValueError(f"la ventana {candidate} es una candidata corta: no se compara")
    width = width or min(study.frames.width, 260)
    fps = study.cfg.fps
    secs = [f"+{o / fps:.0f} s" for o in rr.offsets]
    color = GREEN if c.kept else RED
    if c.reference is None:
        tiles = frame_tiles(study, c.positions, [[f"{secs[k]}  #{i}"] for k, i in enumerate(c.positions)],
                            [GREEN] * len(c.positions), width=width)
        study.display.image(with_title(hconcat(tiles), f"Ventana {candidate}: primera de su toma",
                                       "no hay ventana anterior con que compararla -> se conserva"),
                            f"redundancia_v{candidate}")
        return
    study.frames.prefetch([*c.ref_positions, *c.positions])
    ref = frame_tiles(study, c.ref_positions, [[f"{secs[k]}  #{i}"] for k, i in enumerate(c.ref_positions)],
                      [GREEN] * len(c.positions), width=width)
    cand = frame_tiles(study, c.positions,
                       [[f"{secs[k]}  #{i}", (f"{c.distances[k]} de 64 bits distintos", color)]
                        for k, i in enumerate(c.positions)],
                       [color] * len(c.positions), width=width)
    h_ref, h_cand = ref[0].shape[0], cand[0].shape[0]
    body = vconcat([
        hconcat([text_tile(["ULTIMA VENTANA CONSERVADA", f"(ventana {c.reference})"], INFO_WIDTH, h_ref,
                           border=GREEN), *ref], pad=6),
        hconcat([text_tile(["VENTANA EVALUADA", f"(ventana {c.candidate})"], INFO_WIDTH, h_cand, border=color),
                 *cand], pad=6),
    ], pad=10)
    verdict = ("se parece: repite contenido -> SE DESCARTA" if not c.kept
               else "es distinta: contenido nuevo -> SE CONSERVA")
    study.display.image(labeled(with_title(body, f"Ventana {c.candidate} vs ventana {c.reference} (toma {c.shot})",
                                           f"media de bits distintos {c.distance:.1f} "
                                           f"{'<=' if not c.kept else '>'} {rr.threshold:g}: {verdict}",
                                           color=color), [], border=color),
                        f"redundancia_v{candidate}")


def _decision_lines(c: Comparison, local: dict[int, int], threshold: float) -> list:
    if c.reference is None:
        return ["PRIMERA VENTANA DE LA TOMA", "no hay nada con que compararla", ("-> SE CONSERVA", GREEN)]
    mean = f"media {c.distance:.1f} bits distintos"
    if c.kept:
        return [f"comparada con la ventana {local[c.reference]}", mean,
                f"> {threshold:g}: contenido nuevo", ("-> SE CONSERVA", GREEN),
                "(las siguientes se comparan con esta)"]
    return [f"comparada con la ventana {local[c.reference]}", mean,
            f"<= {threshold:g}: repite lo ya visto", ("-> SE DESCARTA", RED)]


def _short_candidates(study: "VideoStudy", width: int) -> None:
    rr, sd, sc = study.redundancy_removal, study.shot_detection, study.cfg.summary
    short = [sd.all_candidates[i] for i in rr.short_kept][:24]
    tiles = frame_tiles(study, [w.start for w in short],
                        [[f"toma {w.shot}", f"cuadros {w.start}-{w.end - 1}"] for w in short],
                        [PURPLE] * len(short), width=width)
    study.display.image(with_title(grid(tiles, cols=6, pad=4),
                                   f"Tomas cortas: {len(rr.short_kept)} candidatas que no pasan por este filtro",
                                   f"una toma de {sc.frames_per_clip} a {sc.window_length - 1} cuadros tiene una sola "
                                   "candidata: no hay otra con que compararla, se conserva siempre (primer cuadro)"),
                        "redundancia_cortas")
