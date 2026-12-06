"""Eliminación de redundancia, paso a paso dentro de cada toma.

Una imagen por toma y una fila por ventana, en orden: los 3 cuadros de la ventana (los de su
firma pHash), cada uno con cuántos bits cambian respecto del cuadro equivalente de la última
ventana GUARDADA (una fila de arriba), y a la derecha la decisión (SE GUARDA / SE DESCARTA).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import cv2
import numpy as np

from .imaging import FONT, GREEN, PURPLE, RED, ascii_text, grid, hconcat, vconcat
from .results import Comparison
from .views_common import frame_tiles, shown_note, timecode, with_title

if TYPE_CHECKING:
    from .study import VideoStudy

FRAME_W = 150
PANEL_W = 250


def show(study: "VideoStudy", max_shots: int = 4, shots: Sequence[int] | None = None,
         frame_width: int = FRAME_W) -> None:
    """Una imagen por toma con más de una ventana, con todas sus decisiones en orden.

    ``shots``: tomas a mostrar (por defecto, las primeras ``max_shots`` con más de una ventana).
    """
    rr, sd, disp = study.redundancy_removal, study.shot_detection, study.display
    if shots is None:
        multi = [s.index for s in sd.shots if sum(1 for w in sd.windows if w.shot == s.index) > 1]
        shots = multi[:max_shots]
    for shot in shots:
        disp.image(shot_image(study, shot, frame_width), f"redundancia_toma_{shot}")

    if rr.short_kept:
        _short_image(study)


def show_comparison(study: "VideoStudy", candidate: int, frame_width: int = 220) -> None:
    """Una sola decisión, en grande (``candidate`` = índice global de la ventana)."""
    rr = study.redundancy_removal
    c = rr.comparison_of(candidate)
    if c is None:
        raise ValueError(f"la ventana {candidate} no es una ventana de L cuadros (las cortas no se comparan)")
    comps = [x for x in rr.comparisons if x.shot == c.shot]
    number = {x.candidate: k + 1 for k, x in enumerate(comps)}
    rows = [_step_row(study, c, number, len(comps), frame_width)]
    if c.reference is not None:   # la referencia arriba, como en la imagen de la toma
        ref = next(x for x in comps if x.candidate == c.reference)
        rows.insert(0, _step_row(study, ref, number, len(comps), frame_width))
    row = vconcat(rows, pad=16)
    study.display.image(with_title(row, f"Toma {c.shot}: decision sobre la ventana {number[c.candidate]}",
                                   *_rule_lines(study)), f"redundancia_v{candidate}")


def shot_image(study: "VideoStudy", shot: int, frame_width: int = FRAME_W) -> np.ndarray:
    rr, sd, fps = study.redundancy_removal, study.shot_detection, study.cfg.fps
    comps = [c for c in rr.comparisons if c.shot == shot]
    if not comps:
        raise ValueError(f"la toma {shot} no tiene ventanas de {sd.window_length} cuadros")
    number = {c.candidate: k + 1 for k, c in enumerate(comps)}
    rows = [_step_row(study, c, number, len(comps), frame_width) for c in comps]
    kept = sum(c.kept for c in comps)
    s = sd.shots[shot]
    return with_title(
        vconcat(rows, pad=16),
        f"Eliminacion de redundancia - toma {shot} ({timecode(s.start, fps)} a {timecode(s.end, fps)}): "
        f"{len(comps)} ventanas -> se guardan {kept}, se descartan {len(comps) - kept}",
        *_rule_lines(study),
    )


def _rule_lines(study: "VideoStudy") -> list[str]:
    rr, fps = study.redundancy_removal, study.cfg.fps
    L = study.shot_detection.window_length
    when = ", ".join(f"+{o / fps:g} s" for o in rr.offsets)
    return [
        f"Cada ventana ({L / fps:.2f} s) se representa con {len(rr.offsets)} cuadros ({when}).",
        "Se compara con la ULTIMA ventana GUARDADA de la toma (una fila de arriba).",
        "Cuadro a cuadro se cuenta cuantos de los 64 bits del pHash cambian.",
        f"Promedio <= {rr.threshold:g}: se parecen -> SE DESCARTA.",
        f"Promedio > {rr.threshold:g}: algo nuevo -> SE GUARDA (nueva referencia).",
    ]


def _step_row(study: "VideoStudy", c: Comparison, number: dict[int, int], n: int, width: int) -> np.ndarray:
    rr, sd, fps = study.redundancy_removal, study.shot_detection, study.cfg.fps
    thr = rr.threshold
    k = number[c.candidate]
    w = sd.windows[c.candidate]
    color = GREEN if c.kept else RED

    # Solo los 3 cuadros de esta ventana; la referencia es una fila anterior de la misma imagen.
    if c.reference is None:
        frames = frame_tiles(study, c.positions, [[f"t={timecode(i, fps)}", " "] for i in c.positions],
                             [GREEN] * len(c.positions), width=width)
        lines = ["SE GUARDA", "primera ventana", "de la toma: no hay", "con que compararla"]
    else:
        ref_k = number[c.reference]
        frames = frame_tiles(study, c.positions,
                             [[f"t={timecode(i, fps)}",
                               (f"vs ventana {ref_k}: cambian {d}/64", RED if d <= thr else GREEN)]
                              for i, d in zip(c.positions, c.distances)],
                             [color] * len(c.positions), width=width)
        if c.kept:
            lines = ["SE GUARDA", f"vs ventana {ref_k} (arriba)", f"promedio {c.distance:.1f} bits",
                     f"{c.distance:.1f} > {thr:g}: distinta", "ahora es la referencia"]
        else:
            lines = ["SE DESCARTA", f"vs ventana {ref_k} (arriba)", f"promedio {c.distance:.1f} bits",
                     f"{c.distance:.1f} <= {thr:g}: se parece", "(repetiria lo mismo)"]
    strip = hconcat(frames, pad=4)
    row = hconcat([strip, _panel(lines, color, PANEL_W, strip.shape[0])], pad=10)
    head = f"Ventana {k} de {n} ({timecode(w.start, fps)} - {timecode(w.end, fps)})"
    return with_title(row, head, color=color)


def _panel(lines: Sequence[str], color: tuple[int, int, int], width: int, height: int, big: bool = True) -> np.ndarray:
    """Recuadro con borde de color: la primera línea grande (la decisión), el resto el motivo."""
    canvas = np.full((max(height, 60), width, 3), 255, dtype=np.uint8)
    cv2.rectangle(canvas, (2, 2), (width - 3, canvas.shape[0] - 3), color, 4)
    y = 14
    for k, text in enumerate(lines):
        scale, thick, c = (0.85, 2, color) if (k == 0 and big) else (0.5, 1, (0, 0, 0))
        (_, th), base = cv2.getTextSize("Ag", FONT, scale, thick)
        y += th + 6
        if y > canvas.shape[0] - 6:
            break
        cv2.putText(canvas, ascii_text(text), (12, y), FONT, scale, c, thick, cv2.LINE_AA)
        y += base + (6 if k == 0 else 2)
    return canvas


def _short_image(study: "VideoStudy", max_items: int = 16) -> None:
    rr, sd, sc, fps = study.redundancy_removal, study.shot_detection, study.cfg.summary, study.cfg.fps
    short = [sd.all_candidates[i] for i in rr.short_kept][:max_items]
    tiles = frame_tiles(study, [w.start for w in short],
                        [[f"toma {w.shot}", f"{timecode(w.start, fps)} - {timecode(w.end, fps)}"] for w in short],
                        [PURPLE] * len(short), width=FRAME_W)
    study.display.image(
        with_title(grid(tiles, cols=8, pad=4),
                   f"Tomas cortas: se guardan sin comparar {shown_note(len(short), len(rr.short_kept), 'tomas')}",
                   f"Tomas de {sc.frames_per_clip} a {sc.window_length - 1} cuadros: tienen una sola ventana "
                   f"({sc.frames_per_clip} cuadros seguidos), asi que no hay otra con que compararla.",
                   color=PURPLE),
        "redundancia_cortas")
