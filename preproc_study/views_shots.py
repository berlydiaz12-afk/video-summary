"""Detección de tomas: los cortes que encontró TransNet V2, las tomas y sus ventanas candidatas."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .imaging import GRAY, GREEN, ORANGE, PURPLE, RED, SHOT_COLORS, grid, hconcat, vconcat
from .results import Transition
from .views_common import frame_tiles, pick_three, shown_note, spaced_extremes, timecode, transnet_tile, with_title

if TYPE_CHECKING:
    from .study import VideoStudy


def show(
    study: "VideoStudy",
    max_examples: int = 8,
    max_shots: int = 12,
    near_threshold: int = 4,
    transnet_input: bool = False,
) -> None:
    """Cada transición: último cuadro de la toma anterior | cuadros con p > umbral | primero de la siguiente.
    Luego los picos que no llegaron al umbral y la hoja de tomas."""
    sd, disp, cfg = study.shot_detection, study.display, study.cfg
    thr = cfg.transnet.threshold
    L, T = sd.window_length, sd.frames_per_clip
    totals = (f"{len(study.frame_filtering.segments)} segmentos -> {len(sd.transitions)} transiciones, "
              f"{len(sd.shots)} tomas, {len(sd.windows)} ventanas de {L} cuadros"
              + (f", {len(sd.short_windows)} candidatas cortas ({T} cuadros, r=1)" if sd.short_enabled else ""))

    if sd.transitions:
        rows = [_transition_row(study, k, t, transnet_input) for k, t in enumerate(sd.transitions[:max_examples])]
        disp.image(with_title(vconcat(rows, pad=12),
                              f"Transiciones {shown_note(len(rows), len(sd.transitions), 'transiciones')}",
                              f"rojo: cuadros con p > {thr:g} (TransNet V2); verde: tomas a cada lado",
                              totals),
                   "tomas_transiciones")

    if near_threshold > 0:
        _near_misses(study, near_threshold)

    rows = []
    for s in sd.shots[:max_shots]:
        idx = pick_three(s.start, s.end)
        tiles = frame_tiles(study, idx, [[f"#{i}  t={timecode(i, cfg.fps)}", f"p={sd.prob_line[i]:.2f}"] for i in idx],
                            [SHOT_COLORS[s.index % 2]] * len(idx), width=min(study.frames.width, 200))
        head = (f"toma {s.index}: {s.start}-{s.end - 1} ({s.length}, {s.length / cfg.fps:.2f} s) "
                f"-> {sd.shot_status(s)}")
        rows.append(with_title(hconcat(tiles, pad=4), "", head))
    if rows:
        disp.image(with_title(grid(rows, cols=2, pad=14),
                              f"Tomas {shown_note(len(rows), len(sd.shots), 'tomas')}",
                              f"primer, medio y ultimo cuadro; ventanas de {L} cuadros sin solapamiento desde el "
                              f"inicio de la toma"),
                   "tomas_hoja")


def show_transition(study: "VideoStudy", transition: int, context: int = 3, max_frames: int = 24) -> None:
    """Todos los cuadros de una transición y ``context`` a cada lado, con p y su entrada 48×27."""
    sd = study.shot_detection
    t = sd.transitions[transition]
    n = study.decoding.n_frames
    idx = list(range(max(0, t.start - context), min(n, t.end + context)))
    if len(idx) > max_frames:
        inner = max(1, max_frames - 2 * context)
        idx = idx[:context] + sorted({int(round(v)) for v in np.linspace(t.start, t.end - 1, inner)}) + idx[-context:]
    width = min(study.frames.width, 180)
    labels, borders = [], []
    for i in idx:
        inside = t.start <= i < t.end
        labels.append([f"#{i}  t={timecode(i, study.cfg.fps)}", (f"p={sd.prob_line[i]:.3f}", RED if inside else GREEN)])
        borders.append(RED if inside else GREEN)
    tiles = frame_tiles(study, idx, labels, borders, width=width)
    cols = [vconcat([a, transnet_tile(study, i, ["48x27"], width=width)], pad=2) for a, i in zip(tiles, idx)]
    study.display.image(with_title(grid(cols, cols=8, pad=4),
                                   f"Transicion {transition}: cuadros {t.start}-{t.end - 1}",
                                   f"toma {t.prev_shot} -> toma {t.next_shot}, p max {t.peak:.3f}; "
                                   "abajo, la entrada 48x27 de TransNet"),
                        f"transicion_{transition}")


def show_shot(study: "VideoStudy", shot: int, width: int = 180) -> None:
    """Una toma en detalle: primer y último cuadro de cada ventana, el sobrante y la candidata corta."""
    sd, fps = study.shot_detection, study.cfg.fps
    s = sd.shots[shot]
    rr = study.redundancy_removal
    pieces = []
    for k in sd.windows_of_shot(shot):
        w = sd.all_candidates[k]
        last = w.end - 1
        kind = "candidata corta (r=1)" if w.stride == 1 else f"ventana {k}"
        color = PURPLE if w.stride == 1 else GREEN
        status = " "
        if rr is not None:
            ok = k in rr.kept
            status = "conservada" if ok else "descartada (redundante)"
            color = color if ok else RED
        tiles = frame_tiles(study, [w.start, last],
                            [[f"{kind} inicio #{w.start}", status], [f"fin #{last}", f"t={timecode(last, fps)}"]],
                            [color, color], width=width)
        pieces.append(hconcat(tiles, pad=2))
    rem = sd.remainder(s)
    if rem is not None:
        a, b = rem
        tiles = frame_tiles(study, [a, b - 1], [[f"sobrante #{a}", f"{b - a} cuadros"], [f"fin #{b - 1}", "descartado"]],
                            [GRAY, GRAY], width=width)
        pieces.append(hconcat(tiles, pad=2))
    if not pieces:
        idx = pick_three(s.start, s.end)
        pieces = [hconcat(frame_tiles(study, idx, [[f"#{i}", "sin candidata"] for i in idx], [GRAY] * len(idx),
                                      width=width), pad=2)]
    study.display.image(with_title(grid(pieces, cols=3, pad=14),
                                   f"Toma {shot}: cuadros {s.start}-{s.end - 1} ({s.length}, {s.length / fps:.2f} s)",
                                   f"{sd.shot_status(s)}; cada par = inicio y fin de una candidata"),
                        f"toma_{shot}")


def _transition_row(study: "VideoStudy", k: int, t: Transition, transnet_input: bool) -> np.ndarray:
    sd, fps = study.shot_detection, study.cfg.fps
    width = min(study.frames.width, 180)
    inside = list(range(t.start, t.end)) if t.length <= 3 else pick_three(t.start, t.end)
    idx, labels, borders = [], [], []
    if t.prev_shot is not None:
        idx.append(t.start - 1)
        labels.append([f"toma {t.prev_shot} ultimo #{t.start - 1}", f"p={sd.prob_line[t.start - 1]:.2f}"])
        borders.append(GREEN)
    for i in inside:
        idx.append(i)
        labels.append([f"transicion #{i}", (f"p={sd.prob_line[i]:.3f}", RED)])
        borders.append(RED)
    if t.next_shot is not None:
        idx.append(t.end)
        labels.append([f"toma {t.next_shot} primero #{t.end}", f"p={sd.prob_line[t.end]:.2f}"])
        borders.append(GREEN)
    tiles = frame_tiles(study, idx, labels, borders, width=width)
    if transnet_input:
        tiles = [vconcat([a, transnet_tile(study, i, ["48x27"], width=width)], pad=2) for a, i in zip(tiles, idx)]
    edge = "  (borde de segmento)" if t.prev_shot is None or t.next_shot is None else ""
    head = f"transicion {k}: {t.start}-{t.end - 1} ({t.length} cuadros), t={timecode(t.start, fps)}{edge}"
    return with_title(hconcat(tiles, pad=4), "", head)


def _near_misses(study: "VideoStudy", k: int) -> None:
    """Cuadros dentro de tomas con la p más alta: casi se declararon transición."""
    sd = study.shot_detection
    p = np.nan_to_num(sd.prob_line, nan=-1.0)
    in_shot = np.zeros(len(p), dtype=bool)
    for s in sd.shots:
        in_shot[s.start:s.end] = True
    peaks = [i for i in spaced_extremes(p, in_shot, k, study.cfg.fps, largest=True) if p[i] > 0.05]
    if not peaks:
        return
    rows = []
    n = len(p)
    for i in peaks:
        idx = [j for j in (i - 1, i, i + 1) if 0 <= j < n]
        tiles = frame_tiles(study, idx, [[f"#{j}", (f"p={sd.prob_line[j]:.3f}", ORANGE if j == i else GREEN)]
                                         for j in idx],
                            [ORANGE if j == i else None for j in idx], width=min(study.frames.width, 180))
        rows.append(hconcat(tiles, pad=2))
    study.display.image(with_title(grid(rows, cols=2, pad=14),
                                   f"Casi transiciones: picos con p <= {study.cfg.transnet.threshold:g}",
                                   "naranja: cuadro del pico (sigue dentro de la toma); a los lados, sus vecinos"),
                        "tomas_casi_cortes")
