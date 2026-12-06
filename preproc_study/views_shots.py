"""Detección de tomas: los cortes que encontró TransNet V2, las tomas y sus ventanas candidatas."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .imaging import (
    GRAY,
    GREEN,
    ORANGE,
    PURPLE,
    RED,
    SHOT_COLORS,
    grid,
    hconcat,
    legend,
    timeline,
    title,
    vconcat,
)
from .results import Transition
from .views_common import frame_tiles, pick_three, shown_note, spaced_extremes, timecode, transnet_tile

if TYPE_CHECKING:
    from .study import VideoStudy


def describe(study: "VideoStudy") -> str:
    sd, cfg = study.shot_detection, study.cfg
    ffr = study.frame_filtering
    lengths = np.array([s.length for s in sd.shots]) if sd.shots else np.array([0])
    in_trans = sum(t.length for t in sd.transitions)
    remainder = 0
    for s in sd.shots:
        rem = sd.remainder(s)
        if rem is not None:
            remainder += rem[1] - rem[0]
    no_cand = sum(1 for s in sd.shots if sd.shot_status(s) == "sin candidata")
    L, T, r = sd.window_length, sd.frames_per_clip, cfg.summary.stride
    lines = [
        "### Detección de tomas",
        f"- TransNet V2 recibió **{len(ffr.segments)} segmentos** ({ffr.filt.n_kept} cuadros de 48×27), cada uno con"
        f" su propio relleno, y dio una probabilidad de transición por cuadro.",
        f"- Cuadro de transición si **p > {cfg.transnet.threshold:g}** → **{in_trans} cuadros** en"
        f" {len(sd.transitions)} transiciones (cortes o transiciones graduales).",
        f"- Los tramos con p ≤ {cfg.transnet.threshold:g} son las **tomas: {len(sd.shots)}** "
        f"(longitud mín {lengths.min()}, mediana {int(np.median(lengths))}, máx {lengths.max()} cuadros).",
        f"- **Ventanas candidatas:** L = T·r = {T}·{r} = **{L} cuadros** ({L / cfg.fps:.2f} s), consecutivas y sin"
        f" solapamiento desde el inicio de cada toma → **{len(sd.windows)} ventanas**; el sobrante al final de cada"
        f" toma ({remainder} cuadros en total) se descarta.",
    ]
    if sd.short_enabled:
        lines.append(f"- **Tomas cortas** ({T} a {L - 1} cuadros): cada una aporta 1 candidata de {T} cuadros"
                     f" consecutivos (r = 1) centrada → **{len(sd.short_windows)} candidatas cortas**.")
    lines += [
        f"- Tomas sin candidata (demasiado cortas): **{no_cand}**.",
        f"- Tiempo: {sd.seconds:.2f} s",
    ]
    return "\n".join(lines)


def show(
    study: "VideoStudy",
    max_examples: int = 8,
    max_shots: int = 12,
    near_threshold: int = 4,
    transnet_input: bool = False,
) -> None:
    """Cada corte con el último cuadro de la toma anterior, los cuadros de transición (con p) y el primero
    de la siguiente; luego los picos que no llegaron al umbral y la hoja de tomas."""
    sd, disp, fps = study.shot_detection, study.display, study.cfg.fps
    n = study.decoding.n_frames
    spans = [(s.start, s.end, SHOT_COLORS[s.index % 2]) for s in sd.shots]
    spans += [(t.start, t.end, RED) for t in sd.transitions]
    marks = [(w.start, (0, 0, 0)) for w in sd.windows]
    disp.image(vconcat([timeline(n, spans, fps=fps, marks=marks),
                        legend([("toma (colores alternos)", SHOT_COLORS[0]), ("transicion p>umbral", RED),
                                ("eliminado en el filtrado", (225, 225, 225)), ("| inicio de ventana", (0, 0, 0))])]),
               "tomas_linea")

    disp.markdown("#### Transiciones detectadas\n"
                  + shown_note(min(max_examples, len(sd.transitions)), len(sd.transitions), "transiciones")
                  + "  Verde: tomas a cada lado. Rojo: cuadros con p > umbral.")
    rows = [_transition_row(study, k, t, transnet_input) for k, t in enumerate(sd.transitions[:max_examples])]
    if rows:
        disp.image(vconcat(rows, pad=12), "tomas_transiciones")

    if near_threshold > 0:
        _near_misses(study, near_threshold)

    disp.markdown("#### Tomas (primer, medio y último cuadro)\n"
                  + shown_note(min(max_shots, len(sd.shots)), len(sd.shots), "tomas")
                  + "  Use `show_shot(k)` para ver las ventanas de una toma.")
    rows = []
    for s in sd.shots[:max_shots]:
        idx = pick_three(s.start, s.end)
        tiles = frame_tiles(study, idx, [[f"#{i}  t={timecode(i, fps)}", f"p={sd.prob_line[i]:.2f}"] for i in idx],
                            [SHOT_COLORS[s.index % 2]] * len(idx), width=min(study.frames.width, 200))
        row = hconcat(tiles, pad=4)
        head = (f"toma {s.index}: cuadros {s.start}-{s.end - 1} ({s.length}, {s.length / fps:.2f} s), "
                f"segmento {s.segment} -> {sd.shot_status(s)}")
        rows.append(vconcat([title(head, row.shape[1], font_scale=0.42), row], pad=2))
    if rows:
        disp.image(grid(rows, cols=2, pad=14), "tomas_hoja")


def show_transition(study: "VideoStudy", transition: int, context: int = 3, max_frames: int = 24) -> None:
    """Todos los cuadros de una transición y ``context`` cuadros a cada lado, con p y su entrada 48×27."""
    sd = study.shot_detection
    t = sd.transitions[transition]
    n = study.decoding.n_frames
    idx = list(range(max(0, t.start - context), min(n, t.end + context)))
    if len(idx) > max_frames:
        idx = idx[:context] + sorted({int(round(v)) for v in np.linspace(t.start, t.end - 1, max_frames - 2 * context)}) \
            + idx[-context:]
    width = min(study.frames.width, 180)
    labels, borders = [], []
    for i in idx:
        p = sd.prob_line[i]
        inside = t.start <= i < t.end
        labels.append([f"#{i}  t={timecode(i, study.cfg.fps)}", (f"p={p:.3f}", RED if inside else GREEN)])
        borders.append(RED if inside else GREEN)
    tiles = frame_tiles(study, idx, labels, borders, width=width)
    small = [transnet_tile(study, i, ["48x27"], width=width) for i in idx]
    cols = [vconcat([a, b], pad=2) for a, b in zip(tiles, small)]
    study.display.markdown(f"#### Transición {transition}: cuadros {t.start}–{t.end - 1} "
                           f"(toma {t.prev_shot} → toma {t.next_shot}, p máx {t.peak:.3f})")
    study.display.image(grid(cols, cols=8, pad=4), f"transicion_{transition}")


def show_shot(study: "VideoStudy", shot: int, width: int = 180) -> None:
    """Una toma en detalle: primer y último cuadro de cada ventana, el sobrante y la candidata corta."""
    sd, fps = study.shot_detection, study.cfg.fps
    s = sd.shots[shot]
    rr = study.redundancy_removal
    disp = study.display
    disp.markdown(f"#### Toma {shot}: cuadros {s.start}–{s.end - 1} ({s.length} cuadros, {s.length / fps:.2f} s) "
                  f"→ {sd.shot_status(s)}")
    pieces = []
    for k in sd.windows_of_shot(shot):
        w = sd.all_candidates[k]
        last = w.end - 1
        kind = "candidata corta (r=1)" if w.stride == 1 else f"ventana {k}"
        color = PURPLE if w.stride == 1 else GREEN
        status = ""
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
    disp.image(grid(pieces, cols=3, pad=14), f"toma_{shot}")


def _transition_row(study: "VideoStudy", k: int, t: Transition, transnet_input: bool) -> np.ndarray:
    sd, fps = study.shot_detection, study.cfg.fps
    width = min(study.frames.width, 180)
    inside = list(range(t.start, t.end)) if t.length <= 3 else pick_three(t.start, t.end)
    idx, labels, borders = [], [], []
    if t.start > 0 and t.prev_shot is not None:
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
    row = hconcat(tiles, pad=4)
    edge = "borde de segmento" if t.prev_shot is None or t.next_shot is None else ""
    head = (f"transicion {k}: cuadros {t.start}-{t.end - 1} ({t.length}), t={timecode(t.start, fps)}, "
            f"p max {t.peak:.3f}  {edge}")
    return vconcat([title(head, row.shape[1], font_scale=0.42), row], pad=2)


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
    study.display.markdown(f"#### Picos que no llegaron al umbral (p ≤ {study.cfg.transnet.threshold:g})\n"
                           "Cuadro anterior, el del pico y el siguiente.")
    rows = []
    n = len(p)
    for i in peaks:
        idx = [j for j in (i - 1, i, i + 1) if 0 <= j < n]
        tiles = frame_tiles(study, idx, [[f"#{j}", (f"p={sd.prob_line[j]:.3f}", ORANGE if j == i else GREEN)]
                                         for j in idx],
                            [ORANGE if j == i else None for j in idx], width=min(study.frames.width, 180))
        rows.append(hconcat(tiles, pad=2))
    study.display.image(grid(rows, cols=2, pad=14), "tomas_casi_cortes")
