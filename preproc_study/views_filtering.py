"""Filtrado de cuadros: los cuadros eliminados, con su medida y los conservados que los rodean."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from preproc.structs import true_runs

from .imaging import GREEN, ORANGE, RED, grid, hconcat, vconcat
from .results import REASON_BLANK, REASON_STATIC, RemovedRun
from .views_common import frame_tiles, pick_three, shown_note, spaced_extremes, timecode, with_title

if TYPE_CHECKING:
    from .study import VideoStudy


def show(
    study: "VideoStudy",
    max_examples: int = 6,
    near_threshold: int = 6,
    max_segments: int = 12,
) -> None:
    """Para cada tramo eliminado: conservado anterior | primero, medio y último del tramo | conservado
    siguiente. Luego los conservados más cercanos a cada umbral, los tramos casi fijos demasiado cortos
    y el primer y último cuadro de cada segmento."""
    r, fc, disp = study.frame_filtering, study.cfg.filter, study.display
    f = r.filt
    n = len(f.blank)
    criteria = {
        REASON_BLANK: f"media < {fc.luma_threshold:g} o desv < {fc.std_threshold:g}",
        REASON_STATIC: f"d_k < {fc.static_threshold:g} durante >= {fc.static_min_frames} cuadros",
    }
    totals = (f"eliminados {f.n_removed} de {n} ({100 * f.n_removed / max(n, 1):.1f} %): "
              f"{f.n_blank} negros/uniformes, {f.n_static} pantalla fija  ->  {f.n_kept} conservados en "
              f"{len(r.segments)} segmentos")

    for reason, name in ((REASON_BLANK, "negros o uniformes"), (REASON_STATIC, "de pantalla fija")):
        runs = [x for x in r.runs if x.reason == reason]
        if not runs:
            continue
        rows = [_run_row(study, k, x) for k, x in enumerate(runs[:max_examples])]
        disp.image(with_title(vconcat(rows, pad=12),
                              f"Filtrado: tramos {name} {shown_note(len(rows), len(runs), 'tramos')}",
                              f"criterio: {criteria[reason]}  (rojo = eliminado, verde = conservado)",
                              totals),
                   f"filtrado_{reason}")

    if near_threshold > 0:
        _near_threshold(study, near_threshold)
        _short_static(study, near_threshold)

    segs = r.segments[:max_segments]
    if segs:
        idx, labels = [], []
        for k, s in enumerate(segs):
            idx += [s.start, s.end - 1]
            labels += [[f"segmento {k} inicio #{s.start}", f"t={timecode(s.start, study.cfg.fps)}  {s.length} cuadros"],
                       [f"segmento {k} fin #{s.end - 1}", f"t={timecode(s.end - 1, study.cfg.fps)}"]]
        tiles = frame_tiles(study, idx, labels, [GREEN] * len(idx), width=min(study.frames.width, 200))
        pairs = [hconcat(tiles[a:a + 2], pad=2) for a in range(0, len(tiles), 2)]
        disp.image(with_title(grid(pairs, cols=3, pad=14),
                              f"Segmentos que pasan a TransNet {shown_note(len(segs), len(r.segments), 'segmentos')}",
                              "primer y ultimo cuadro de cada tramo continuo de cuadros conservados"),
                   "filtrado_segmentos")


def show_run(study: "VideoStudy", run: int, max_frames: int = 48, cols: int = 8) -> None:
    """Todos los cuadros de un tramo eliminado (hasta ``max_frames``) con su medida."""
    x = study.frame_filtering.runs[run]
    idx = list(range(x.start, x.end))
    if len(idx) > max_frames:
        idx = sorted({int(round(v)) for v in np.linspace(x.start, x.end - 1, max_frames)})
    tiles = frame_tiles(study, idx, [_measure_lines(study, i, x.reason) for i in idx], [RED] * len(idx),
                        width=min(study.frames.width, 180))
    study.display.image(with_title(grid(tiles, cols=cols, pad=4),
                                   f"Tramo {run} ({_reason_text(x.reason)}): cuadros {x.start}-{x.end - 1}, "
                                   f"{x.length} cuadros ({x.length / study.cfg.fps:.2f} s)",
                                   f"{len(idx)} cuadros mostrados"),
                        f"filtrado_tramo_{run}")


def _run_row(study: "VideoStudy", k: int, x: RemovedRun) -> np.ndarray:
    r = study.frame_filtering
    n = len(r.mean)
    kept = r.kept_mask
    idx, labels, borders = [], [], []
    before = next((i for i in range(x.start - 1, -1, -1) if kept[i]), None)
    after = next((i for i in range(x.end, n) if kept[i]), None)
    if before is not None:
        idx.append(before)
        labels.append([f"#{before} conservado (antes)", *_measure_lines(study, before, x.reason)[1:]])
        borders.append(GREEN)
    for i in pick_three(x.start, x.end):
        idx.append(i)
        labels.append(_measure_lines(study, i, x.reason))
        borders.append(RED)
    if after is not None:
        idx.append(after)
        labels.append([f"#{after} conservado (despues)", *_measure_lines(study, after, x.reason)[1:]])
        borders.append(GREEN)
    tiles = frame_tiles(study, idx, labels, borders, width=min(study.frames.width, 200))
    head = (f"tramo {k}: cuadros {x.start}-{x.end - 1} ({x.length} cuadros, {x.length / study.cfg.fps:.2f} s), "
            f"t={timecode(x.start, study.cfg.fps)}")
    return with_title(hconcat(tiles, pad=6), "", head)


def _measure_lines(study: "VideoStudy", i: int, reason: str) -> list:
    r, fc = study.frame_filtering, study.cfg.filter
    if reason == REASON_BLANK:
        m, s = r.mean[i], r.std[i]
        return [f"#{i}  t={timecode(i, study.cfg.fps)}",
                (f"media {m:.1f}", RED if m < fc.luma_threshold else GREEN),
                (f"desv {s:.1f}", RED if s < fc.std_threshold else GREEN)]
    d = r.diff[i]
    d_txt = "d_k=inf (primer cuadro)" if not np.isfinite(d) else f"d_k={d:.3f}"
    return [f"#{i}  t={timecode(i, study.cfg.fps)}",
            (d_txt, RED if np.isfinite(d) and d < fc.static_threshold else GREEN)]


def _near_threshold(study: "VideoStudy", k: int) -> None:
    """Cuadros conservados con la media o la desviación más bajas (sobrevivieron por poco)."""
    r, fc = study.frame_filtering, study.cfg.filter
    kept = r.kept_mask
    for values, thr, name in ((r.mean, fc.luma_threshold, "media"), (r.std, fc.std_threshold, "desviacion")):
        idx = spaced_extremes(values, kept, k, study.cfg.fps)
        if not idx:
            continue
        labels = [[f"#{i}  t={timecode(i, study.cfg.fps)}", (f"{name} {values[i]:.1f}", GREEN)] for i in idx]
        tiles = frame_tiles(study, idx, labels, [GREEN] * len(idx), width=min(study.frames.width, 200))
        study.display.image(with_title(hconcat(tiles, pad=6),
                                       f"Conservados con la {name} mas baja (umbral {thr:g})",
                                       "los cuadros que menos margen tuvieron para no ser eliminados"),
                            f"filtrado_cerca_{name}")


def _short_static(study: "VideoStudy", k: int) -> None:
    """Tramos con d_k < θ_E que se conservaron por ser más cortos que ``static_min_frames``."""
    r, fc = study.frame_filtering, study.cfg.filter
    below = r.diff < fc.static_threshold
    runs = [(a - 1, b) for a, b in true_runs(below) if b - (a - 1) < fc.static_min_frames]
    runs = [(a, b) for a, b in runs if not r.filt.removed[a:b].all()]
    if not runs:
        return
    runs.sort(key=lambda ab: ab[1] - ab[0], reverse=True)
    rows = []
    for a, b in runs[:k]:
        idx = pick_three(a, b)
        tiles = frame_tiles(study, idx, [_measure_lines(study, i, REASON_STATIC) for i in idx],
                            [ORANGE] * len(idx), width=min(study.frames.width, 200))
        rows.append(with_title(hconcat(tiles, pad=6), "", f"cuadros {a}-{b - 1}: {b - a} < {fc.static_min_frames}"))
    study.display.image(with_title(vconcat(rows, pad=12),
                                   f"Casi pantalla fija, conservados {shown_note(len(rows), len(runs), 'tramos')}",
                                   f"d_k < {fc.static_threshold:g} pero menos de {fc.static_min_frames} cuadros seguidos"),
                        "filtrado_casi_fijos")


def _reason_text(reason: str) -> str:
    return "negro/uniforme" if reason == REASON_BLANK else "pantalla fija"
