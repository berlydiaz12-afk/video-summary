"""Filtrado de cuadros: qué cuadros se eliminaron, por qué, y qué quedó cerca del umbral."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from preproc.structs import true_runs

from .imaging import GREEN, ORANGE, RED, diff_map, grid, hconcat, labeled, legend, resize_to_width, timeline, title, vconcat
from .results import REASON_BLANK, RemovedRun
from .views_common import frame_tiles, pick_three, shown_note, spaced_extremes, timecode

if TYPE_CHECKING:
    from .study import VideoStudy


def describe(study: "VideoStudy") -> str:
    r, fc = study.frame_filtering, study.cfg.filter
    f = r.filt
    n = len(f.blank)
    both = int((f.blank & f.static).sum())
    blank_runs = sum(1 for x in r.runs if x.reason == REASON_BLANK)
    static_runs = len(r.runs) - blank_runs
    seg_len = [s.length for s in r.segments]
    lines = [
        "### Filtrado de cuadros",
        f"- **Negro o uniforme:** media < θ_L = {fc.luma_threshold:g} **o** desviación < θ_σ = {fc.std_threshold:g}"
        f" (sobre el gris de análisis) → **{f.n_blank}** cuadros en {blank_runs} tramos.",
        f"- **Pantalla fija:** d_k (diferencia absoluta media con el cuadro anterior) < θ_E = {fc.static_threshold:g}"
        f" durante ≥ {fc.static_min_frames} cuadros ({fc.static_min_frames / study.cfg.fps:.2f} s); se elimina"
        f" también el primer cuadro del tramo → **{f.n_static}** cuadros en {static_runs} tramos.",
        f"- Eliminados en total: **{f.n_removed}** de {n} ({100 * f.n_removed / max(n, 1):.1f} %)"
        + (f", {both} cumplen ambos criterios" if both else "") + f". Conservados: **{f.n_kept}**.",
        f"- Los conservados forman **{len(r.segments)} segmentos** contiguos"
        + (f" (de {min(seg_len)} a {max(seg_len)} cuadros)" if seg_len else "")
        + ". TransNet V2 procesa cada segmento por separado.",
        f"- Tiempo: {r.seconds:.3f} s",
    ]
    return "\n".join(lines)


def show(
    study: "VideoStudy",
    max_examples: int = 6,
    near_threshold: int = 6,
    max_segments: int = 12,
) -> None:
    """Para cada tramo eliminado: el cuadro conservado anterior, el primero, el del medio y el último
    del tramo, y el conservado siguiente. Luego los cuadros conservados más cercanos a cada umbral,
    los tramos casi fijos demasiado cortos y el inicio/fin de cada segmento."""
    r, disp = study.frame_filtering, study.display
    n = len(r.mean)
    fps = study.cfg.fps
    spans = [(x.start, x.end, RED if x.reason == REASON_BLANK else ORANGE) for x in r.runs]
    spans = [(s.start, s.end, GREEN) for s in r.segments] + spans
    bar = vconcat([timeline(n, spans, fps=fps),
                   legend([("conservado", GREEN), ("negro/uniforme", RED), ("pantalla fija", ORANGE)])])
    disp.image(bar, "filtrado_linea")

    for reason, name in ((REASON_BLANK, "negros o uniformes"), ("pantalla_fija", "de pantalla fija")):
        runs = [x for x in r.runs if x.reason == reason]
        disp.markdown(f"#### Tramos {name}\n" + shown_note(min(len(runs), max_examples), len(runs), "tramos"))
        rows = [_run_row(study, k, x) for k, x in enumerate(runs[:max_examples])]
        if rows:
            disp.image(vconcat(rows, pad=12), f"filtrado_{reason}")

    if near_threshold > 0:
        _near_threshold(study, near_threshold)
        _short_static(study, near_threshold)

    segs = r.segments[:max_segments]
    if segs:
        disp.markdown("#### Segmentos resultantes (primer y último cuadro)\n"
                      + shown_note(len(segs), len(r.segments), "segmentos"))
        idx, labels = [], []
        for k, s in enumerate(segs):
            idx += [s.start, s.end - 1]
            labels += [[f"segmento {k} inicio #{s.start}", f"t={timecode(s.start, fps)}  {s.length} cuadros"],
                       [f"segmento {k} fin #{s.end - 1}", f"t={timecode(s.end - 1, fps)}"]]
        tiles = frame_tiles(study, idx, labels, [GREEN] * len(idx), width=min(study.frames.width, 200))
        pairs = [hconcat(tiles[a:a + 2], pad=2) for a in range(0, len(tiles), 2)]
        disp.image(grid(pairs, cols=3, pad=14), "filtrado_segmentos")


def show_run(study: "VideoStudy", run: int, max_frames: int = 48, cols: int = 8) -> None:
    """Todos los cuadros de un tramo eliminado (hasta ``max_frames``) con su medida."""
    r = study.frame_filtering
    x = r.runs[run]
    idx = list(range(x.start, x.end))
    if len(idx) > max_frames:
        idx = sorted({int(round(v)) for v in np.linspace(x.start, x.end - 1, max_frames)})
    tiles = frame_tiles(study, idx, [_measure_lines(study, i, x.reason) for i in idx], [RED] * len(idx),
                        width=min(study.frames.width, 180))
    study.display.markdown(f"#### Tramo {run} ({_reason_text(x.reason)}): cuadros {x.start}–{x.end - 1}, "
                           f"{x.length} cuadros ({x.length / study.cfg.fps:.2f} s)")
    study.display.image(grid(tiles, cols=cols, pad=4), f"filtrado_tramo_{run}")


def _run_row(study: "VideoStudy", k: int, x: RemovedRun) -> np.ndarray:
    r = study.frame_filtering
    n = len(r.mean)
    kept = r.kept_mask
    inside = pick_three(x.start, x.end)
    idx, labels, borders = [], [], []
    before = next((i for i in range(x.start - 1, -1, -1) if kept[i]), None)
    after = next((i for i in range(x.end, n) if kept[i]), None)
    if before is not None:
        idx.append(before)
        labels.append([f"#{before} conservado (antes)", *_measure_lines(study, before, x.reason)[1:]])
        borders.append(GREEN)
    for i in inside:
        idx.append(i)
        labels.append(_measure_lines(study, i, x.reason))
        borders.append(RED)
    if after is not None:
        idx.append(after)
        labels.append([f"#{after} conservado (despues)", *_measure_lines(study, after, x.reason)[1:]])
        borders.append(GREEN)
    width = min(study.frames.width, 200)
    tiles = frame_tiles(study, idx, labels, borders, width=width)
    if x.reason != REASON_BLANK and len(inside) > 1:
        a, b = study.frames.get([inside[0], inside[-1]])
        dm = resize_to_width(diff_map(a, b, gain=8), width)
        tiles.append(labeled(dm, ["|ultimo - primero| x8", f"media d_k={r.diff[x.start + 1:x.end].mean():.3f}"]))
    head = (f"tramo {k}: {_reason_text(x.reason)}  cuadros {x.start}-{x.end - 1} ({x.length}, "
            f"{x.length / study.cfg.fps:.2f} s)  t={timecode(x.start, study.cfg.fps)}")
    row = hconcat(tiles, pad=6)
    return vconcat([title(head, row.shape[1], font_scale=0.45), row], pad=2)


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
    """Cuadros conservados con la media o la desviación más cercanas a θ_L y θ_σ (sobrevivieron por poco)."""
    r, fc = study.frame_filtering, study.cfg.filter
    kept = r.kept_mask
    gap = study.cfg.fps  # un ejemplo por segundo como máximo
    for values, thr, name in ((r.mean, fc.luma_threshold, "media"), (r.std, fc.std_threshold, "desviacion")):
        idx = spaced_extremes(values, kept, k, gap)
        if not idx:
            continue
        labels = [[f"#{i}  t={timecode(i, study.cfg.fps)}", (f"{name} {values[i]:.1f} (umbral {thr:g})", GREEN)]
                  for i in idx]
        tiles = frame_tiles(study, idx, labels, [GREEN] * len(idx), width=min(study.frames.width, 200))
        study.display.markdown(f"#### Conservados con la {name} más baja (los más cercanos al umbral {thr:g})")
        study.display.image(hconcat(tiles, pad=6), f"filtrado_cerca_{name}")


def _short_static(study: "VideoStudy", k: int) -> None:
    """Tramos con d_k < θ_E que no se eliminaron por ser más cortos que ``static_min_frames``."""
    r, fc = study.frame_filtering, study.cfg.filter
    below = r.diff < fc.static_threshold
    runs = [(a - 1, b) for a, b in true_runs(below) if b - (a - 1) < fc.static_min_frames]
    runs = [(a, b) for a, b in runs if not r.filt.removed[a:b].all()]
    if not runs:
        return
    runs.sort(key=lambda ab: ab[1] - ab[0], reverse=True)
    study.display.markdown(
        f"#### Casi pantalla fija: d_k < θ_E pero menos de {fc.static_min_frames} cuadros (se conservan)\n"
        + shown_note(min(k, len(runs)), len(runs), "tramos (los más largos primero)"))
    width = min(study.frames.width, 200)
    rows = []
    for a, b in runs[:k]:
        idx = pick_three(a, b)
        tiles = frame_tiles(study, idx, [_measure_lines(study, i, "pantalla_fija") for i in idx],
                            [ORANGE] * len(idx), width=width)
        fa, fb = study.frames.get([idx[0], idx[-1]])
        tiles.append(labeled(resize_to_width(diff_map(fa, fb, gain=8), width), ["|ultimo - primero| x8"]))
        row = hconcat(tiles, pad=6)
        rows.append(vconcat([title(f"cuadros {a}-{b - 1} ({b - a} < {fc.static_min_frames})", row.shape[1],
                                   font_scale=0.45), row], pad=2))
    study.display.image(vconcat(rows, pad=12), "filtrado_casi_fijos")


def _reason_text(reason: str) -> str:
    return "negro/uniforme" if reason == REASON_BLANK else "pantalla fija"
