"""Eliminación de redundancia: cada ventana frente a la última conservada de su toma, cuadro a cuadro."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .imaging import GREEN, PURPLE, RED, bit_grid, grid, hconcat, labeled, title, vconcat
from .phash_view import hash_bits
from .results import Comparison
from .views_common import frame_tiles, shown_note, timecode

if TYPE_CHECKING:
    from .study import VideoStudy


def describe(study: "VideoStudy") -> str:
    rr, sd, sc = study.redundancy_removal, study.shot_detection, study.cfg.summary
    compared = [c for c in rr.comparisons if c.reference is not None]
    first = len(rr.comparisons) - len(compared)
    kept_by_distance = sum(1 for c in compared if c.kept)
    offsets = ", ".join(str(int(o)) for o in rr.offsets)
    lines = [
        "### Eliminación de redundancia",
        f"- **Firma** de cada ventana de {sc.window_length} cuadros: pHash de 64 bits de los cuadros en los"
        f" desplazamientos {offsets} (1 cada {sc.phash_step} cuadros), calculado sobre el gris de análisis.",
        f"- Cada ventana se compara con la **última conservada de su misma toma**; la distancia es la media de la"
        f" distancia de Hamming por posición. Si es **≤ θ_H = {rr.threshold:g}**, la ventana es redundante y se"
        " descarta.",
        f"- {len(sd.windows)} ventanas: **{first}** conservadas por ser la primera de su toma, **{kept_by_distance}**"
        f" conservadas por distancia > θ_H y **{len(rr.discarded)} descartadas**.",
    ]
    if compared:
        d = np.array([c.distance for c in compared])
        lines.append(f"- Distancias comparadas: mín {d.min():.2f}, mediana {np.median(d):.2f}, máx {d.max():.2f}.")
    if sd.short_enabled:
        lines.append(f"- Las {len(rr.short_kept)} candidatas cortas no se comparan: son la única de su toma y se"
                     " conservan siempre.")
    lines += [f"- Total conservadas: **{len(rr.kept)}** · tiempo {rr.seconds:.3f} s"]
    return "\n".join(lines)


def show(study: "VideoStudy", max_examples: int = 6, max_shots: int = 10, which: str = "closest") -> None:
    """Primero, cada toma con varias ventanas: el primer cuadro de cada ventana con su decisión.
    Después, comparaciones en detalle: los cuadros de la firma de ambas ventanas y sus bits.

    ``which``: ``"closest"`` (descartadas y conservadas más cercanas a θ_H), ``"discarded"`` o ``"kept"``.
    """
    rr, sd, disp = study.redundancy_removal, study.shot_detection, study.display
    multi = [s for s in sd.shots if sum(1 for w in sd.windows if w.shot == s.index) > 1]
    disp.markdown("#### Ventanas de cada toma (primer cuadro)\n"
                  + shown_note(min(max_shots, len(multi)), len(multi), "tomas con más de una ventana")
                  + "  Verde: conservada. Rojo: descartada. La distancia es contra la ventana indicada.")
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
        tiles = frame_tiles(study, [c.positions[0] for c in comps], labels, borders,
                            width=min(study.frames.width, 160))
        row = grid(tiles, cols=8, pad=4)
        rows.append(vconcat([title(f"toma {s.index}: {len(comps)} ventanas, "
                                   f"{sum(c.kept for c in comps)} conservadas", row.shape[1], font_scale=0.45), row],
                            pad=2))
    if rows:
        disp.image(vconcat(rows, pad=14), "redundancia_tomas")

    compared = [c for c in rr.comparisons if c.reference is not None]
    if which == "discarded":
        chosen = [c for c in compared if not c.kept]
    elif which == "kept":
        chosen = sorted((c for c in compared if c.kept), key=lambda c: c.distance)
    else:
        chosen = sorted(compared, key=lambda c: abs(c.distance - rr.threshold))
    disp.markdown("#### Comparaciones en detalle\n" + shown_note(min(max_examples, len(chosen)), len(chosen),
                                                              "comparaciones")
                  + "  Fila 1: ventana de referencia. Fila 2: ventana candidata. Fila 3: bits del pHash de la"
                    " candidata, en rojo los que difieren de la referencia.  Use `show_comparison(v)` o"
                    " `show_phash(i, j)` para más detalle.")
    for c in chosen[:max_examples]:
        disp.image(comparison_image(study, c), f"redundancia_v{c.candidate}")

    if rr.short_kept:
        short = [sd.all_candidates[i] for i in rr.short_kept][:max_examples * 2]
        tiles = frame_tiles(study, [w.start for w in short],
                            [[f"corta {k} toma {w.shot}", f"#{w.start}-{w.end - 1} r=1"]
                             for k, w in zip(rr.short_kept, short)],
                            [PURPLE] * len(short), width=min(study.frames.width, 160))
        disp.markdown("#### Candidatas cortas (conservadas sin comparar)\n"
                      + shown_note(len(short), len(rr.short_kept), "candidatas cortas"))
        disp.image(grid(tiles, cols=8, pad=4), "redundancia_cortas")


def show_comparison(study: "VideoStudy", candidate: int) -> None:
    rr = study.redundancy_removal
    c = rr.comparison_of(candidate)
    if c is None:
        raise ValueError(f"la ventana {candidate} no es una ventana de L cuadros (las cortas no se comparan)")
    if c.reference is None:
        study.display.markdown(f"La ventana {candidate} es la primera de la toma {c.shot}: se conserva sin comparar.")
        tiles = frame_tiles(study, c.positions, [[f"#{i}"] for i in c.positions], [GREEN] * len(c.positions))
        study.display.image(hconcat(tiles), f"redundancia_v{candidate}")
        return
    study.display.image(comparison_image(study, c, width=min(study.frames.width, 240)), f"redundancia_v{candidate}")


def comparison_image(study: "VideoStudy", c: Comparison, width: int | None = None) -> np.ndarray:
    rr = study.redundancy_removal
    fps = study.cfg.fps
    width = width or min(study.frames.width, 200)
    cand_sig = rr.signatures[c.candidate]
    ref_sig = rr.signatures[c.reference]
    ref_tiles = frame_tiles(study, c.ref_positions,
                            [[f"ref v{c.reference} #{i}", f"t={timecode(i, fps)}"] for i in c.ref_positions],
                            [GREEN] * len(c.ref_positions), width=width)
    color = GREEN if c.kept else RED
    cand_tiles = frame_tiles(study, c.positions,
                             [[f"cand v{c.candidate} #{i}", f"t={timecode(i, fps)}"] for i in c.positions],
                             [color] * len(c.positions), width=width)
    columns = []
    for k in range(len(c.positions)):
        rb, cb = hash_bits(ref_sig[k]), hash_bits(cand_sig[k])
        bits = hconcat([labeled(bit_grid(rb, cell=11), ["ref"]),
                        labeled(bit_grid(cb, cell=11, highlight=rb != cb), [f"H={c.distances[k]}"])], pad=6)
        columns.append(vconcat([ref_tiles[k], cand_tiles[k], bits], pad=4))
    body = hconcat(columns, pad=10)
    decision = "CONSERVADA" if c.kept else "DESCARTADA (redundante)"
    op = ">" if c.kept else "<="
    head = (f"toma {c.shot}: v{c.candidate} vs v{c.reference}  media H = {c.distance:.2f} {op} {rr.threshold:g}"
            f"  -> {decision}")
    return labeled(vconcat([title(head, body.shape[1], font_scale=0.45, color=color), body], pad=2), [],
                   border=color)
