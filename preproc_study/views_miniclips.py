"""Miniclips: los T cuadros reales de cada miniclip, en orden temporal."""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from preproc.pipeline import clip_stride
from preproc.selection import FALLBACK_EMPTY, KIND_LONGEST, KIND_SHORT

from .imaging import GREEN, LIGHT, ORANGE, PURPLE, grid, legend, timeline, title, vconcat
from .views_common import frame_tiles, shown_note, timecode

if TYPE_CHECKING:
    from .study import VideoStudy

KIND_COLORS = {KIND_SHORT: PURPLE, KIND_LONGEST: ORANGE}


def describe(study: "VideoStudy") -> str:
    mc, sd, cfg = study.miniclips, study.shot_detection, study.cfg
    T, r, fps = cfg.summary.frames_per_clip, cfg.summary.stride, cfg.fps
    useful = sum(s.length for s in sd.shots)
    kinds = ", ".join(f"{v} {k}" for k, v in mc.kinds.items())
    lines = ["### Miniclips"]
    if mc.case == FALLBACK_EMPTY:
        c = mc.miniclips[0]
        shot = sd.shots[c.shot]
        lines += [
            "- **Respaldo N = 0:** ninguna candidata sobrevivió, así que se arma un único miniclip con la toma más"
            f" larga (toma {shot.index}, {shot.length} cuadros): T = {T} índices `inicio + ⌊(2i+1)·longitud / {2 * T}⌋`"
            + (" (la toma es más corta que T: se repiten cuadros)." if shot.length < T else "."),
        ]
    else:
        lines += [
            f"- Cada candidata conservada es un miniclip (sin selección por movimiento), en orden temporal:"
            f" **{len(mc.miniclips)} miniclips** ({kinds}).",
            f"- Ventana de {T * r} cuadros → T = {T} cuadros tomando 1 de cada r = {r} (índices `inicio + {r}·i`):"
            f" {T * r / fps:.2f} s reales por miniclip.",
        ]
        if mc.kinds.get(KIND_SHORT):
            lines.append(f"- Candidata corta → {T} cuadros consecutivos (r = 1): {T / fps:.2f} s.")
    lines += [
        f"- Cuadros entregados: {len(mc.miniclips) * T} ({mc.n_unique} distintos) de {useful} cuadros útiles tras"
        f" la detección de tomas ({100 * mc.n_unique / max(useful, 1):.1f} %).",
        "- m_j (diferencia absoluta media entre cuadros consecutivos del miniclip, en el gris de análisis) se"
        " registra solo como descriptor.",
    ]
    return "\n".join(lines)


def show(study: "VideoStudy", max_clips: int = 6, clips: Sequence[int] | None = None,
         thumb_width: int = 120, per_row: int = 8) -> None:
    """Para cada miniclip, sus T cuadros reales con su índice en la línea de tiempo."""
    mc, sd, disp, fps = study.miniclips, study.shot_detection, study.display, study.cfg.fps
    n = study.decoding.n_frames
    spans = [(s.start, s.end, LIGHT) for s in sd.shots]
    spans = [(0, n, (245, 245, 245))] + spans
    spans += [(c.frame_indices[0], c.frame_indices[-1] + 1, KIND_COLORS.get(c.kind, GREEN)) for c in mc.miniclips]
    disp.image(vconcat([timeline(n, spans, fps=fps),
                        legend([("miniclip de ventana", GREEN), ("miniclip de toma corta", PURPLE),
                                ("respaldo N=0", ORANGE), ("toma", LIGHT)])]), "miniclips_linea")

    order = list(clips) if clips is not None else list(range(min(max_clips, len(mc.miniclips))))
    disp.markdown("#### Cuadros de cada miniclip\n" + shown_note(len(order), len(mc.miniclips), "miniclips")
                  + "  Use `show_miniclips(clips=[...])` para elegir cuáles.")
    for k in order:
        disp.image(miniclip_sheet(study, k, thumb_width, per_row), f"miniclip_{k:03d}")


def miniclip_sheet(study: "VideoStudy", k: int, thumb_width: int = 120, per_row: int = 8):
    mc, fps = study.miniclips, study.cfg.fps
    c = mc.miniclips[k]
    color = KIND_COLORS.get(c.kind, GREEN)
    stride = clip_stride(c)
    idx = list(c.frame_indices)
    tiles = frame_tiles(study, idx, [[f"{j}: #{i}", f"t={timecode(i, fps)}"] for j, i in enumerate(idx)],
                        [color] * len(idx), width=thumb_width)
    body = grid(tiles, cols=per_row, pad=3)
    window = f"ventana {c.candidate_index}" if c.candidate_index is not None else "sin ventana"
    head = (f"miniclip {k}: {window}, {c.kind}, toma {c.shot}, t={timecode(c.start, fps)}, "
            f"r={stride if stride is not None else 'variable'}, m_j={c.motion:.3f}"
            + (", respaldo" if c.fallback else ""))
    return vconcat([title(head, body.shape[1], font_scale=0.45, color=color), body], pad=2)
