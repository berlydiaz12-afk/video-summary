"""Decodificación: cada cuadro real junto a lo que ven los procedimientos (gris de análisis y 48×27)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import numpy as np

from .imaging import GRAY, GREEN, ORANGE, RED, grid, hconcat, vconcat
from .views_common import analysis_gray_tile, frame_tiles, timecode, transnet_tile, with_title

if TYPE_CHECKING:
    from .study import VideoStudy


def show(study: "VideoStudy", samples: int = 6, consecutive: int = 8) -> None:
    """Muestras repartidas en el video: cuadro real | gris de análisis | entrada de TransNet V2.
    Después, ``consecutive`` cuadros seguidos de la línea a 25 fps, marcando los repetidos."""
    d, disp = study.decoding, study.display
    info, a, n = d.info, study.cfg.analysis, d.n_frames
    w, h = info.display_size
    fps_txt = f"{info.fps:.3f} fps" if info.fps else "fps ?"
    dur_txt = f"{info.duration:.2f} s" if info.duration else "? s"

    idx = sorted({int(round(x)) for x in np.linspace(0, n - 1, max(1, samples))})
    real = frame_tiles(study, idx, [[f"#{i}  t={timecode(i, d.fps)}", "cuadro real"] for i in idx])
    rows = []
    for i, tile in zip(idx, real):
        g = analysis_gray_tile(study, i, [f"gris {a.gray_width}x{a.gray_height} (filtrado, pHash)",
                                          f"media {d.gray[i].mean():.1f}  desv {d.gray[i].std():.1f}"])
        t = transnet_tile(study, i, ["RGB 48x27 (entrada de TransNet V2)", " "])
        rows.append(hconcat([tile, g, t], pad=6))
    disp.image(with_title(vconcat(rows, pad=10),
                          f"Decodificacion: {study.path.name}",
                          f"original {w}x{h} (rot {info.rotation}) {fps_txt} {dur_txt}  ->  fps={d.fps}: "
                          f"{n} cuadros ({d.duration_s:.2f} s)",
                          f"cada cuadro se reduce a gris {a.gray_width}x{a.gray_height} ({a.gray_sws_flags}) "
                          f"y a RGB 48x27 ({a.transnet_sws_flags})"),
               "decodificacion_muestras")

    if consecutive > 1 and n > 1:
        start = max(0, min(n - consecutive, n // 2))
        seq = list(range(start, min(n, start + consecutive)))
        labels, borders = [], []
        for i in seq:
            same = i > 0 and np.array_equal(d.gray[i], d.gray[i - 1])
            labels.append([f"#{i}  t={timecode(i, d.fps)}",
                           ("igual al anterior (repetido)", ORANGE) if same else ("distinto del anterior", GREEN)])
            borders.append(ORANGE if same else GREEN)
        tiles = frame_tiles(study, seq, labels, borders, width=min(study.frames.width, 200))
        disp.image(with_title(grid(tiles, cols=min(len(tiles), 8), pad=6),
                              f"{len(seq)} cuadros consecutivos a {d.fps} fps ({1000 / d.fps:.0f} ms entre cuadros)"),
                   "decodificacion_consecutivos")


def show_frames(study: "VideoStudy", indices: Sequence[int], cols: int = 6) -> None:
    """Cuadros pedidos con el estado que tuvieron en cada procedimiento ya ejecutado."""
    idx = [int(i) for i in indices]
    labels, borders = [], []
    for i in idx:
        lines, color = frame_status(study, i)
        labels.append([f"#{i}  t={timecode(i, study.cfg.fps)}", *lines])
        borders.append(color)
    tiles = frame_tiles(study, idx, labels, borders, width=min(study.frames.width, 240))
    study.display.image(with_title(grid(tiles, cols=cols, pad=6), "Estado de cada cuadro"), "cuadros")


def frame_status(study: "VideoStudy", i: int) -> tuple[list, tuple[int, int, int] | None]:
    """Líneas de estado de un cuadro (eliminado, transición, toma, ventana, miniclip) y color del borde."""
    lines: list = []
    color = None
    ffr, sd, rr, mc = study.frame_filtering, study.shot_detection, study.redundancy_removal, study.miniclips
    if ffr is not None:
        if ffr.filt.blank[i]:
            return [("eliminado: negro/uniforme", RED)], RED
        if ffr.filt.static[i]:
            return [("eliminado: pantalla fija", RED)], RED
        lines.append(("conservado por el filtrado", GREEN))
    if sd is not None:
        p = sd.prob_line[i]
        shot = next((s for s in sd.shots if s.start <= i < s.end), None)
        if shot is None:
            return [(f"transicion  p={p:.2f}", ORANGE)], ORANGE
        lines = [f"toma {shot.index}  p={p:.2f}"]
        win = next((k for k, w in enumerate(sd.all_candidates) if w.start <= i < w.end and w.shot == shot.index), None)
        if win is None:
            lines.append(("fuera de toda ventana", GRAY))
            color = GRAY
        elif rr is not None:
            ok = win in rr.kept
            lines.append((f"ventana {win} {'conservada' if ok else 'descartada'}", GREEN if ok else RED))
            color = GREEN if ok else RED
        else:
            lines.append(f"ventana {win}")
    if mc is not None:
        used = [k for k, c in enumerate(mc.miniclips) if i in c.frame_indices]
        lines.append((f"en miniclip {used}" if used else "no entra en ningun miniclip", GREEN if used else GRAY))
        color = GREEN if used else GRAY
    return lines, color
