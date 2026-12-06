"""Decodificación: qué se leyó del archivo y cómo se ve cada cuadro en la pasada de análisis."""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import numpy as np

from .imaging import GREEN, GRAY, ORANGE, RED, grid, hconcat, vconcat, title
from .views_common import analysis_gray_tile, frame_tiles, timecode, transnet_tile

if TYPE_CHECKING:
    from .study import VideoStudy


def describe(study: "VideoStudy") -> str:
    d, cfg = study.decoding, study.cfg
    info = d.info
    a = cfg.analysis
    w, h = info.display_size
    lines = [
        "### Decodificación",
        f"- **Archivo:** `{study.path.name}` · códec `{info.codec}` · almacenado {info.width}×{info.height}"
        f" · rotación {info.rotation}° · SAR {info.sar:.3f} → en pantalla **{w}×{h}** (aspecto {info.display_aspect:.3f})",
        f"- **Original:** {_fmt(info.fps, '.3f')} fps · {_fmt(info.duration, '.2f')} s · "
        f"{info.nb_frames if info.nb_frames is not None else '—'} cuadros declarados",
        f"- **Línea de tiempo a {cfg.fps} fps** (filtro `fps={cfg.fps}`): **{d.n_frames} cuadros** "
        f"({d.duration_s:.2f} s). Todos los índices de los procedimientos siguientes se refieren a esta línea.",
    ]
    if info.fps and info.duration:
        original = info.nb_frames or round(info.fps * info.duration)
        delta = d.n_frames - original
        if abs(info.fps - cfg.fps) > 0.01:
            what = "se repitieron" if delta > 0 else "se descartaron"
            lines.append(f"- Para pasar de {info.fps:.3f} a {cfg.fps} fps {what} ≈ {abs(delta)} cuadros "
                         f"({original} → {d.n_frames}).")
        else:
            lines.append(f"- El video ya está a {cfg.fps} fps: la línea de tiempo conserva los cuadros originales.")
    lines += [
        f"- **Pasada de análisis** (una sola decodificación): cada cuadro se reduce a gris **{a.gray_width}×{a.gray_height}**"
        f" (escalado `{a.gray_sws_flags}`, luminancia BT.601 calculada desde RGB) para el filtrado, el pHash y el"
        f" movimiento, y a RGB **48×27** (escalado `{a.transnet_sws_flags}`) como entrada de TransNet V2.",
        f"- Memoria: gris {d.gray.nbytes / 2**20:.1f} MiB · 48×27 {d.rgb48.nbytes / 2**20:.1f} MiB · "
        f"tiempo {d.seconds:.2f} s",
    ]
    return "\n".join(lines)


def show(study: "VideoStudy", samples: int = 6, consecutive: int = 8) -> None:
    """Muestras repartidas en el video: cuadro real | gris de análisis | entrada de TransNet.

    Después, ``consecutive`` cuadros seguidos de la línea a 25 fps (40 ms entre cada uno),
    marcando los que quedaron iguales al anterior (duplicados al subir la tasa).
    """
    d, disp = study.decoding, study.display
    n = d.n_frames
    a = study.cfg.analysis
    idx = sorted({int(round(x)) for x in np.linspace(0, n - 1, max(1, samples))})
    real = frame_tiles(study, idx, [[f"#{i}  t={timecode(i, d.fps)}", "cuadro real"] for i in idx])
    rows = []
    for i, tile in zip(idx, real):
        g = analysis_gray_tile(study, i, [f"gris {a.gray_width}x{a.gray_height} (ampliado)",
                                          f"media {d.gray[i].mean():.1f}  desv {d.gray[i].std():.1f}"])
        t = transnet_tile(study, i, ["entrada TransNet 48x27 (ampliada)", ""])
        rows.append(hconcat([tile, g, t], pad=6))
    body = vconcat(rows, pad=10)
    disp.markdown("#### Lo que ve cada procedimiento\nIzquierda: cuadro real. Centro: lo que miden el filtrado, "
                  "el pHash y el movimiento. Derecha: lo que recibe TransNet V2.")
    disp.image(vconcat([title("Decodificacion: cuadro real / gris de analisis / entrada de TransNet", body.shape[1]),
                        body]), "decodificacion_muestras")

    if consecutive > 1 and n > 1:
        start = max(0, min(n - consecutive, n // 2))
        seq = list(range(start, min(n, start + consecutive)))
        labels, borders = [], []
        for i in seq:
            same = i > 0 and np.array_equal(d.gray[i], d.gray[i - 1])
            labels.append([f"#{i}  t={timecode(i, d.fps)}",
                           ("= anterior (duplicado)", ORANGE) if same else ("distinto del anterior", GREEN)])
            borders.append(ORANGE if same else None)
        tiles = frame_tiles(study, seq, labels, borders, width=min(study.frames.width, 200))
        disp.markdown(f"#### {len(seq)} cuadros consecutivos de la línea a {d.fps} fps "
                      f"({1000 / d.fps:.0f} ms entre cuadros)")
        disp.image(grid(tiles, cols=min(len(tiles), 8), pad=6), "decodificacion_consecutivos")


def show_frames(study: "VideoStudy", indices: Sequence[int], cols: int = 6) -> None:
    """Cuadros pedidos con el estado que tuvieron en cada procedimiento ya ejecutado."""
    idx = [int(i) for i in indices]
    labels, borders = [], []
    for i in idx:
        lines, color = frame_status(study, i)
        labels.append([f"#{i}  t={timecode(i, study.cfg.fps)}", *lines])
        borders.append(color)
    tiles = frame_tiles(study, idx, labels, borders, width=min(study.frames.width, 240))
    study.display.image(grid(tiles, cols=cols, pad=6), "cuadros")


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


def _fmt(v: float | None, spec: str) -> str:
    return "—" if v is None else format(v, spec)
