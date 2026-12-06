"""Entrada de Swin: cuadro original → size × size, alineación con el análisis y normalización."""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import numpy as np

from preproc.ffmpeg_io import luma

from .imaging import GREEN, RED, as_rgb, diff_map, grid, hconcat, heatmap, labeled, resize_to, title, vconcat
from .views_common import frame_tile, shown_note, timecode

if TYPE_CHECKING:
    from .study import VideoStudy


def describe(study: "VideoStudy") -> str:
    si, cfg = study.swin_input, study.cfg
    o = cfg.output
    T = cfg.summary.frames_per_clip
    y0, y1, x0, x1 = si.region
    mode = ("se estira a la forma cuadrada sin conservar la proporción" if o.resize_mode == "stretch" else
            f"lado corto a {o.size} según la proporción de pantalla y recorte central")
    saved = [c.path for c in si.clips if c.path is not None]
    lines = [
        "### Entrada de Swin",
        f"- Se vuelve a decodificar el video desde el inicio con el mismo `fps={cfg.fps}` y un filtro `select` que deja"
        f" pasar solo los {len({i for c in si.clips for i in c.clip.frame_indices})} cuadros de los miniclips.",
        f"- Redimensionamiento `{o.resize_mode}`: {mode} → **{o.size}×{o.size}** RGB uint8"
        f" (filtro `{si.scale_filter}`). Región del original que queda: filas {y0:.2f}–{y1:.2f}, columnas"
        f" {x0:.2f}–{x1:.2f}.",
        f"- **Alineación:** cada miniclip extraído se compara (rejilla 4×4 de luminancia) con el gris de análisis de"
        f" los mismos índices; error máx **{si.alignment_max:.2f}** (tolerancia {si.tolerance:g})"
        + (" ⚠️ " + "; ".join(si.warnings) if si.warnings else " ✓") + ".",
        f"- **Normalización:** `(x/255 − media)/desv` por canal con media {tuple(o.mean)} y desv {tuple(o.std)};"
        f" luego `to_cthw` → tensor **(3, {T}, {o.size}, {o.size})** float32 por miniclip"
        f" ({len(si.clips)} miniclips → ({len(si.clips)}, 3, {T}, {o.size}, {o.size})).",
    ]
    if saved:
        lines.append(f"- Guardados {len(saved)} .mp4 (H.264 yuv420p, crf {o.crf}, preset {o.preset}) en "
                     f"`{saved[0].parent}`.")
    lines.append(f"- Tiempo: {si.seconds:.2f} s")
    return "\n".join(lines)


def show(study: "VideoStudy", max_clips: int = 3, clips: Sequence[int] | None = None,
         per_row: int = 8, thumb: int = 112, videos: bool = False) -> None:
    """Para cada miniclip: original vs. salida y verificación de alineación del primer cuadro, los T cuadros
    tal como los recibe Swin y los tres canales normalizados."""
    si, disp = study.swin_input, study.display
    order = list(clips) if clips is not None else list(range(min(max_clips, len(si.clips))))
    disp.markdown("#### Cuadros que recibe Swin\n" + shown_note(len(order), len(si.clips), "miniclips"))
    for k in order:
        sc = si.clips[k]
        if sc.frames is None:
            disp.markdown(f"*Miniclip {k}: cuadros no conservados en memoria (aumente `keep_frames`).*")
            continue
        disp.image(_clip_image(study, k, per_row, thumb), f"swin_{k:03d}")
        if videos and sc.path is not None:
            disp.video(sc.path)


def _clip_image(study: "VideoStudy", k: int, per_row: int, thumb: int) -> np.ndarray:
    si, cfg = study.swin_input, study.cfg
    sc = si.clips[k]
    frames = sc.frames
    S = cfg.output.size
    first = sc.clip.frame_indices[0]
    ok = sc.alignment_error <= si.tolerance
    color = GREEN if ok else RED

    original = frame_tile(study, first, [f"original #{first}", f"t={timecode(first, cfg.fps)}"])
    out = labeled(frames[0], [f"salida {S}x{S}", cfg.output.resize_mode])
    ref = _analysis_region(study, first, S)
    ext = as_rgb(luma(frames[0]))
    align = hconcat([labeled(ref, ["gris de analisis", "(region visible)"]),
                     labeled(ext, ["luminancia de la salida", ""]),
                     labeled(diff_map(ref, ext, gain=4), ["|diferencia| x4", (f"error {sc.alignment_error:.2f}", color)])],
                    pad=4)
    top = hconcat([original, out, align], pad=10)

    T = len(frames)
    tiles = [labeled(resize_to(f, thumb, thumb), [f"{j}: #{i}"], border=color, thickness=2)
             for j, (f, i) in enumerate(zip(frames, sc.clip.frame_indices))]
    strip = grid(tiles, cols=per_row, pad=3)

    x = (frames[0].astype(np.float32) / 255.0 - np.asarray(cfg.output.mean, np.float32)) / np.asarray(cfg.output.std,
                                                                                                    np.float32)
    half = S // 2
    channels = [labeled(resize_to(heatmap(x[..., c]), half, half),
                        [f"canal {n} normalizado (cuadro 0)", f"min {x[..., c].min():.2f} max {x[..., c].max():.2f}"])
                for c, n in enumerate("RGB")]
    row = hconcat(channels, pad=6)
    stats = ", ".join(f"{n} media {m:.2f} desv {s:.2f}" for n, m, s in zip("RGB", sc.norm_mean, sc.norm_std))
    norm = vconcat([row, title(f"miniclip completo: {stats}", row.shape[1], font_scale=0.4)], pad=2)
    head = (f"miniclip {k}: {T} cuadros {S}x{S}, r={sc.stride if sc.stride is not None else 'variable'}"
            + (f", archivo {sc.path.name}" if sc.path is not None else ""))
    body = vconcat([top, strip, norm], pad=10)
    return vconcat([title(head, body.shape[1], font_scale=0.45, color=color), body], pad=2)


def _analysis_region(study: "VideoStudy", index: int, size: int) -> np.ndarray:
    """Parte del gris de análisis que corresponde a la región visible de la salida, a ``size × size``."""
    g = study.decoding.gray[index]
    h, w = g.shape
    y0, y1, x0, x1 = study.swin_input.region
    r0, c0 = int(round(y0 * h)), int(round(x0 * w))
    r1, c1 = max(int(round(y1 * h)), r0 + 1), max(int(round(x1 * w)), c0 + 1)
    return resize_to(as_rgb(g[r0:r1, c0:c1]), size, size, nearest=True)
