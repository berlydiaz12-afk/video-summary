"""Meta y exportación de los miniclips de una variante: extracción del paso 6 del resumen y
codificación con un solo ffmpeg por video y variante (``encoding.StreamClipWriter``)."""

from __future__ import annotations

import hashlib
import json
import re
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from preproc.config import Config
from preproc.ffmpeg_io import FfmpegInfo, probe
from preproc.pipeline import iter_miniclip_frames
from preproc.storage import OutputLayout, is_done
from preproc.structs import Miniclip, VideoFailed

from ._version import __version__ as VARIANTS_VERSION
from .encoding import ENCODER_THREADS, StreamClipWriter
from .positions import (
    FRAMES_PER_CLIP,
    STRIDE,
    ClipPlan,
    PositionPlan,
    random_positions,
    uniform_positions,
    video_seed,
)
from .summary_index import SummaryVideo

UNIFORM = "uniforme"
RANDOM = "aleatorio"
VARIANTS = (UNIFORM, RANDOM)
DEFAULT_SEED = 2026
SUMMARY_FPS = 25
DURATION_TOLERANCE_S = 1.0   # diferencia máxima con ``original.duracion_s`` del resumen

# Contadores del meta del resumen que no aplican a las variantes (quedan en null).
FRAME_KEYS = (
    "paso1", "negros_uniformes", "pantalla_fija", "eliminados_paso2", "paso2", "transicion",
    "paso3", "en_ventanas", "en_ventanas_conservadas", "miniclips", "miniclips_unicos",
)
COUNT_KEYS = (
    "segmentos", "tomas", "tomas_con_ventana", "tomas_cortas_candidatas", "tomas_sin_candidata",
    "ventanas_candidatas", "ventanas_conservadas", "ventanas_descartadas",
)
# Campos que dependen del entorno de codificación y no de las posiciones.
ENVIRONMENT_KEYS = ("salida", "ffmpeg", "codificacion")

_NAME = re.compile(r"[A-Za-z0-9._-]+")


def check_variant(variant: str) -> str:
    if variant not in VARIANTS:
        raise ValueError(f"variante desconocida: {variant!r} (use {', '.join(VARIANTS)})")
    return variant


def variant_layout(output_root: str | Path, dataset: str, variant: str, *, create: bool = True) -> OutputLayout:
    """``<output_root>/<conjunto>/<variante>/`` con ``meta/``, ``miniclips/`` y ``logs/``.

    El nombre interno ``<conjunto>_<variante>`` hace que ``layout.stats_json`` y
    ``layout.errors_log`` sean ``estadisticas_<conjunto>_<variante>.json`` y
    ``errores_<conjunto>_<variante>.log``.
    """
    check_variant(variant)
    if not _NAME.fullmatch(dataset):
        raise ValueError(f"nombre de conjunto inválido: {dataset!r} (use letras, números, '.', '_' o '-')")
    layout = OutputLayout(Path(output_root).resolve() / dataset / variant, f"{dataset}_{variant}")
    if create:
        for d in (layout.miniclips_dir, layout.meta_dir, layout.logs_dir):
            d.mkdir(parents=True, exist_ok=True)
    return layout


def comparison_csv(layout: OutputLayout) -> Path:
    return layout.root / f"comparacion_nv_{layout.dataset}.csv"


def variant_config_hash(cfg: Config, variant: str, seed: int) -> str:
    """Hash de lo que define las salidas de la variante (posiciones y formato), con la versión del código."""
    o = cfg.output
    payload = {
        "version": VARIANTS_VERSION,
        "variante": check_variant(variant),
        "semilla": int(seed) if variant == RANDOM else None,
        "fps": cfg.fps,
        "cuadros_por_miniclip": FRAMES_PER_CLIP,
        "r": STRIDE,
        "salida": {"size": o.size, "resize_mode": o.resize_mode, "sws_flags": o.sws_flags,
                   "crf": o.crf, "preset": o.preset},
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def plan_positions(video: SummaryVideo, variant: str, seed: int) -> tuple[PositionPlan, int | None]:
    """Posiciones de la variante para un video y la semilla propia del video (None en ``uniforme``)."""
    if check_variant(variant) == UNIFORM:
        return uniform_positions(video.total_frames, video.n_clips), None
    clip_seed = video_seed(seed, video.video_id)
    return random_positions(video.total_frames, video.n_clips, clip_seed), clip_seed


def build_variant_meta(
    video: SummaryVideo,
    plan: PositionPlan,
    variant: str,
    clip_seed: int | None,
    cfg: Config,
    config_hash: str,
    ffmpeg_version: str | None = None,
) -> dict[str, Any]:
    """Meta con el esquema del resumen. ``ClipWriter.commit`` agrega después la sección ``salida``."""
    n = len(plan.clips)
    cuadros: dict[str, Any] = {k: None for k in FRAME_KEYS}
    cuadros["paso1"] = video.total_frames
    cuadros["miniclips"] = FRAMES_PER_CLIP * n
    meta: dict[str, Any] = {
        "id": video.video_id,
        "ruta": video.rel_path,
        "original": dict(video.original),
        "cuadros": cuadros,
        "conteos": {k: None for k in COUNT_KEYS},
        "respaldo": {"caso": None},
        "seleccion": {"modo": variant, "miniclips": n},
        "miniclips": [_clip_meta(k, clip, variant, cfg.fps) for k, clip in enumerate(plan.clips)],
        "ventanas_descartadas": [],
        "avisos": [],
        "forma": [n, FRAMES_PER_CLIP, cfg.output.size, cfg.output.size, 3],
        "variante": variant,
    }
    if variant == RANDOM:
        meta["semilla"] = clip_seed
    meta.update({
        "solapamiento": plan.overlap,
        "nv_resumen": video.n_clips,
        "meta_resumen": video.meta_file,
        "version": VARIANTS_VERSION,
        "config_hash": config_hash,
        "ffmpeg": ffmpeg_version,
    })
    return meta


def comparable_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """Meta sin los campos que dependen del entorno (``ENVIRONMENT_KEYS``): solo lo que fijan las posiciones."""
    return {k: v for k, v in meta.items() if k not in ENVIRONMENT_KEYS}


def playback_fps(cfg: Config, clip: ClipPlan) -> float:
    """Convención del resumen: 25 / r; el respaldo (paso no constante) usa r = 2."""
    return cfg.fps / (clip.stride or STRIDE)


@dataclass(frozen=True)
class VariantJob:
    """Lo que una variante escribe para un video: su meta (sin ``salida``), sus posiciones y su carpeta."""

    meta: dict[str, Any]
    plan: PositionPlan
    layout: OutputLayout


def export_video(
    video_path: str | Path,
    meta: dict[str, Any],
    plan: PositionPlan,
    layout: OutputLayout,
    cfg: Config,
    ff: FfmpegInfo,
    threads: int = 0,
    encoder_threads: int = ENCODER_THREADS,
) -> None:
    """Exporta una sola variante de un video (ver ``export_video_variants``)."""
    export_video_variants(video_path, [VariantJob(meta, plan, layout)], cfg, ff, threads, encoder_threads)


def export_video_variants(
    video_path: str | Path,
    jobs: Sequence[VariantJob],
    cfg: Config,
    ff: FfmpegInfo,
    threads: int = 0,
    encoder_threads: int = ENCODER_THREADS,
) -> None:
    """Exporta varias variantes de un video con **una sola** decodificación.

    Los miniclips de todas las variantes se piden juntos a ``iter_miniclip_frames`` (la
    misma extracción del resumen: ``fps=25,select=…``, escalado y RGB, con ``threads``
    hilos) y cada uno pasa al ``StreamClipWriter`` de su variante: un solo ffmpeg por
    variante (x264 con ``encoder_threads`` hilos) que codifica mientras se sigue
    decodificando. Se ordenan por su último cuadro, que es el orden en que la extracción
    los completa, para que ningún cuadro quede en memoria más de lo necesario. Dentro de
    cada variante el orden sigue siendo 0, 1, 2…

    Cada variante escribe ``miniclips/<id>/<id>_<orden>.mp4`` y ``meta/<id>.json`` en su
    carpeta; si algo falla, ninguna variante sin publicar queda a medias.
    """
    if not jobs:
        return
    ids = {job.meta["id"] for job in jobs}
    if len(ids) != 1:
        raise ValueError(f"las variantes deben ser del mismo video, se recibieron {sorted(ids)}")
    video_path = Path(video_path)
    if not video_path.is_file():
        raise VideoFailed(f"no existe el video original: {video_path}")
    info = probe(video_path, ff)
    expected = (jobs[0].meta.get("original") or {}).get("duracion_s")
    if expected and info.duration and abs(info.duration - expected) > DURATION_TOLERANCE_S:
        raise VideoFailed(
            f"la duración ({info.duration:.3f} s) no coincide con la del resumen ({expected:.3f} s): "
            "¿es el mismo archivo?"
        )

    # (variante, orden, miniclip). Dentro de una variante el último cuadro no decrece con el
    # orden (inicios ordenados y r común), así que este orden respeta 0, 1, 2… por variante.
    entries = [(j, k, clip) for j, job in enumerate(jobs) for k, clip in enumerate(job.plan.clips)]
    entries.sort(key=lambda e: (e[2].frames[-1], e[0], e[1]))
    clips = [
        Miniclip(clip.frames, -1, jobs[j].meta["variante"], k, 0.0, clip.fallback)  # toma y movimiento no aplican
        for j, k, clip in entries
    ]
    with ExitStack() as stack:
        writers = [
            stack.enter_context(
                StreamClipWriter(job.layout, job.meta["id"], ff,
                                 n_clips=len(job.plan.clips), frames_per_clip=FRAMES_PER_CLIP,
                                 fps=_common_fps(cfg, job.plan), crf=cfg.output.crf,
                                 preset=cfg.output.preset, threads=encoder_threads)
            )
            for job in jobs
        ]
        for pos, frames in iter_miniclip_frames(video_path, ff, cfg, info, clips, threads):
            j, k, clip = entries[pos]
            writers[j].write(k, frames, playback_fps(cfg, clip))
        for writer, job in zip(writers, jobs):
            writer.commit(job.meta)


def is_video_done(layout: OutputLayout, video: SummaryVideo, config_hash: str) -> bool:
    """Meta con el mismo ``config_hash``, N_V del resumen y todos sus mp4 no vacíos en disco."""
    if not is_done(layout, video.video_id, config_hash):
        return False
    try:
        meta = json.loads(layout.meta_path(video.video_id).read_text(encoding="utf-8"))
        files = meta["salida"]["archivos"]
        return (
            len(files) == len(meta["miniclips"]) == video.n_clips == meta.get("nv_resumen")
            and all((layout.root / f).stat().st_size > 0 for f in files)
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _common_fps(cfg: Config, plan: PositionPlan) -> float:
    """fps de reproducción, común a todos los miniclips de la variante (un codificador por video)."""
    rates = {playback_fps(cfg, clip) for clip in plan.clips}
    if len(rates) != 1:
        raise ValueError(f"los miniclips de un video deben compartir el fps de reproducción, hay {sorted(rates)}")
    return rates.pop()


def _clip_meta(order: int, clip: ClipPlan, variant: str, fps: int) -> dict[str, Any]:
    return {
        "orden": order,
        "ventana": order,
        "tipo": variant,
        "cuadro_inicial": clip.start,
        "tiempo_inicial_s": round(clip.start / fps, 3),
        "r": clip.stride,
        "toma": None,
        "movimiento": None,
        "respaldo": clip.fallback,
        "cuadros": list(clip.frames),
    }
