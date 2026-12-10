"""Generación de las variantes para todos los videos de un conjunto (en paralelo y reanudable).

Cada video se decodifica **una sola vez** para todas las variantes que le falten:
``export_video_variants`` reparte los miniclips extraídos entre las carpetas de cada
variante, con un solo codificador ffmpeg por variante y video.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from tqdm import tqdm

from preproc.config import Config, ConfigError, load_config
from preproc.config import config_hash as preproc_config_hash
from preproc.ffmpeg_io import FfmpegError, FfmpegInfo, check_ffmpeg
from preproc.reporting import append_error, setup_logging
from preproc.storage import OutputLayout
from preproc.structs import VideoFailed

from .export import (
    DEFAULT_SEED,
    SUMMARY_FPS,
    VARIANTS,
    VariantJob,
    build_variant_meta,
    check_variant,
    export_video_variants,
    is_video_done,
    plan_positions,
    variant_config_hash,
    variant_layout,
)
from .encoding import ENCODER_THREADS
from .summary_index import SummaryVideo, config_hash_groups, load_summary


@dataclass(frozen=True)
class Task:
    video: SummaryVideo
    variants: tuple[str, ...]   # variantes que le faltan a este video


@dataclass
class WorkerState:
    cfg: Config
    ff: FfmpegInfo
    layouts: dict[str, OutputLayout]
    config_hashes: dict[str, str]
    videos_dir: str
    seed: int
    threads: int           # hilos del decodificador
    encoder_threads: int   # hilos de x264 por codificador


_STATE: dict[str, WorkerState] = {}


def load_variant_config(config_path: str | Path) -> Config:
    """Configuración de ``preproc`` (sección ``output`` y ``ffmpeg``); exige fps = 25 como el resumen."""
    cfg = load_config(config_path, require_thresholds=False)
    if cfg.fps != SUMMARY_FPS:
        raise ConfigError(f"fps = {cfg.fps}, pero los índices del resumen están a {SUMMARY_FPS} fps")
    return cfg


def check_output_format(videos: list[SummaryVideo], cfg: Config) -> None:
    """La salida de la variante debe tener el mismo códec, crf, preset y tamaño que el resumen."""
    o = cfg.output
    expected = f"libx264, crf {o.crf}, preset {o.preset}"
    bad = [
        v.video_id for v in videos
        if v.output_format is None or expected not in v.output_format or v.output_size != (o.size, o.size)
    ]
    if bad:
        sample = next(v for v in videos if v.video_id == bad[0])
        raise ConfigError(
            f"{len(bad)} videos del resumen tienen otro formato de salida que config.yaml "
            f"({expected}, {o.size}×{o.size}); p. ej. {bad[0]}: {sample.output_format!r}, {sample.output_size}"
        )


def generate_variant(
    dataset: str,
    variant: str,
    summary_dir: str | Path,
    videos_dir: str | Path,
    output_root: str | Path,
    config_path: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    """Una sola variante (ver ``generate_variants``). Devuelve sus contadores."""
    result = generate_variants(dataset, [variant], summary_dir, videos_dir, output_root, config_path, **kwargs)
    return result[variant]


def generate_variants(
    dataset: str,
    variants: Sequence[str],
    summary_dir: str | Path,
    videos_dir: str | Path,
    output_root: str | Path,
    config_path: str | Path,
    *,
    seed: int = DEFAULT_SEED,
    workers: int | None = None,
    encoder_threads: int = ENCODER_THREADS,
    force: bool = False,
    log_level: str = "INFO",
) -> dict[str, dict[str, Any]]:
    """Genera ``<output_root>/<conjunto>/<variante>/`` para cada variante, con el N_V del resumen en cada video.

    Cada video se decodifica una vez para todas las variantes que le falten, y cada
    variante se codifica con un solo ffmpeg por video (ver ``encoding``). Por defecto hay
    un trabajador por núcleo, cada uno con el decodificador en ``núcleos // workers`` hilos
    y un codificador x264 por variante. Un video
    fallido se registra en ``errores_<conjunto>_<variante>.log`` de cada variante afectada
    y no detiene el lote; la verificación posterior falla si queda alguno sin generar.
    Devuelve ``{variante: {generados, fallidos, omitidos, config_hash}}``.
    """
    variants = tuple(dict.fromkeys(check_variant(v) for v in variants))
    if not variants:
        raise ValueError(f"no se indicó ninguna variante ({', '.join(VARIANTS)})")
    videos_dir = Path(videos_dir)
    if not videos_dir.is_dir():
        raise FileNotFoundError(f"no existe la carpeta de videos originales: {videos_dir}")
    cfg = load_variant_config(config_path)
    ff = check_ffmpeg(cfg.ffmpeg.ffmpeg, cfg.ffmpeg.ffprobe)
    if not ff.has_libx264:
        raise FfmpegError(f"el ffmpeg {ff.version} ({ff.ffmpeg}) no tiene libx264")
    videos = load_summary(summary_dir)
    check_output_format(videos, cfg)

    layouts = {v: variant_layout(output_root, dataset, v) for v in variants}
    log = _setup_logging(list(layouts.values()), log_level)
    hashes = {v: variant_config_hash(cfg, v, seed) for v in variants}
    summary_hashes, others = config_hash_groups(videos)
    log.info("conjunto %s, variantes %s, config_hash %s, semilla %s", dataset, ", ".join(variants), hashes, seed)
    log.info("resumen %s: %d videos, config_hash %s", Path(summary_dir).resolve(), len(videos), summary_hashes)
    for h, ids in others.items():
        log.info("%d videos del resumen con config_hash %s (se usa su N_V tal cual)", len(ids), h)
    own = preproc_config_hash(cfg)
    if own not in summary_hashes:
        log.warning("config.yaml (hash %s) no coincide con el del resumen %s; el formato de salida sí coincide",
                    own, sorted(summary_hashes))

    tasks: list[Task] = []
    counts = {v: {"generados": 0, "fallidos": 0, "omitidos": 0, "config_hash": hashes[v]} for v in variants}
    for video in videos:
        missing = tuple(v for v in variants if force or not is_video_done(layouts[v], video, hashes[v]))
        for v in variants:
            if v not in missing:
                counts[v]["omitidos"] += 1
        if missing:
            tasks.append(Task(video, missing))
    decodes_saved = sum(len(t.variants) - 1 for t in tasks)
    log.info("%d videos, %d por procesar (%d decodificaciones ahorradas al compartir la pasada); omitidos %s",
             len(videos), len(tasks), decodes_saved, {v: c["omitidos"] for v, c in counts.items()})

    # Un trabajador ocupa ~1,3 núcleos: el decodificador (1 hilo, la parte cara) y los
    # codificadores de 224 × 224, más livianos. Un trabajador por núcleo deja la CPU llena;
    # con menos, el decodificador queda como único cuello de botella y sobran núcleos.
    cpus = os.cpu_count() or 2
    if workers is None:
        workers = cpus
    if os.name == "nt":
        workers = min(workers, 61)
    threads = cfg.ffmpeg.threads or max(1, cpus // max(1, workers))
    encoder_threads = max(1, int(encoder_threads))
    state = WorkerState(cfg, ff, layouts, hashes, str(videos_dir), int(seed), threads, encoder_threads)
    log.info("%d trabajadores; por trabajador: decodificador con %d hilos y %d codificador(es) x264 con %d hilo(s)",
             max(1, workers), threads, len(variants), encoder_threads)
    if tasks:
        if workers == 0:
            _init_worker(state)
            with tqdm(total=len(tasks), unit="video", dynamic_ncols=True) as bar:
                for task in tasks:
                    _record(_process_one(task), layouts, log, counts, bar)
        else:
            _run_pool(tasks, state, workers, log, counts)

    for v, c in counts.items():
        log.info("terminado %s: %d generados, %d fallidos, %d omitidos", v, c["generados"], c["fallidos"], c["omitidos"])
    return counts


def _setup_logging(layouts: list[OutputLayout], level: str) -> logging.Logger:
    """El mismo registro de ``preproc``, escrito en ``logs/`` de cada variante."""
    log = setup_logging(layouts[0], level)
    main = next(h for h in log.handlers if isinstance(h, logging.FileHandler))
    name = Path(main.baseFilename).name
    for layout in layouts[1:]:
        handler = logging.FileHandler(layout.logs_dir / name, encoding="utf-8")
        handler.setFormatter(main.formatter)
        log.addHandler(handler)
    return log


def _run_pool(tasks: list[Task], state: WorkerState, workers: int,
              log: logging.Logger, counts: dict[str, dict[str, Any]]) -> None:
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                             initializer=_init_worker, initargs=(state,)) as executor:
        futures = {executor.submit(_process_one, task): task for task in tasks}
        try:
            with tqdm(total=len(futures), unit="video", dynamic_ncols=True) as bar:
                for future in as_completed(futures):
                    task = futures[future]
                    try:
                        result = future.result()
                    except BrokenProcessPool as exc:
                        raise RuntimeError("un proceso de trabajo terminó abruptamente (¿memoria insuficiente?)") from exc
                    except Exception as exc:  # noqa: BLE001
                        result = _failure(task, f"{type(exc).__name__}: {exc}", traceback.format_exc())
                    _record(result, state.layouts, log, counts, bar)
        except BaseException:
            executor.shutdown(wait=False, cancel_futures=True)
            raise


def _init_worker(state: WorkerState) -> None:
    _STATE.clear()
    _STATE["state"] = state


def _process_one(task: Task) -> dict[str, Any]:
    s = _STATE["state"]
    video = task.video
    start = time.perf_counter()
    try:
        jobs = []
        for variant in task.variants:
            plan, clip_seed = plan_positions(video, variant, s.seed)
            meta = build_variant_meta(video, plan, variant, clip_seed, s.cfg, s.config_hashes[variant], s.ff.version)
            jobs.append(VariantJob(meta, plan, s.layouts[variant]))
        export_video_variants(Path(s.videos_dir) / video.rel_path, jobs, s.cfg, s.ff, s.threads, s.encoder_threads)
        return {"estado": "ok", "id": video.video_id, "ruta": video.rel_path, "variantes": task.variants,
                "miniclips": video.n_clips, "segundos": time.perf_counter() - start}
    except VideoFailed as exc:
        return _failure(task, str(exc), "")
    except Exception as exc:  # noqa: BLE001 - un video fallido no detiene el resto
        return _failure(task, f"{type(exc).__name__}: {exc}", traceback.format_exc())


def _failure(task: Task, reason: str, detail: str) -> dict[str, Any]:
    return {"estado": "fallido", "id": task.video.video_id, "ruta": task.video.rel_path,
            "variantes": task.variants, "motivo": reason, "detalle": detail}


def _record(result: dict[str, Any], layouts: dict[str, OutputLayout], log: logging.Logger,
            counts: dict[str, dict[str, Any]], bar: tqdm) -> None:
    vid, variants = result["id"], result["variantes"]
    if result["estado"] == "ok":
        for v in variants:
            counts[v]["generados"] += 1
        log.info("ok %s [%s] (%d miniclips por variante, %.1f s)",
                 vid, ", ".join(variants), result["miniclips"], result["segundos"])
    else:
        for v in variants:
            counts[v]["fallidos"] += 1
            append_error(layouts[v], vid, result["ruta"], result["motivo"])
        log.error("fallido %s [%s]: %s", vid, ", ".join(variants), result["motivo"])
        if result.get("detalle"):
            log.debug("%s\n%s", vid, result["detalle"])
    bar.update(1)
    bar.set_postfix(ok=sum(c["generados"] for c in counts.values()),
                    fallidos=sum(c["fallidos"] for c in counts.values()))
