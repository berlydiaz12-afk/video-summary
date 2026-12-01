"""Generación de una variante para todos los videos de un conjunto (en paralelo y reanudable)."""

from __future__ import annotations

import multiprocessing as mp
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from logging import Logger
from pathlib import Path
from typing import Any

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
    build_variant_meta,
    check_variant,
    export_video,
    is_video_done,
    plan_positions,
    variant_config_hash,
    variant_layout,
)
from .summary_index import SummaryVideo, config_hash_groups, load_summary


@dataclass
class WorkerState:
    cfg: Config
    ff: FfmpegInfo
    layout: OutputLayout
    videos_dir: str
    variant: str
    seed: int
    config_hash: str
    threads: int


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
    *,
    seed: int = DEFAULT_SEED,
    workers: int | None = None,
    force: bool = False,
    log_level: str = "INFO",
) -> dict[str, Any]:
    """Genera ``<output_root>/<conjunto>/<variante>/`` con el N_V del resumen en cada video.

    Un video fallido se registra en ``errores_<conjunto>_<variante>.log`` y no detiene
    el lote; la verificación posterior falla si queda alguno sin generar.
    """
    check_variant(variant)
    videos_dir = Path(videos_dir)
    if not videos_dir.is_dir():
        raise FileNotFoundError(f"no existe la carpeta de videos originales: {videos_dir}")
    cfg = load_variant_config(config_path)
    ff = check_ffmpeg(cfg.ffmpeg.ffmpeg, cfg.ffmpeg.ffprobe)
    if not ff.has_libx264:
        raise FfmpegError(f"el ffmpeg {ff.version} ({ff.ffmpeg}) no tiene libx264")
    videos = load_summary(summary_dir)
    check_output_format(videos, cfg)

    layout = variant_layout(output_root, dataset, variant)
    log = setup_logging(layout, log_level)
    chash = variant_config_hash(cfg, variant, seed)
    hashes, others = config_hash_groups(videos)
    log.info("variante %s, conjunto %s, config_hash %s, semilla %s", variant, dataset, chash, seed)
    log.info("resumen %s: %d videos, config_hash %s", Path(summary_dir).resolve(), len(videos), hashes)
    for h, ids in others.items():
        log.info("%d videos del resumen con config_hash %s (se usa su N_V tal cual)", len(ids), h)
    own = preproc_config_hash(cfg)
    if own not in hashes:
        log.warning("config.yaml (hash %s) no coincide con el del resumen %s; el formato de salida sí coincide",
                    own, sorted(hashes))

    pending = [v for v in videos if force or not is_video_done(layout, v, chash)]
    skipped = len(videos) - len(pending)
    log.info("%d videos, %d ya generados, %d pendientes", len(videos), skipped, len(pending))

    if workers is None:
        workers = max(1, (os.cpu_count() or 2) - 1)
    if os.name == "nt":
        workers = min(workers, 61)
    threads = cfg.ffmpeg.threads or max(1, (os.cpu_count() or 1) // max(1, workers))
    state = WorkerState(cfg, ff, layout, str(videos_dir), variant, int(seed), chash, threads)
    counts = {"ok": 0, "fallido": 0}
    if pending:
        if workers == 0:
            _init_worker(state)
            with tqdm(total=len(pending), unit="video", dynamic_ncols=True) as bar:
                for video in pending:
                    _record(_process_one(video), layout, log, counts, bar)
        else:
            _run_pool(pending, state, workers, log, counts)

    log.info("terminado: %d generados, %d fallidos, %d omitidos", counts["ok"], counts["fallido"], skipped)
    return {"variante": variant, "generados": counts["ok"], "fallidos": counts["fallido"],
            "omitidos": skipped, "config_hash": chash}


def _run_pool(pending: list[SummaryVideo], state: WorkerState, workers: int,
              log: Logger, counts: dict[str, int]) -> None:
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                             initializer=_init_worker, initargs=(state,)) as executor:
        futures = {executor.submit(_process_one, video): video for video in pending}
        try:
            with tqdm(total=len(futures), unit="video", dynamic_ncols=True) as bar:
                for future in as_completed(futures):
                    video = futures[future]
                    try:
                        result = future.result()
                    except BrokenProcessPool as exc:
                        raise RuntimeError("un proceso de trabajo terminó abruptamente (¿memoria insuficiente?)") from exc
                    except Exception as exc:  # noqa: BLE001
                        result = _failure(video, f"{type(exc).__name__}: {exc}", traceback.format_exc())
                    _record(result, state.layout, log, counts, bar)
        except BaseException:
            executor.shutdown(wait=False, cancel_futures=True)
            raise


def _init_worker(state: WorkerState) -> None:
    _STATE.clear()
    _STATE["state"] = state


def _process_one(video: SummaryVideo) -> dict[str, Any]:
    s = _STATE["state"]
    start = time.perf_counter()
    try:
        plan, clip_seed = plan_positions(video, s.variant, s.seed)
        meta = build_variant_meta(video, plan, s.variant, clip_seed, s.cfg, s.config_hash, s.ff.version)
        export_video(Path(s.videos_dir) / video.rel_path, meta, plan, s.layout, s.cfg, s.ff, s.threads)
        return {"estado": "ok", "id": video.video_id, "ruta": video.rel_path,
                "miniclips": len(plan.clips), "segundos": time.perf_counter() - start}
    except VideoFailed as exc:
        return _failure(video, str(exc), "")
    except Exception as exc:  # noqa: BLE001 - un video fallido no detiene el resto
        return _failure(video, f"{type(exc).__name__}: {exc}", traceback.format_exc())


def _failure(video: SummaryVideo, reason: str, detail: str) -> dict[str, Any]:
    return {"estado": "fallido", "id": video.video_id, "ruta": video.rel_path, "motivo": reason, "detalle": detail}


def _record(result: dict[str, Any], layout: OutputLayout, log: Logger, counts: dict[str, int], bar: tqdm) -> None:
    vid = result["id"]
    if result["estado"] == "ok":
        counts["ok"] += 1
        log.info("ok %s (%d miniclips, %.1f s)", vid, result["miniclips"], result["segundos"])
    else:
        counts["fallido"] += 1
        append_error(layout, vid, result["ruta"], result["motivo"])
        log.error("fallido %s: %s", vid, result["motivo"])
        if result.get("detalle"):
            log.debug("%s\n%s", vid, result["detalle"])
    bar.update(1)
    bar.set_postfix(ok=counts["ok"], fallidos=counts["fallido"])
