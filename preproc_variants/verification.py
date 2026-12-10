"""Verificación de una variante frente al resumen: N_V por video, índices, archivos, totales y determinismo."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

from preproc.storage import OutputLayout, write_json_atomic

from .export import (
    DEFAULT_SEED,
    ENVIRONMENT_KEYS,
    RANDOM,
    build_variant_meta,
    comparable_meta,
    comparison_csv,
    plan_positions,
    variant_config_hash,
    variant_layout,
)
from .positions import FRAMES_PER_CLIP, clip_geometry, fallback_indices
from .runner import load_variant_config
from .summary_index import LABELS, SummaryVideo, config_hash_groups, load_summary, summary_totals

CSV_COLUMNS = ("id", "conjunto", "clase", "T", "nv_resumen", "nv_variante", "coincide", "r",
               "solapamiento", "respaldo")
MAX_LISTED_PROBLEMS = 500


class VerificationError(RuntimeError):
    """La variante no cumple alguna de las condiciones de la comparación con el resumen."""


def verify_variant(
    dataset: str,
    variant: str,
    summary_dir: str | Path,
    output_root: str | Path,
    config_path: str | Path,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Comprueba la variante, escribe ``comparacion_nv_*.csv`` y ``estadisticas_*.json`` y las devuelve.

    Condiciones (lanza ``VerificationError`` si alguna falla):

    1. N_V de cada video = ``seleccion.miniclips`` del resumen.
    2. 32 índices por miniclip, en ``[0, T)``, con paso constante r (salvo respaldo).
    3. Los N_V mp4 de cada video existen en disco y no están vacíos.
    4. Total de miniclips del conjunto = total del resumen.
    5. Totales por clase = los del resumen.
    6. Recalcular las posiciones con la misma semilla reproduce el meta guardado
       (sin ``salida`` ni ``ffmpeg``), y dos cálculos seguidos dan lo mismo.
    """
    cfg = load_variant_config(config_path)
    videos = load_summary(summary_dir)
    layout = variant_layout(output_root, dataset, variant, create=False)
    if not layout.meta_dir.is_dir():
        raise FileNotFoundError(f"no existe la salida de la variante: {layout.meta_dir}")
    chash = variant_config_hash(cfg, variant, seed)

    rows: list[dict[str, Any]] = []
    problems: list[str] = []
    failed: list[str] = []
    totals = {"miniclips": 0, **{f"miniclips_{lab}": 0 for lab in LABELS}}
    flags = {"solapamiento": 0, "r1": 0, "respaldo": 0}
    total_bytes = 0

    for video in videos:
        row: dict[str, Any] = {"id": video.video_id, "conjunto": dataset, "clase": video.label,
                               "T": video.total_frames, "nv_resumen": video.n_clips, "nv_variante": None,
                               "coincide": False, "r": None, "solapamiento": None, "respaldo": None}
        rows.append(row)
        meta_path = layout.meta_path(video.video_id)
        if not meta_path.is_file():
            failed.append(video.video_id)
            problems.append(f"{video.video_id}: sin generar (no existe {meta_path.name})")
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            failed.append(video.video_id)
            problems.append(f"{video.video_id}: meta ilegible ({exc})")
            continue

        clips = meta.get("miniclips") or []
        strides = sorted({c.get("r") for c in clips}, key=lambda r: (r is None, r))
        row.update(
            nv_variante=len(clips),
            r=strides[0] if len(strides) == 1 else "|".join(str(r) for r in strides),
            solapamiento=bool(meta.get("solapamiento")),
            respaldo=any(bool(c.get("respaldo")) for c in clips),
        )
        issues, size = _check_video(meta, video, layout, variant, seed, cfg, chash)
        row["coincide"] = len(clips) == video.n_clips and not issues
        total_bytes += size
        totals["miniclips"] += len(clips)
        totals[f"miniclips_{video.label}"] += len(clips)
        flags["solapamiento"] += int(row["solapamiento"])
        flags["r1"] += int(any(c.get("r") == 1 for c in clips))
        flags["respaldo"] += int(row["respaldo"])
        if issues:
            failed.append(video.video_id)
            problems.extend(f"{video.video_id}: {msg}" for msg in issues)

    reference = summary_totals(videos)
    if totals["miniclips"] != reference["miniclips"]:
        problems.append(f"total de miniclips {totals['miniclips']} ≠ {reference['miniclips']} del resumen")
    by_label = {}
    for lab in LABELS:
        got, want = totals[f"miniclips_{lab}"], reference["miniclips_por_clase"][lab]
        by_label[lab] = {"variante": got, "resumen": want, "coincide": got == want}
        if got != want:
            problems.append(f"miniclips de la clase {lab}: {got} ≠ {want} del resumen")

    hashes, others = config_hash_groups(videos)
    stats: dict[str, Any] = {
        "conjunto": dataset,
        "variante": variant,
        "semilla_global": int(seed) if variant == RANDOM else None,
        "config_hash": chash,
        "verificacion": "ok" if not problems else "fallida",
        "videos_resumen": len(videos),
        "videos_procesados": len(videos) - len(failed),
        "videos_fallidos": len(failed),
        "ids_fallidos": failed,
        "miniclips": {"variante": totals["miniclips"], "resumen": reference["miniclips"],
                      "coincide": totals["miniclips"] == reference["miniclips"]},
        "miniclips_por_clase": by_label,
        "videos_por_clase": reference["videos_por_clase"],
        "videos_con_solapamiento": flags["solapamiento"],
        "videos_con_r1": flags["r1"],
        "videos_con_respaldo": flags["respaldo"],
        "bytes_totales": total_bytes,
        "config_hash_resumen": hashes,
        "ids_otro_config_hash_resumen": others,
        "n_problemas": len(problems),
        "problemas": problems[:MAX_LISTED_PROBLEMS],
    }
    _write_csv(comparison_csv(layout), rows)
    write_json_atomic(layout.stats_json, stats)
    if problems:
        raise VerificationError(
            f"{dataset}/{variant}: {len(problems)} problemas (ver {layout.stats_json.name}); "
            + "; ".join(problems[:10])
        )
    return stats


def format_stats(stats: dict[str, Any]) -> str:
    """Resumen legible de ``estadisticas_<conjunto>_<variante>.json``."""
    m = stats["miniclips"]
    lines = [
        f"{stats['conjunto']} / {stats['variante']}: verificación {stats['verificacion']}",
        f"  videos procesados {stats['videos_procesados']} de {stats['videos_resumen']}, "
        f"fallidos {stats['videos_fallidos']}",
        f"  miniclips {m['variante']} (resumen {m['resumen']})",
    ]
    for lab, c in stats["miniclips_por_clase"].items():
        lines.append(f"    {lab}: {c['variante']} (resumen {c['resumen']})")
    lines += [
        f"  videos con solapamiento {stats['videos_con_solapamiento']}, con r = 1 {stats['videos_con_r1']}, "
        f"con respaldo {stats['videos_con_respaldo']}",
        f"  bytes en disco {stats['bytes_totales']:,}",
    ]
    for h, ids in stats["ids_otro_config_hash_resumen"].items():
        lines.append(f"  {len(ids)} videos del resumen con config_hash {h}: {', '.join(ids)}")
    return "\n".join(lines)


def _check_video(
    meta: dict[str, Any],
    video: SummaryVideo,
    layout: OutputLayout,
    variant: str,
    seed: int,
    cfg: Any,
    chash: str,
) -> tuple[list[str], int]:
    issues: list[str] = []
    clips = meta.get("miniclips") or []
    n, T = video.n_clips, video.total_frames

    # 1. Cantidad de miniclips.
    declared = (meta.get("seleccion") or {}).get("miniclips")
    if not (len(clips) == n == declared == meta.get("nv_resumen")):
        issues.append(f"N_V: miniclips[] {len(clips)}, seleccion {declared}, nv_resumen "
                      f"{meta.get('nv_resumen')}, resumen {n}")
    if meta.get("config_hash") != chash:
        issues.append(f"config_hash {meta.get('config_hash')} ≠ {chash} (otra semilla, versión o formato)")
    if (meta.get("cuadros") or {}).get("paso1") != T:
        issues.append(f"cuadros.paso1 {(meta.get('cuadros') or {}).get('paso1')} ≠ T = {T}")

    # 2. Índices de cada miniclip.
    geometry = clip_geometry(T)
    previous = -1
    for k, clip in enumerate(clips):
        idx = clip.get("cuadros") or []
        if clip.get("orden") != k:
            issues.append(f"miniclip {k}: orden {clip.get('orden')}")
        if len(idx) != FRAMES_PER_CLIP:
            issues.append(f"miniclip {k}: {len(idx)} índices")
            continue
        if not all(isinstance(i, int) and 0 <= i < T for i in idx):
            issues.append(f"miniclip {k}: índices fuera de [0, {T})")
        if clip.get("respaldo"):
            if geometry is not None or tuple(idx) != fallback_indices(T):
                issues.append(f"miniclip {k}: respaldo inesperado")
        else:
            steps = {b - a for a, b in zip(idx, idx[1:])}
            expected_r = geometry[0] if geometry else None
            if steps != {clip.get("r")} or clip.get("r") != expected_r:
                issues.append(f"miniclip {k}: paso {sorted(steps)} y r = {clip.get('r')} (se esperaba {expected_r})")
        if idx[0] < previous:
            issues.append(f"miniclip {k}: no está ordenado por cuadro inicial")
        previous = idx[0]

    # 3. Archivos en disco.
    vid = video.video_id
    files = (meta.get("salida") or {}).get("archivos") or []
    names = [f"miniclips/{vid}/{vid}_{k:03d}.mp4" for k in range(n)]
    if files != names:
        issues.append(f"salida.archivos lista {len(files)} archivos, se esperaban {n} con nombres {vid}_000.mp4…")
    size = 0
    for name in names:
        path = layout.root / name
        try:
            st = path.stat().st_size
        except OSError:
            issues.append(f"falta {name}")
            continue
        if st == 0:
            issues.append(f"{name} está vacío")
        size += st
    clip_dir = layout.clip_dir(vid)
    if clip_dir.is_dir():
        extra = len([e for e in os.scandir(clip_dir) if e.name.endswith(".mp4")]) - n
        if extra > 0:
            issues.append(f"{extra} mp4 de más en {clip_dir.name}/")

    # 6. Determinismo: dos cálculos iguales entre sí e iguales al meta guardado.
    plan_a, seed_a = plan_positions(video, variant, seed)
    plan_b, seed_b = plan_positions(video, variant, seed)
    if plan_a != plan_b or seed_a != seed_b:
        issues.append("dos cálculos con la misma semilla dan posiciones distintas")
    expected_meta = build_variant_meta(video, plan_a, variant, seed_a, cfg, chash)
    if comparable_meta(meta) != comparable_meta(expected_meta):
        diff = sorted(k for k in set(meta) | set(expected_meta)
                      if k not in ENVIRONMENT_KEYS and meta.get(k) != expected_meta.get(k))
        issues.append(f"el meta no coincide con el recalculado (campos: {', '.join(diff)})")
    return issues, size


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)
