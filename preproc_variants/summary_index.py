"""Lectura de los metas del resumen: T, N_V, clase y formato de salida de cada video."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

EXPLICIT = "explicita"
NON_EXPLICIT = "no_explicita"
LABELS = (EXPLICIT, NON_EXPLICIT)


class SummaryError(ValueError):
    """Los metas del resumen están incompletos o son inconsistentes."""


@dataclass(frozen=True)
class SummaryVideo:
    video_id: str
    rel_path: str                       # ruta relativa del video original (campo ``ruta``)
    meta_file: str                      # ``<conjunto>/meta/<id>.json``, relativo a la raíz del resumen
    total_frames: int                   # T = cuadros.paso1
    n_clips: int                        # N_V = seleccion.miniclips
    label: str                          # "explicita" | "no_explicita" (solo para conteos)
    config_hash: str | None
    original: dict[str, Any]
    output_format: str | None           # salida.formato
    output_size: tuple[int, int] | None  # (ancho, alto) de salida


def label_from_id(video_id: str) -> str:
    """Pornography-2k: ``vNonPorn`` / ``vPorn``; LSPD: ``nonporn_`` / ``porn_`` (se prueba primero la no explícita)."""
    if "vNonPorn" in video_id or video_id.startswith("nonporn_"):
        return NON_EXPLICIT
    if "vPorn" in video_id or video_id.startswith("porn_"):
        return EXPLICIT
    raise SummaryError(f"no se puede deducir la clase del id {video_id!r}")


def load_summary(summary_dir: str | Path) -> list[SummaryVideo]:
    """Lee ``<summary_dir>/meta/*.json`` (ordenados por id). Falla si algún meta es inconsistente."""
    summary_dir = Path(summary_dir)
    meta_dir = summary_dir / "meta"
    if not meta_dir.is_dir():
        raise FileNotFoundError(f"no existe la carpeta de metas del resumen: {meta_dir}")
    paths = sorted(meta_dir.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"no hay metas .json en {meta_dir}")
    videos: list[SummaryVideo] = []
    problems: list[str] = []
    for path in paths:
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
            videos.append(_summary_video(meta, path, summary_dir.name))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            problems.append(f"{path.name}: {type(exc).__name__}: {exc}")
    if problems:
        raise SummaryError(f"{len(problems)} metas del resumen inválidos: " + "; ".join(problems[:20]))
    duplicated = [vid for vid, c in Counter(v.video_id for v in videos).items() if c > 1]
    if duplicated:
        raise SummaryError(f"ids repetidos en el resumen: {', '.join(sorted(duplicated)[:20])}")
    videos.sort(key=lambda v: v.video_id)
    return videos


def summary_totals(videos: Iterable[SummaryVideo]) -> dict[str, Any]:
    """Videos y miniclips del resumen, en total y por clase."""
    videos = list(videos)
    return {
        "videos": len(videos),
        "miniclips": sum(v.n_clips for v in videos),
        "videos_por_clase": {lab: sum(1 for v in videos if v.label == lab) for lab in LABELS},
        "miniclips_por_clase": {lab: sum(v.n_clips for v in videos if v.label == lab) for lab in LABELS},
    }


def config_hash_groups(videos: Iterable[SummaryVideo]) -> tuple[dict[str, int], dict[str, list[str]]]:
    """Conteo de ``config_hash`` del resumen y los ids de cada hash distinto del mayoritario."""
    videos = list(videos)
    counts = Counter(v.config_hash or "desconocido" for v in videos)
    main = counts.most_common(1)[0][0] if counts else None
    others: dict[str, list[str]] = {}
    for v in videos:
        h = v.config_hash or "desconocido"
        if h != main:
            others.setdefault(h, []).append(v.video_id)
    return dict(counts), others


def _summary_video(meta: dict[str, Any], path: Path, dataset_dir: str) -> SummaryVideo:
    vid = meta["id"]
    if path.stem != vid:
        raise ValueError(f"el id {vid!r} no coincide con el nombre del archivo")
    n_clips = meta["seleccion"]["miniclips"]
    listed = len(meta["miniclips"])
    if not isinstance(n_clips, int) or isinstance(n_clips, bool) or n_clips < 1 or n_clips != listed:
        raise ValueError(f"seleccion.miniclips = {n_clips!r} pero miniclips[] tiene {listed}")
    total = meta["cuadros"]["paso1"]
    if not isinstance(total, int) or isinstance(total, bool) or total < 1:
        raise ValueError(f"cuadros.paso1 inválido: {total!r}")
    out = meta.get("salida") or {}
    size = (out["ancho"], out["alto"]) if "ancho" in out and "alto" in out else None
    return SummaryVideo(
        video_id=vid,
        rel_path=meta["ruta"],
        meta_file=f"{dataset_dir}/meta/{path.name}",
        total_frames=total,
        n_clips=n_clips,
        label=label_from_id(vid),
        config_hash=meta.get("config_hash"),
        original=dict(meta["original"]),
        output_format=out.get("formato"),
        output_size=size,
    )
