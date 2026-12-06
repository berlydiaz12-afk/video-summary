"""Variantes de control del resumen de video: mismos N_V miniclips por video, otras posiciones."""

from ._version import __version__
from .export import (
    VARIANTS,
    VariantJob,
    build_variant_meta,
    export_video,
    export_video_variants,
    plan_positions,
    variant_config_hash,
)
from .positions import ClipPlan, PositionPlan, random_positions, uniform_positions, video_seed
from .runner import generate_variant, generate_variants
from .summary_index import SummaryVideo, label_from_id, load_summary, summary_totals
from .verification import VerificationError, format_stats, verify_variant

__all__ = [
    "__version__",
    "VARIANTS",
    "ClipPlan",
    "PositionPlan",
    "SummaryVideo",
    "VariantJob",
    "VerificationError",
    "build_variant_meta",
    "export_video",
    "export_video_variants",
    "format_stats",
    "generate_variant",
    "generate_variants",
    "label_from_id",
    "load_summary",
    "plan_positions",
    "random_positions",
    "summary_totals",
    "uniform_positions",
    "variant_config_hash",
    "verify_variant",
    "video_seed",
]
