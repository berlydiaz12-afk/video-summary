from __future__ import annotations

import argparse
import sys

from preproc.config import ConfigError
from preproc.ffmpeg_io import FfmpegError

from .encoding import ENCODER_THREADS
from .export import DEFAULT_SEED, VARIANTS
from .summary_index import SummaryError

BOTH = "ambas"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="preproc-variants",
        description="Variantes de control del resumen (uniforme y aleatorio) con el mismo N_V por video.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="genera las variantes y luego las verifica")
    _common(gen)
    gen.add_argument("--videos", required=True,
                     help="carpeta de los videos originales (la misma --input del resumen; se une con 'ruta')")
    gen.add_argument("--workers", type=int, default=None,
                     help="procesos (por defecto: núcleos // 2, cada uno ocupa ~2 núcleos; 0 = sin paralelismo)")
    gen.add_argument("--encoder-threads", type=int, default=ENCODER_THREADS,
                     help=f"hilos de x264 por codificador (por defecto {ENCODER_THREADS})")
    gen.add_argument("--force", action="store_true", help="regenera aunque la salida exista")
    gen.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    ver = sub.add_parser("verify", help="solo verifica las variantes ya generadas")
    _common(ver)
    return parser


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--dataset", required=True, help="nombre del conjunto (p. ej. pornographic2k, ldsp)")
    p.add_argument("--variant", default=BOTH, choices=[*VARIANTS, BOTH])
    p.add_argument("--summary", required=True, help="carpeta del resumen del conjunto (contiene meta/)")
    p.add_argument("--output", default="variantes", help="raíz de salida (por defecto: variantes)")
    p.add_argument("--config", required=True, help="config.yaml usado por preproc (sección output)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"semilla global (por defecto {DEFAULT_SEED})")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from .verification import VerificationError, format_stats, verify_variant

    variants = list(VARIANTS) if args.variant == BOTH else [args.variant]
    failed = False
    try:
        if args.command == "generate":
            from .runner import generate_variants

            # Una sola decodificación por video para todas las variantes pedidas.
            results = generate_variants(
                args.dataset, variants, args.summary, args.videos, args.output, args.config,
                seed=args.seed, workers=args.workers, encoder_threads=args.encoder_threads,
                force=args.force, log_level=args.log_level,
            )
            for variant, result in results.items():
                print(f"{args.dataset}/{variant}: generados {result['generados']}  "
                      f"fallidos {result['fallidos']}  omitidos {result['omitidos']}")
        for variant in variants:
            try:
                stats = verify_variant(args.dataset, variant, args.summary, args.output, args.config,
                                       seed=args.seed)
                print(format_stats(stats))
            except VerificationError as exc:
                failed = True
                print(f"error de verificación: {exc}", file=sys.stderr)
    except (ConfigError, FfmpegError, SummaryError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrumpido", file=sys.stderr)
        return 130
    return 1 if failed else 0
