"""Descarga bajo demanda de láminas ``.svs`` del conjunto de prueba independiente a la caché ``data/explainability/wsis/<slide_id>.svs`` (nunca se borran).

Reutiliza ``GDCDownloader`` (``glioma/data/gdc_download.py``): descarga reanudable con MD5 verificado. Una lámina ya presente en la caché
(tamaño igual al del manifiesto) no se vuelve a descargar. Solo se aceptan láminas de ``split == 'test'`` (explicación post-hoc).

Uso: ``PYTHONHASHSEED=42 python scripts/09b_download_slides.py --ids TCGA-02-0003 [TCGA-...-DX1 ...] [--ids-file ids.txt] [--dry-run]``
"""

from glioma.utils.reproducibility import set_global_seed  # noqa: I001  (primer import científico)

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

from glioma.explainability.context import ExplainContext, add_common_args, build_context
from glioma.explainability.slide_registry import clean_orphan_staging, ensure_slide, load_registry, resolve_slide
from glioma.utils.cli import run_guarded
from glioma.utils.efficiency_tracker import EfficiencyTracker
from glioma.utils.logging_utils import setup_logging

ROOT_DIR = Path(__file__).resolve().parents[1]
TASK_NAME = "09b_download_slides"
logger = logging.getLogger(TASK_NAME)


def build_arg_parser() -> argparse.ArgumentParser:
    """Argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ids", nargs="*", default=[], help="slide_id completo, prefijo (…-DX1) o patient_id (se resuelve a DX1 o a la de más parches)")
    parser.add_argument("--ids-file", type=Path, help="archivo de texto con un identificador por línea")
    parser.add_argument("--dry-run", action="store_true", help="solo muestra qué se descargaría (tamaño, estado de la caché)")
    parser.add_argument("--verify-md5", action="store_true", help="verifica también el MD5 de las láminas ya en caché")
    add_common_args(parser, ROOT_DIR)
    return parser


def requested_ids(opts: argparse.Namespace) -> list[str]:
    """Identificadores de ``--ids`` y ``--ids-file`` sin duplicados y en orden.

    Raises:
        ValueError: Si no se pidió ninguna lámina.
    """
    ids = list(opts.ids)
    if opts.ids_file:
        ids += [line.strip() for line in Path(opts.ids_file).read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]
    ids = list(dict.fromkeys(ids))
    if not ids:
        raise ValueError("Indica al menos una lámina con --ids o --ids-file")
    return ids


def execute(opts: argparse.Namespace, ctx: ExplainContext) -> int:
    """Resuelve cada identificador (solo test) y garantiza su ``.svs`` en la caché."""
    records = load_registry(ctx.paths)
    chosen = [resolve_slide(records, query) for query in requested_ids(opts)]
    total_gb = sum(r.size for r in chosen if not r.svs_path.is_file()) / 1e9
    logger.info("%d láminas pedidas | pendientes de descarga: %d (%.2f GB)", len(chosen), sum(not r.svs_path.is_file() for r in chosen), total_gb)
    for record in chosen:
        logger.info("  %s | %s | %s | %.1f MB | %s", record.short_id, record.molecular_class, record.batch, record.size / 1e6,
                    "EN CACHÉ" if record.svs_path.is_file() else "pendiente")
    if opts.dry_run:
        return 0
    clean_orphan_staging(ctx.paths["explainability_wsis_dir"])
    with EfficiencyTracker(TASK_NAME, output_dir=ctx.paths["efficiency_dir"], track_gpu=False):
        for record in chosen:
            ensure_slide(record, verify_cached_md5=opts.verify_md5)
    return 0


def main(argv: Any = None) -> int:
    """Punto de entrada."""
    set_global_seed()
    opts = build_arg_parser().parse_args(argv)
    ctx = build_context(opts.data_root, opts.output_root)
    setup_logging(ctx.paths["explainability_log"])
    return run_guarded(lambda: execute(opts, ctx), logger, "Entradas ausentes (¿pipeline WSI y partición generados?)", "Entradas inválidas")


if __name__ == "__main__":
    sys.exit(main())
