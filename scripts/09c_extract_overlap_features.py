"""Embeddings solapados de H-optimus-0 (PyTorch + OpenSlide, sin Trident): ``--mode wsi`` (solapamiento 0.25) o ``--mode roi`` (solapamiento 0.90).

* Si la lámina no está en la caché ``data/explainability/wsis/`` se descarga con ``GDCDownloader`` (``--no-download`` lo impide).
* Geometría por MPP nativo: < 0.3 um/px (40x) -> P0 = 448 px reducido a 224 px (bicúbica, antialias); [0.3, 0.6) (20x) -> P0 = 224 px.
* Filtro de tejido: HEST (``contours_geojson``) rasterizado + imagen integral, parches con >= 50 % de tejido.
* Salida (pesada) en ``data/explainability/fine_features/<slide_id>/ov25_wsi|ov90_roi_<bbox>/``. Requiere GPU para tiempos razonables.

Uso: ``PYTHONHASHSEED=42 python scripts/09c_extract_overlap_features.py --slide-id TCGA-02-0003 --mode roi --roi-center 31000 6000 [--dry-run]``
"""

from glioma.utils.reproducibility import set_global_seed  # noqa: I001  (primer import científico)

import argparse
import logging
import sys
from functools import partial
from pathlib import Path
from typing import Any

from glioma.explainability.context import ExplainContext, add_common_args, add_roi_args, build_context, need_roi, resolve_device, resolve_roi
from glioma.explainability.extraction import plan_extraction, run_extraction
from glioma.explainability.slide_io import OpenSlideReader
from glioma.explainability.slide_registry import ensure_slide, load_registry, resolve_slide
from glioma.utils.cli import run_guarded
from glioma.utils.efficiency_tracker import EfficiencyTracker
from glioma.utils.logging_utils import setup_logging

ROOT_DIR = Path(__file__).resolve().parents[1]
TASK_NAME = "09c_extract_overlap_features"
logger = logging.getLogger(TASK_NAME)


def build_arg_parser() -> argparse.ArgumentParser:
    """Argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--slide-id", required=True, help="slide_id completo, prefijo (…-DX1) o patient_id")
    parser.add_argument("--mode", choices=("wsi", "roi"), required=True)
    add_roi_args(parser)
    parser.add_argument("--overwrite", action="store_true", help="regenera una extracción existente con metadatos distintos")
    parser.add_argument("--dry-run", action="store_true", help="solo calcula el plan (nº de parches con tejido); sin descarga ni codificación")
    parser.add_argument("--no-download", action="store_true", help="falla si la lámina no está en la caché en lugar de descargarla")
    add_common_args(parser, ROOT_DIR)
    return parser


def execute(opts: argparse.Namespace, ctx: ExplainContext) -> int:
    """Resuelve la lámina (solo test), garantiza el ``.svs`` y planifica o ejecuta la extracción."""
    record = resolve_slide(load_registry(ctx.paths), opts.slide_id)
    if opts.dry_run or opts.no_download:
        if not record.svs_path.is_file():
            raise FileNotFoundError(f"{record.svs_path} no está en la caché (usa 09b o quita --no-download)")
        svs = record.svs_path
    else:
        svs = ensure_slide(record)
    factory = partial(OpenSlideReader, svs)
    reader = factory()
    try:
        roi = resolve_roi(opts, reader.dimensions, reader.mpp, ctx.cfg, record.slide_id, ctx.paths["explainability_rois_csv"], record.geojson_path)
        need_roi([opts.mode], roi)
        if opts.dry_run:
            plan = plan_extraction(reader, record.geojson_path, opts.mode, roi, ctx.cfg)
            logger.info("DRY-RUN | %s | %d parches (paso %d px, P0=%d px) en %s", record.short_id, len(plan.coords), plan.stride,
                        plan.geometry.patch_level0, list(plan.region))
            return 0
    finally:
        reader.close()
    device = resolve_device(opts.device)
    with EfficiencyTracker(TASK_NAME, output_dir=ctx.paths["efficiency_dir"], track_gpu=device.type == "cuda"):
        result = run_extraction(record.slide_id, factory, record.geojson_path, opts.mode, roi, ctx.cfg, ctx.paths["explainability_features_dir"],
                                device, ctx.seed, opts.overwrite)
    logger.info("Extracción %s: %d parches en %s", "reutilizada" if result.reused else "completada", result.n_patches, result.out_dir)
    return 0


def main(argv: Any = None) -> int:
    """Punto de entrada."""
    set_global_seed()
    opts = build_arg_parser().parse_args(argv)
    ctx = build_context(opts.data_root, opts.output_root)
    setup_logging(ctx.paths["explainability_log"])
    return run_guarded(lambda: execute(opts, ctx), logger, "Entradas ausentes (lámina, contorno HEST o pesos de H-optimus-0)", "Entradas inválidas")


if __name__ == "__main__":
    sys.exit(main())
