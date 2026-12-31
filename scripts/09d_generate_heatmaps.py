"""Mapas de calor de atención ABMIL (ECDF global) y Grad-CAM multiclase (Eqs. 8-9 de DTFD-MIL) a partir de embeddings solapados (09c).

FASE A: calibración global con los embeddings de referencia (solapamiento 0): K, Z, ECDF de los logits y beta. FASE B: proyección de los parches
solapados (``ov25_wsi`` y/o ``ov90_roi_<bbox>``) con esas constantes congeladas (sin recalcular el softmax ni K). Grad-CAM con escala adaptativa
simétrica ``1/C -+ delta_global`` (percentil 99 de la bolsa de referencia) y ``tau = 0.15 * delta_global``; ambos se guardan en ``.npz`` y ``summary.json``.
Representación de los mapas (``heatmap_render``; no altera los ``.npz``): superposición directa de todos los parches extraídos (``patch_count > 0``) sobre el H&E con opacidad uniforme
``alpha = 0.50`` en ``--mode wsi`` y ``roi`` (rejilla nítida; recorte opcional al contorno HEST con ``--clip-geojson`` / ``--no-clip-geojson``, solo en ``wsi``), atención en
``viridis`` y Grad-CAM en ``cobalt_gold`` (cobalto/blanco/ámbar) centrada en ``1/C``. En los mapas WSI con ROI (``--roi-*`` o ``selected_rois.csv``, cuadrado de 672 um acotado al 10 % del tejido) se añaden variantes
``*_roi.png`` con doble borde (``#0F172A`` 3 px + ``#FFFFFF`` 1.5 px). Salidas en
``results/explainability/<slide_id>/``: ``.npz`` (mapas crudos), ``.png`` limpios y ``*_summary.json``.

Uso: ``PYTHONHASHSEED=42 python scripts/09d_generate_heatmaps.py --slide-id TCGA-02-0003 --mode both --roi-center 31000 6000 [--tau T] [--gradcam-vlim VMIN VMAX]``
"""

from glioma.utils.reproducibility import set_global_seed  # noqa: I001  (primer import científico)

import argparse
import copy
import logging
import sys
from pathlib import Path
from typing import Any, Optional

from glioma.explainability.context import (ExplainContext, add_common_args, add_roi_args, build_context, load_abmil, need_roi, resolve_device,
                                           resolve_roi)
from glioma.explainability.heatmap_pipeline import calibrate_slide, generate_heatmaps
from glioma.explainability.roi_registry import get_roi
from glioma.explainability.slide_io import Bbox, OpenSlideReader, validate_bbox
from glioma.explainability.slide_registry import ensure_slide, load_registry, resolve_slide
from glioma.utils.cli import run_guarded
from glioma.utils.efficiency_tracker import EfficiencyTracker
from glioma.utils.logging_utils import setup_logging

ROOT_DIR = Path(__file__).resolve().parents[1]
TASK_NAME = "09d_generate_heatmaps"
logger = logging.getLogger(TASK_NAME)


def build_arg_parser() -> argparse.ArgumentParser:
    """Argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--slide-id", nargs="+", required=True, help="slide_id completo, prefijo (…-DX1) o patient_id (una o varias láminas)")
    parser.add_argument("--mode", choices=("wsi", "roi", "both"), default="wsi")
    add_roi_args(parser)
    parser.add_argument("--tau", type=float, default=None, help="solo informativo (se guarda como tau_used): no altera el color: fija el umbral de la fracción de píxeles con señal |p - 1/C| >= tau")
    parser.add_argument("--clip-geojson", action=argparse.BooleanOptionalAction, default=None,
                        help="recorta el mapa al contorno HEST (.geojson) SOLO en --mode wsi (en roi se ignora siempre); por defecto heatmap.clip_to_geojson")
    parser.add_argument("--gradcam-vlim", type=float, nargs=2, metavar=("VMIN", "VMAX"), default=None,
                        help="límites manuales de TwoSlopeNorm (por defecto simétricos 1/C -+ delta_global; exige VMIN < 1/C < VMAX)")
    parser.add_argument("--no-download", action="store_true", help="falla si la lámina no está en la caché en lugar de descargarla")
    add_common_args(parser, ROOT_DIR)
    return parser


def registered_roi(ctx: ExplainContext, record: Any, dimensions: tuple[int, int]) -> Optional[Bbox]:
    """ROI de ``selected_rois.csv`` (09a) de la lámina, si existe; ``None`` si no se registró ninguna."""
    selection = get_roi(ctx.paths["explainability_rois_csv"], record.slide_id)
    return validate_bbox(selection.bbox, dimensions) if selection is not None else None


def execute(opts: argparse.Namespace, ctx: ExplainContext) -> int:
    """Calibra una vez por lámina y genera los mapas WSI y/o ROI pedidos."""
    cfg = copy.deepcopy(ctx.cfg)
    if opts.tau is not None:
        cfg["heatmap"]["gradcam"]["tau"] = opts.tau
    if opts.clip_geojson is not None:
        cfg["heatmap"]["clip_to_geojson"] = opts.clip_geojson
    if opts.gradcam_vlim is not None:
        cfg["heatmap"]["gradcam"]["vmin"], cfg["heatmap"]["gradcam"]["vmax"] = opts.gradcam_vlim
    modes = ["wsi", "roi"] if opts.mode == "both" else [opts.mode]
    records = load_registry(ctx.paths)
    chosen = [resolve_slide(records, query) for query in opts.slide_id]
    device = resolve_device(opts.device)
    model, classes = load_abmil(ctx, device)
    with EfficiencyTracker(TASK_NAME, output_dir=ctx.paths["efficiency_dir"], track_gpu=device.type == "cuda"):
        for record in chosen:
            if opts.no_download and not record.svs_path.is_file():
                raise FileNotFoundError(f"{record.svs_path} no está en la caché (usa 09b o quita --no-download)")
            reader = OpenSlideReader(ensure_slide(record))
            try:
                roi = resolve_roi(opts, reader.dimensions, reader.mpp, cfg, record.slide_id, ctx.paths["explainability_rois_csv"], record.geojson_path)
                need_roi(modes, roi)
                marker = roi if roi is not None else registered_roi(ctx, record, reader.dimensions)     # recuadro en los mapas WSI si hay ROI marcada
                calibration = calibrate_slide(record, model, classes, cfg)
                for mode in modes:
                    generate_heatmaps(record, model, classes, reader, mode, roi if mode == "roi" else None, cfg,
                                      ctx.paths["explainability_features_dir"], ctx.paths["explainability_results_dir"], calibration,
                                      marker_roi=marker if mode == "wsi" else None)
            finally:
                reader.close()
    return 0


def main(argv: Any = None) -> int:
    """Punto de entrada."""
    set_global_seed()
    opts = build_arg_parser().parse_args(argv)
    ctx = build_context(opts.data_root, opts.output_root)
    setup_logging(ctx.paths["explainability_log"])
    return run_guarded(lambda: execute(opts, ctx), logger, "Entradas ausentes (embeddings solapados de 09c, referencia o checkpoint)", "Entradas inválidas")


if __name__ == "__main__":
    sys.exit(main())
