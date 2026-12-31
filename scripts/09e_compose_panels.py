"""Compone paneles A4 de interpretabilidad (PDF vectorial + PNG a 300 dpi, 6.9 in de ancho para Overleaf) con los mapas de 09d y la ROI de 09a.

Cada fila ``<slide_id|patient_id>:<modo>`` (modo = attention | gradcam_c0 | gradcam_c1 | gradcam_c2 | gradcam_pred) muestra: H&E con barra en mm,
mapa de calor ov25 con el recuadro de la ROI, mapa de calor ov90 de la ROI con barra en um y la matriz 2 x 5 de parches Top/Bottom de la bolsa de referencia
(solapamiento 0 %) con barra de color calibrada (``viridis`` 0-1 en atención; ``cobalt_gold`` centrada en 1/3 en Grad-CAM, las mismas paletas que 09d).
El recuadro de la ROI es un doble borde (``#0F172A`` 0.6 pt + ``#FFFFFF`` 0.25 pt (trazo fino)). Requiere antes 09a (ROI), 09c y 09d (``--mode both --roi-selected``) de cada lámina.

Uso: ``PYTHONHASHSEED=42 python scripts/09e_compose_panels.py --rows TCGA-02-0003:attention TCGA-02-0003:gradcam_pred --name demo``
"""

from glioma.utils.reproducibility import set_global_seed  # noqa: I001  (primer import científico)

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

from glioma.explainability.context import ExplainContext, add_common_args, build_context, load_abmil, resolve_device
from glioma.explainability.panel_data import load_panel_row, load_reference_bag, parse_row_spec
from glioma.explainability.panel_figure import compose_panel, save_panel
from glioma.explainability.roi_registry import get_roi
from glioma.explainability.slide_io import OpenSlideReader, validate_bbox
from glioma.explainability.slide_registry import load_registry, resolve_slide
from glioma.utils.cli import run_guarded
from glioma.utils.efficiency_tracker import EfficiencyTracker
from glioma.utils.logging_utils import setup_logging

ROOT_DIR = Path(__file__).resolve().parents[1]
TASK_NAME = "09e_compose_panels"
logger = logging.getLogger(TASK_NAME)


def build_arg_parser() -> argparse.ArgumentParser:
    """Argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", nargs="+", required=True, metavar="SLIDE:MODO", help="filas del panel: <slide_id|patient_id>:<attention|gradcam_c0|c1|c2|pred>")
    parser.add_argument("--name", default="panel", help="nombre base: results/plots/explainability_<name>.{pdf,png}")
    add_common_args(parser, ROOT_DIR)
    return parser


def execute(opts: argparse.Namespace, ctx: ExplainContext) -> int:
    """Carga cada fila (lámina abierta con OpenSlide, ROI registrada, mapas de 09d) y exporta el panel."""
    specs = [parse_row_spec(text) for text in opts.rows]
    records = load_registry(ctx.paths)
    device = resolve_device(opts.device)
    model, classes = load_abmil(ctx, device)
    bags: dict[str, Any] = {}
    rows = []
    with EfficiencyTracker(TASK_NAME, output_dir=ctx.paths["efficiency_dir"], track_gpu=device.type == "cuda"):
        for query, mode in specs:
            record = resolve_slide(records, query)
            if not record.svs_path.is_file():
                raise FileNotFoundError(f"{record.svs_path} no está en la caché (usa 09b)")
            selection = get_roi(ctx.paths["explainability_rois_csv"], record.slide_id)
            if selection is None:
                raise ValueError(f"{record.slide_id} no tiene ROI en {ctx.paths['explainability_rois_csv']}: ejecuta antes 09a")
            if record.slide_id not in bags:
                bags[record.slide_id] = load_reference_bag(record, model, classes, ctx.cfg)
            reader = OpenSlideReader(record.svs_path)
            try:
                rows.append(load_panel_row(record, mode, reader, validate_bbox(selection.bbox, reader.dimensions), bags[record.slide_id], classes, ctx.cfg,
                                           ctx.paths["explainability_results_dir"]))
            finally:
                reader.close()
        files = save_panel(compose_panel(rows, ctx.cfg), ctx.paths["plots_dir"] / f"explainability_{opts.name}")
    logger.info("Panel de %d filas guardado: %s", len(rows), [str(f) for f in files])
    return 0


def main(argv: Any = None) -> int:
    """Punto de entrada."""
    set_global_seed()
    opts = build_arg_parser().parse_args(argv)
    ctx = build_context(opts.data_root, opts.output_root)
    setup_logging(ctx.paths["explainability_log"])
    return run_guarded(lambda: execute(opts, ctx), logger, "Entradas ausentes (mapas de 09d, ROI de 09a o lámina)", "Entradas inválidas")


if __name__ == "__main__":
    sys.exit(main())
