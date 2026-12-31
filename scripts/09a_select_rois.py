"""Registra UNA ROI por lámina en results/explainability/selected_rois.csv (servidor SSH sin X11).

Modo servidor web ligero (por defecto, solo biblioteca estándar): abre ``http://127.0.0.1:<puerto>`` (Cursor Remote-SSH reenvía el puerto), muestra
el mapa ov25 de la lámina (o su miniatura H&E si aún no existe), dibuja la ROI exacta al hacer clic (centro) y la guarda con "Guardar ROI".
Modo directo por CLI: ``--x-px X --y-px Y`` con los píxeles leídos en el visor sobre la imagen ov25 (``--space canvas``) o del nivel 0 (``--space level0``).
La ROI es un cuadrado físico de 672 um (6 x P0: 2688 px a 40x con MPP 0.25), acotado al 10 % del lado menor del tejido segmentado
(biopsias pequeñas; mínimo 3 x P0 = 1344 px a 40x) y sin salir de la lámina; solo láminas del conjunto de prueba independiente (explicación post-hoc).

Uso: ``PYTHONHASHSEED=42 python scripts/09a_select_rois.py --slide-id TCGA-02-0003 [--port 8765]`` o ``... --x-px 900 --y-px 640``.
"""

from glioma.utils.reproducibility import set_global_seed  # noqa: I001  (primer import científico)

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

from glioma.explainability.context import ExplainContext, add_common_args, build_context
from glioma.explainability.roi_registry import SPACES, to_level0, select_roi, upsert_roi
from glioma.explainability.roi_server import RoiApp, build_view, make_server
from glioma.explainability.slide_io import OpenSlideReader
from glioma.explainability.slide_registry import ensure_slide, load_registry, resolve_slide
from glioma.utils.cli import run_guarded
from glioma.utils.efficiency_tracker import EfficiencyTracker
from glioma.utils.logging_utils import setup_logging

ROOT_DIR = Path(__file__).resolve().parents[1]
TASK_NAME = "09a_select_rois"
logger = logging.getLogger(TASK_NAME)


def build_arg_parser() -> argparse.ArgumentParser:
    """Argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--slide-id", nargs="+", required=True, help="slide_id completo, prefijo (…-DX1) o patient_id (una o varias láminas)")
    parser.add_argument("--x-px", type=float, default=None, help="modo directo: coordenada X del centro de la ROI")
    parser.add_argument("--y-px", type=float, default=None, help="modo directo: coordenada Y del centro de la ROI")
    parser.add_argument("--space", choices=SPACES, default="canvas", help="espacio de --x-px/--y-px: píxeles del PNG ov25 (canvas) o del nivel 0")
    parser.add_argument("--port", type=int, default=8765, help="puerto del servidor web (modo por defecto)")
    parser.add_argument("--host", default="127.0.0.1", help="interfaz de escucha (127.0.0.1 es compatible con el port forwarding de Remote-SSH)")
    parser.add_argument("--no-download", action="store_true", help="falla si la lámina no está en la caché en lugar de descargarla")
    add_common_args(parser, ROOT_DIR)
    return parser


def execute(opts: argparse.Namespace, ctx: ExplainContext) -> int:
    """Modo directo (``--x-px/--y-px``, una lámina) o servidor web con las láminas pedidas."""
    direct = opts.x_px is not None or opts.y_px is not None
    if direct and (opts.x_px is None or opts.y_px is None or len(opts.slide_id) != 1):
        raise ValueError("El modo directo exige --x-px y --y-px y exactamente una lámina")
    records = load_registry(ctx.paths)
    chosen = [resolve_slide(records, query) for query in opts.slide_id]
    csv_path, results_dir = ctx.paths["explainability_rois_csv"], ctx.paths["explainability_results_dir"]
    views = {}
    with EfficiencyTracker(TASK_NAME, output_dir=ctx.paths["efficiency_dir"], track_gpu=False):
        for record in chosen:
            if opts.no_download and not record.svs_path.is_file():
                raise FileNotFoundError(f"{record.svs_path} no está en la caché (usa 09b o quita --no-download)")
            reader = OpenSlideReader(ensure_slide(record))
            try:
                if direct:
                    view = build_view(record.slide_id, reader, results_dir, ctx.cfg, record.geojson_path)
                    center = to_level0((opts.x_px, opts.y_px), view.scale, opts.space)
                    selection = select_roi(record.slide_id, view.mpp_nat, view.dimensions, center, ctx.cfg, view.tissue_min_side)
                    upsert_roi(csv_path, selection)
                    logger.info("ROI nivel 0 [x1, y1, x2, y2] = %s (centro pedido %s)", list(selection.bbox), [round(v) for v in center])
                else:
                    views[record.slide_id] = build_view(record.slide_id, reader, results_dir, ctx.cfg, record.geojson_path)
            finally:
                reader.close()
    if direct:
        return 0
    server = make_server(RoiApp(views, csv_path, ctx.cfg), opts.host, opts.port)
    logger.info("Selector de ROI en http://%s:%d (%d láminas). Ctrl+C para terminar; CSV: %s", opts.host, server.server_address[1], len(views), csv_path)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Servidor detenido")
    finally:
        server.server_close()
    return 0


def main(argv: Any = None) -> int:
    """Punto de entrada."""
    set_global_seed()
    opts = build_arg_parser().parse_args(argv)
    ctx = build_context(opts.data_root, opts.output_root)
    setup_logging(ctx.paths["explainability_log"])
    return run_guarded(lambda: execute(opts, ctx), logger, "Entradas ausentes (lámina o tablas del pipeline)", "Entradas inválidas")


if __name__ == "__main__":
    sys.exit(main())
