"""Proyección PCA y UMAP de los embeddings de lámina (512-D) del test independiente, coloreada por clase molecular y con marcador por TSS (post-hoc, descriptiva).

Selecciona SOLO las láminas de ``split == 'test'`` (verificado contra ``patient_splits.csv`` y su SHA-256), puntúa con el ABMIL congelado la bolsa de referencia
(``overlap = 0``; ``eval()`` + ``torch.no_grad()``) y toma el embedding agregado ``z = sum_k a_k h_k`` justo antes del clasificador final. PCA y UMAP (2 componentes,
``random_state = master_seed``, con z-score previo) no usan etiquetas ni se ajustan con datos de desarrollo. Salidas: ``results/plots/explainability_<name>.{png,pdf}``,
``results/tables/explainability_<name>.csv`` (coordenadas) y ``results/metrics/explainability_<name>.json``.

Uso: ``PYTHONHASHSEED=42 python scripts/09g_slide_embeddings_projection.py [--name slide_embeddings_projection]``
"""

from glioma.utils.reproducibility import set_global_seed  # noqa: I001  (primer import científico)

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from glioma.explainability.context import ExplainContext, add_common_args, build_context, load_abmil, resolve_device
from glioma.explainability.panel_figure import save_panel
from glioma.explainability.projection import run_pca, run_umap, standardize
from glioma.explainability.projection_figure import compose_projection_figure
from glioma.explainability.slide_embeddings import embed_slides, group_tss, select_test_slides, tss_code
from glioma.explainability.slide_registry import load_registry
from glioma.utils.atomic_io import write_csv_atomic, write_json_atomic
from glioma.utils.cli import run_guarded
from glioma.utils.config import load_config
from glioma.utils.efficiency_tracker import EfficiencyTracker
from glioma.utils.logging_utils import setup_logging

ROOT_DIR = Path(__file__).resolve().parents[1]
TASK_NAME = "09g_slide_embeddings_projection"
logger = logging.getLogger(TASK_NAME)


def build_arg_parser() -> argparse.ArgumentParser:
    """Argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="slide_embeddings_projection", help="nombre base de las salidas: explainability_<name>.{png,pdf,csv,json}")
    add_common_args(parser, ROOT_DIR)
    return parser


def execute(opts: argparse.Namespace, ctx: ExplainContext) -> int:
    """Embeddings de las láminas de test -> PCA y UMAP -> figura, tabla de coordenadas y métricas."""
    cfg_g, proj = load_config("global"), ctx.cfg["projection"]
    device = resolve_device(opts.device)
    model, classes = load_abmil(ctx, device)
    with EfficiencyTracker(TASK_NAME, output_dir=ctx.paths["efficiency_dir"], track_gpu=device.type == "cuda"):
        records = select_test_slides(load_registry(ctx.paths), ctx.paths, cfg_g)
        z, probs = embed_slides(records, model, int(ctx.cfg["encoder"]["embedding_dim"]))
        logger.info("Embeddings de lámina %s (%d puntos) antes del clasificador final; *accuracy* informativa de la cabeza sobre z: %.3f", z.shape, len(z),
                    float(np.mean([classes[i] == r.molecular_class for i, r in zip(probs.argmax(1), records)])))
        x = standardize(z) if proj["standardize"] else z
        pca_xy, explained = run_pca(x, ctx.seed)
        umap_xy, neighbors = run_umap(x, ctx.seed, proj["umap"])
        labels = np.array([r.molecular_class for r in records])
        groups, legend = group_tss([tss_code(r.patient_id) for r in records], int(proj["top_tss"]))
        if not len(pca_xy) == len(umap_xy) == len(records):
            raise ValueError("El nº de puntos proyectados no coincide con las láminas de test")
        logger.info("Puntos proyectados: PCA=%d, UMAP=%d, láminas de test=%d | k=%d (%s) | varianza PC1/PC2 = %.1f %% / %.1f %% | TSS %s", len(pca_xy), len(umap_xy),
                    len(records), neighbors, proj["umap"]["metric"], 100 * explained[0], 100 * explained[1], legend)
        fig = compose_projection_figure(pca_xy, explained, umap_xy, neighbors, proj["umap"]["metric"], labels, np.array(groups), legend, proj["markers"], proj["figure"])
        files = save_panel(fig, ctx.paths["plots_dir"] / f"explainability_{opts.name}")
    table = pd.DataFrame({"slide_id": [r.slide_id for r in records], "patient_id": [r.patient_id for r in records], "tss": [tss_code(r.patient_id) for r in records],
                          "tss_group": groups, "Clase_Molecular": labels, "pred_class": [classes[i] for i in probs.argmax(1)], "pc1": pca_xy[:, 0], "pc2": pca_xy[:, 1],
                          "umap1": umap_xy[:, 0], "umap2": umap_xy[:, 1]})
    metrics: dict[str, Any] = {"n_slides_test": len(records), "n_points_pca": len(pca_xy), "n_points_umap": len(umap_xy), "n_patients": int(table["patient_id"].nunique()),
                               "embedding_dim": int(z.shape[1]), "explained_variance_ratio": [float(v) for v in explained], "umap": {**proj["umap"], "n_neighbors": neighbors,
                               "random_state": ctx.seed}, "standardize": bool(proj["standardize"]), "tss_legend": [[g, n] for g, n in legend],
                               "class_counts": {c: int((labels == c).sum()) for c in classes}, "checkpoint": str(ctx.checkpoint), "device": device.type}
    files += [write_csv_atomic(table, ctx.paths["tables_dir"] / f"explainability_{opts.name}.csv"),
              write_json_atomic(metrics, ctx.paths["metrics_dir"] / f"explainability_{opts.name}.json")]
    logger.info("Escrito: %s", [str(f) for f in files])
    return 0


def main(argv: Any = None) -> int:
    """Punto de entrada."""
    set_global_seed()
    opts = build_arg_parser().parse_args(argv)
    ctx = build_context(opts.data_root, opts.output_root)
    setup_logging(ctx.paths["explainability_log"])
    return run_guarded(lambda: execute(opts, ctx), logger, "Entradas ausentes (embeddings de referencia, partición o checkpoint)", "Entradas inválidas")


if __name__ == "__main__":
    sys.exit(main())
