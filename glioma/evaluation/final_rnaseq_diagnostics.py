"""Orquestación de los artefactos diagnósticos de la firma definitiva (figuras, tablas técnico-biológicas y metadatos).

Un único punto de entrada, :func:`run_diagnostics`, que consume la matriz Z-score de la cohorte de desarrollo limpia (100 %), la firma (``signature_table``),
el ``Stabl`` ajustado o reconstruido de ``stabl_diagnostics.npz`` y la recurrencia del torneo; no entrena nada. Así lo usan igual
el entrenamiento (``06a --run``) y la regeneración posterior (``06a --diagnostics-only``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from stabl.stabl import Stabl

from glioma.evaluation.final_rnaseq_plots import coefficients_figure, diagnostic_panel, fdp_curve_figure
from glioma.evaluation.final_rnaseq_stats import (gene_group_tests, read_recurrence_table, recurrence_of, select_test_columns,
                                                   spearman_dissimilarity, umap_embedding, umap_table)
from glioma.evaluation.final_rnaseq_table import biological_table, render_tex
from glioma.evaluation.figure_io import save_figure
from glioma.utils.atomic_io import write_csv_atomic, write_json_atomic

logger = logging.getLogger(__name__)
TEST_LABELS = {"anova": "ANOVA de una vía", "kruskal_wallis": "Kruskal-Wallis"}


@dataclass
class DiagnosticsInputs:
    """Entradas de :func:`run_diagnostics` (todo ya calculado por el entrenamiento o recargado de disco)."""

    x: np.ndarray                  # matriz Z-score de la cohorte de desarrollo limpia (100 %) (muestras x genes retenidos)
    y: np.ndarray                  # etiquetas enteras
    gene_ids: np.ndarray
    symbols: np.ndarray
    classes: Sequence[str]
    signature: pd.DataFrame        # ``signature_table`` (firma con coeficientes del clasificador definitivo)
    stabl: Stabl                   # ajustado (o reconstruido de la instantánea)
    variant: str                   # variante de Stabl (clave de la tabla de recurrencia del torneo)
    seed: int
    cfg: dict[str, Any]            # ``final_models.diagnostics`` de config_rnaseq.yaml
    recurrence_csv: Path
    plots_dir: Path
    tables_dir: Path
    metrics_dir: Path


def run_diagnostics(inp: DiagnosticsInputs) -> dict[str, Any]:
    """Genera curva FDP+(t), panel compuesto 2x2, mapa de coeficientes y tabla técnico-biológica; devuelve el resumen de lo producido."""
    cfg, sig, n_sel = inp.cfg, inp.signature, len(inp.signature)
    test = cfg["hypothesis_test"]
    recurrence_all, n_part = read_recurrence_table(inp.recurrence_csv, inp.variant)
    recurrence = recurrence_of(recurrence_all, sig["gene_id"])
    logger.info("Diagnósticos | contrastes por gen (%s, BH) sobre %d genes", TEST_LABELS[test], inp.x.shape[1])
    tests = gene_group_tests(inp.x, inp.y, inp.gene_ids, inp.symbols, cfg["fdr_method"])
    neglog = select_test_columns(tests, test).to_numpy()
    logger.info("Diagnósticos | disimilitud de Spearman %dx%d y UMAP (n_neighbors=%d, min_dist=%.2f)", inp.x.shape[1], inp.x.shape[1],
                cfg["umap"]["n_neighbors"], cfg["umap"]["min_dist"])
    coords = umap_embedding(spearman_dissimilarity(inp.x), inp.seed, cfg["umap"]["n_neighbors"], cfg["umap"]["min_dist"])
    selected = pd.Series(np.arange(len(inp.gene_ids)), index=inp.gene_ids)[sig["gene_id"]].to_numpy()
    write_csv_atomic(umap_table(tests, coords, selected), inp.tables_dir / "final_rnaseq_gene_tests.csv")

    figures = {"fdp_curve": save_figure(fdp_curve_figure(inp.stabl, n_sel), inp.plots_dir / "final_rnaseq_fdp_curve"),
               "diagnostic_panel": save_figure(diagnostic_panel(inp.stabl, n_sel, coords, neglog, selected, list(inp.symbols), TEST_LABELS[test],
                                                                recurrence, n_part), inp.plots_dir / "final_rnaseq_diagnostic_panel"),
               "coefficients": save_figure(coefficients_figure(sig, inp.classes), inp.plots_dir / "final_rnaseq_coefficients")}

    table = biological_table(sig, inp.classes, dict(zip(inp.gene_ids, neglog)), recurrence, n_part)
    write_csv_atomic(table, inp.tables_dir / "final_rnaseq_biological_table.csv")
    tex = inp.tables_dir / "final_rnaseq_biological_table.tex"
    tex.write_text(render_tex(table, inp.classes, TEST_LABELS[test], n_part), encoding="utf-8")
    summary = {"hypothesis_test": test, "fdr_method": cfg["fdr_method"], "umap": cfg["umap"], "n_genes_tested": int(inp.x.shape[1]),
               "n_signature": n_sel, "n_tournament_partitions": n_part, "tournament_variant": inp.variant,
               "theta": float(inp.stabl.fdr_min_threshold_), "min_fdp_plus": float(inp.stabl.min_fdr_),
               "signature_neglog10_fdr": dict(zip(sig["gene_symbol"], neglog[selected].tolist())),
               "signature_not_in_tournament": sig.loc[recurrence["n_partitions"].to_numpy() == 0, "gene_symbol"].tolist(),
               "figures": {k: [p.name for p in v] for k, v in figures.items()},
               "tables": [t.name for t in (inp.tables_dir / "final_rnaseq_gene_tests.csv", inp.tables_dir / "final_rnaseq_biological_table.csv", tex)],
               "note": "p-valores descriptivos: la firma se seleccionó con los mismos pacientes de entrenamiento."}
    write_json_atomic(summary, inp.metrics_dir / "final_rnaseq_diagnostics.json")
    return summary
