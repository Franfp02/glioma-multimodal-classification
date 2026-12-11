"""Tablas y contrastes de las dos fases del torneo transcriptómico.

La Fase 1 compara las variantes de Stabl en esparsidad ``|S|`` (menor es mejor), estabilidad de Jaccard (mayor es mejor)
y AUROC del clasificador de referencia (mayor es mejor), medidos en cada partición. La Fase 2 compara los clasificadores
dentro de cada grupo de variables (firma de cada variante de Stabl y sub-paneles de la literatura) en las ocho métricas.
Este módulo calcula estadísticos y valores p, y no aplica ningún criterio para designar un modelo ganador.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from glioma.evaluation.tournament_stats import compare_metrics, metric_tables, per_partition_stability


def phase1_tables(signatures: Mapping[str, Sequence[set]], auroc_baseline: Mapping[str, Sequence[float]]) -> dict[str, pd.DataFrame]:
    """Tablas de particiones por variantes con la esparsidez, la estabilidad de Jaccard y el AUROC de referencia.

    Args:
        signatures: Conjuntos de genes de cada partición por variante, ordenados por ``partition_id``.
        auroc_baseline: AUROC del clasificador de referencia en cada partición por variante.
    """
    variants = list(signatures)
    return {
        "sparsity": pd.DataFrame({v: [len(s) for s in signatures[v]] for v in variants}, dtype=float),
        "stability_jaccard": pd.DataFrame({v: per_partition_stability(signatures[v]) for v in variants}),
        "auroc_baseline": pd.DataFrame({v: np.asarray(auroc_baseline[v], dtype=float) for v in variants}),
    }


def phase1_comparison(tables: Mapping[str, pd.DataFrame], directions: Mapping[str, str], alpha: float = 0.05
                      ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Contrastes entre variantes de Stabl en cada métrica de la Fase 1 (Wilcoxon con dos variantes, Friedman con tres o más)."""
    return compare_metrics(tables, alpha, directions)


def phase2_comparison(metrics: pd.DataFrame, groups: Sequence[str], classifiers: Sequence[str], names: Sequence[str],
                      alpha: float = 0.05) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Friedman y Wilcoxon con Benjamini-Hochberg entre clasificadores dentro de cada grupo de variables.

    Args:
        metrics: Tabla larga con ``partition_id``, ``group``, ``classifier`` y las métricas.
        groups: Grupos de variables (por ejemplo ``stabl_lasso`` o ``panel_1_minimal``).
        classifiers: Clasificadores comparados.
        names: Métricas contrastadas.
        alpha: Nivel de significación tras la corrección.

    Returns:
        Resumen de Friedman y tabla post-hoc, ambas con la columna ``group`` en primer lugar.
    """
    summaries, posts = [], []
    for group in groups:
        tables = metric_tables(metrics[metrics["group"] == group], "classifier", classifiers, names)
        summary, post = compare_metrics(tables, alpha)
        summaries.append(summary.assign(group=group))
        posts.append(post.assign(group=group))
    return _group_first(pd.concat(summaries, ignore_index=True)), _group_first(pd.concat(posts, ignore_index=True))


def _group_first(frame: pd.DataFrame) -> pd.DataFrame:
    """Coloca la columna ``group`` en primer lugar."""
    return frame[["group", *[c for c in frame.columns if c != "group"]]]
