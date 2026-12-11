"""Estabilidad de Jaccard y contrastes pareados de los torneos (Friedman global y Wilcoxon bilateral con Benjamini-Hochberg).

Los bloques del contraste de Friedman son las particiones, que contienen las mismas muestras para todos los modelos. Las
particiones comparten pacientes (5 particiones y 4 semillas), de modo que no son independientes y los valores p son
orientativos, con tendencia al optimismo. Los rangos medios y la mediana de las diferencias acompañan siempre al valor p.
"""

from __future__ import annotations

import itertools
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


def jaccard(a: set, b: set) -> float:
    """Índice de Jaccard entre dos conjuntos, definido como 0 cuando ambos son vacíos (firmas sin información)."""
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def jaccard_matrix(signatures: Sequence[set]) -> np.ndarray:
    """Matriz simétrica de Jaccard entre las firmas de las particiones, con diagonal 1 salvo en las firmas vacías."""
    n = len(signatures)
    mat = np.eye(n)
    for i, j in itertools.combinations(range(n), 2):
        mat[i, j] = mat[j, i] = jaccard(signatures[i], signatures[j])
    for i in range(n):
        mat[i, i] = 1.0 if signatures[i] else 0.0
    return mat


def per_partition_stability(signatures: Sequence[set]) -> np.ndarray:
    """Jaccard medio de la firma de cada partición frente a las firmas de las demás."""
    mat = jaccard_matrix(signatures)
    n = len(signatures)
    return (mat.sum(axis=1) - np.diag(mat)) / max(n - 1, 1)


def mean_pairwise_jaccard(signatures: Sequence[set]) -> float:
    """Jaccard medio de los ``n (n - 1) / 2`` pares de particiones, como índice global de estabilidad."""
    n = len(signatures)
    if n < 2:
        return float("nan")
    return float(np.mean([jaccard(signatures[i], signatures[j]) for i, j in itertools.combinations(range(n), 2)]))


def friedman_wilcoxon_bh(table: pd.DataFrame, alpha: float = 0.05, higher_is_better: bool = True
                         ) -> tuple[dict[str, float], pd.DataFrame]:
    """Contraste global de Friedman y contrastes por pares de Wilcoxon bilateral con corrección de Benjamini-Hochberg.

    Con dos modelos solo se aplica Wilcoxon, ya que Friedman exige al menos tres grupos y su estadístico se devuelve como NaN.

    Args:
        table: Filas correspondientes a las particiones (bloques) y columnas a los modelos, sin valores ausentes.
        alpha: Nivel de significación tras la corrección.
        higher_is_better: Si es ``False`` (por ejemplo, la esparsidad), el rango 1 corresponde al menor valor.

    Returns:
        Resumen con el estadístico y el valor p de Friedman y los rangos medios (rango 1 para el mejor valor), y tabla
        post-hoc con una fila por par de modelos (mediana de las diferencias, estadístico y valor p de Wilcoxon, valor p
        ajustado ``p_bh`` e indicador ``significant``).
    """
    if table.isna().any().any():
        raise ValueError("La tabla de métricas contiene valores ausentes y no admite Friedman ni Wilcoxon")
    models = list(table.columns)
    if len(models) < 2:
        raise ValueError("Se necesitan al menos 2 modelos para compararlos")
    if len(models) == 2:
        stat, p_value = float("nan"), float("nan")
    else:
        with np.errstate(invalid="ignore", divide="ignore"):
            stat, p_value = stats.friedmanchisquare(*[table[m].to_numpy() for m in models])
        if not np.isfinite(p_value):
            stat, p_value = 0.0, 1.0
    mean_ranks = table.rank(axis=1, ascending=not higher_is_better).mean()
    rows = []
    for a, b in itertools.combinations(models, 2):
        diff = table[a].to_numpy() - table[b].to_numpy()
        if np.allclose(diff, 0.0):
            w_stat, w_p = 0.0, 1.0
        else:
            w_stat, w_p = stats.wilcoxon(table[a], table[b], alternative="two-sided", zero_method="wilcox")
        rows.append({"model_a": a, "model_b": b, "n_blocks": len(diff), "median_diff_a_minus_b": float(np.median(diff)),
                     "wilcoxon_stat": float(w_stat), "p_value": float(w_p)})
    post = pd.DataFrame(rows)
    reject, p_adj, _, _ = multipletests(post["p_value"], alpha=alpha, method="fdr_bh")
    post["p_bh"], post["significant"] = p_adj, reject
    summary = {"friedman_stat": float(stat), "friedman_p": float(p_value), "n_blocks": int(len(table)),
               **{f"mean_rank_{m}": float(mean_ranks[m]) for m in models}}
    return summary, post


def metric_tables(metrics: pd.DataFrame, column: str, models: Sequence[str], names: Sequence[str]) -> dict[str, pd.DataFrame]:
    """Tablas anchas (particiones por modelos) de cada métrica a partir de la tabla larga de resultados.

    Args:
        metrics: Tabla larga con ``partition_id``, la columna ``column`` y las métricas.
        column: Columna que identifica el modelo (``classifier`` o ``aggregator``).
        models: Modelos que se conservan y orden de las columnas.
        names: Métricas que se tabulan.
    """
    return {name: metrics.pivot(index="partition_id", columns=column, values=name)[list(models)].sort_index() for name in names}


def compare_metrics(tables: Mapping[str, pd.DataFrame], alpha: float = 0.05,
                    directions: Optional[Mapping[str, str]] = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aplica :func:`friedman_wilcoxon_bh` a cada tabla, con una familia de Benjamini-Hochberg por métrica.

    Args:
        tables: ``{métrica: tabla ancha}`` con las particiones como filas.
        alpha: Nivel de significación tras la corrección.
        directions: ``{métrica: 'min' | 'max'}``; las métricas ausentes se interpretan como ``'max'``.

    Returns:
        Resumen por métrica (medias, estadístico de Friedman y rangos medios) y tabla post-hoc con la columna ``metric``.
    """
    summaries, posts = [], []
    for metric, table in tables.items():
        higher = (directions or {}).get(metric, "max") == "max"
        summary, post = friedman_wilcoxon_bh(table, alpha, higher_is_better=higher)
        summaries.append({"metric": metric, **{f"mean_{c}": float(table[c].mean()) for c in table}, **summary})
        posts.append(post.assign(metric=metric))
    return pd.DataFrame(summaries), pd.concat(posts, ignore_index=True)


def summarize_metrics(metrics: pd.DataFrame, by: Sequence[str], names: Sequence[str]) -> pd.DataFrame:
    """Media y desviación típica de las métricas ``names`` agrupadas por las columnas ``by``."""
    agg = metrics.groupby(list(by))[list(names)].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    return agg.reset_index()
