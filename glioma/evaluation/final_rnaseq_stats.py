"""Cálculos de los diagnósticos de la firma transcriptómica definitiva (sin dibujar nada).

* Contrastes univariantes por gen entre las clases moleculares (ANOVA de una vía y Kruskal-Wallis) con corrección BH.
* Disimilitud de Spearman entre genes (``1 - r_s``) y proyección UMAP con ``metric="precomputed"``.
* Recurrencia de cada gen en las particiones del torneo (tabla ``..._signature_frequency.csv``).

Todo se calcula sobre la matriz Z-score del 100 % de la cohorte de desarrollo limpia (532 pacientes) (la misma de Stabl). Los p-valores son DESCRIPTIVOS: los
genes de la firma se eligieron con estos mismos datos, de modo que no sirven como evidencia confirmatoria.
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

# ``umap``/``numba`` necesitan un directorio de caché escribible (falla en entornos con site-packages de solo lectura).
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "numba_cache_glioma"))

logger = logging.getLogger(__name__)

TESTS: tuple[str, ...] = ("anova", "kruskal_wallis")
MIN_P: float = 1e-300  # evita -log10(0) = inf cuando el p-valor ajustado desborda a 0


def neg_log10(p_adj: np.ndarray) -> np.ndarray:
    """``-log10(p_adj)`` con ``p_adj`` acotado a un mínimo de ``MIN_P``."""
    return -np.log10(np.clip(np.asarray(p_adj, dtype=float), MIN_P, 1.0))


def _kruskal(column_groups: Sequence[np.ndarray]) -> float:
    """p-valor de Kruskal-Wallis; 1.0 si todos los valores son idénticos (``kruskal`` lanza ``ValueError``)."""
    try:
        return float(stats.kruskal(*column_groups).pvalue)
    except ValueError:
        return 1.0


def gene_group_tests(x: np.ndarray, y: np.ndarray, gene_ids: np.ndarray, symbols: np.ndarray, fdr_method: str = "fdr_bh") -> pd.DataFrame:
    """ANOVA de una vía y Kruskal-Wallis por gen entre las clases de ``y``, con corrección de FDR sobre todos los genes.

    Args:
        x: Matriz Z-score (muestras x genes).
        y: Etiquetas enteras de clase.
        gene_ids: Ensembl de cada columna.
        symbols: HGNC de cada columna.
        fdr_method: Método de ``statsmodels.multipletests`` (``fdr_bh`` = Benjamini-Hochberg).

    Returns:
        Tabla con ``p_anova``, ``fdr_anova``, ``neglog10_fdr_anova``, ``p_kruskal_wallis``, ``fdr_kruskal_wallis`` y
        ``neglog10_fdr_kruskal_wallis`` (un gen por fila, en el orden de las columnas de ``x``).
    """
    groups = [x[y == c] for c in np.unique(y)]
    with np.errstate(all="ignore"):
        p_anova = np.asarray(stats.f_oneway(*groups, axis=0).pvalue, dtype=float)
    p_anova = np.where(np.isfinite(p_anova), p_anova, 1.0)  # un gen constante no aporta evidencia
    p_kw = np.array([_kruskal([g[:, j] for g in groups]) for j in range(x.shape[1])])
    table = pd.DataFrame({"gene_id": gene_ids, "gene_symbol": symbols})
    for name, p in (("anova", p_anova), ("kruskal_wallis", p_kw)):
        fdr = multipletests(p, method=fdr_method)[1]
        table[f"p_{name}"], table[f"fdr_{name}"], table[f"neglog10_fdr_{name}"] = p, fdr, neg_log10(fdr)
    return table


def spearman_dissimilarity(x: np.ndarray) -> np.ndarray:
    """Matriz de disimilitud entre genes ``D = 1 - r_Spearman`` (``float32``, simétrica, diagonal 0, valores en [0, 2]).

    Spearman = Pearson sobre rangos por gen (con empates en rango medio); el Z-score previo es afín y no cambia los rangos.
    """
    ranks = stats.rankdata(x, axis=0).astype(np.float32)
    ranks -= ranks.mean(axis=0)
    ranks /= np.maximum(np.linalg.norm(ranks, axis=0), np.finfo(np.float32).eps)
    dist = 1.0 - ranks.T @ ranks
    np.clip(dist, 0.0, 2.0, out=dist)
    dist = (dist + dist.T) / 2.0
    np.fill_diagonal(dist, 0.0)
    return dist


def umap_embedding(dissimilarity: np.ndarray, seed: int, n_neighbors: int = 15, min_dist: float = 0.1) -> np.ndarray:
    """Proyección UMAP 2D de una matriz de disimilitud precalculada (determinista con ``random_state=seed``, un solo hilo)."""
    import umap  # importación diferida: arranca numba y es lenta

    reducer = umap.UMAP(n_components=2, n_neighbors=min(n_neighbors, dissimilarity.shape[0] - 1), min_dist=min_dist,
                        metric="precomputed", random_state=seed, n_jobs=1)
    return np.asarray(reducer.fit_transform(dissimilarity))


def read_recurrence_table(path: Path, variant: str) -> tuple[pd.DataFrame, int]:
    """Recurrencia por gen de ``variant`` en las particiones del torneo y número total de particiones.

    Returns:
        ``(tabla indexada por gene_id con n_partitions y frequency, n_total_particiones)``.

    Raises:
        FileNotFoundError: Si falta la tabla del torneo. ValueError: Si no contiene la variante.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Falta la tabla de recurrencia del torneo: {path}")
    table = pd.read_csv(path)
    table = table[table["variant"] == variant]
    if table.empty:
        raise ValueError(f"{path.name} no contiene la variante '{variant}'")
    n_total = int(round((table["n_partitions"] / table["frequency"]).median()))
    return table.set_index("gene_id")[["n_partitions", "frequency"]], n_total


def recurrence_of(recurrence: pd.DataFrame, gene_ids: Sequence[str]) -> pd.DataFrame:
    """Recurrencia de ``gene_ids``; los genes que el torneo nunca seleccionó tienen 0 de 0 apariciones."""
    return recurrence.reindex(list(gene_ids)).fillna(0).astype({"n_partitions": int})


def select_test_columns(tests: pd.DataFrame, test: str) -> pd.Series:
    """``-log10(p_adj)`` del contraste elegido en la configuración (``anova`` o ``kruskal_wallis``)."""
    if test not in TESTS:
        raise ValueError(f"hypothesis_test debe ser uno de {TESTS}; recibido '{test}'")
    return tests[f"neglog10_fdr_{test}"]


def umap_table(tests: pd.DataFrame, coords: np.ndarray, selected: np.ndarray) -> pd.DataFrame:
    """Tabla de la figura UMAP (coordenadas, contrastes y marca de pertenencia a la firma) para reproducirla sin recalcular."""
    table = tests.copy()
    table["umap_1"], table["umap_2"] = coords[:, 0], coords[:, 1]
    table["in_signature"] = False
    table.loc[table.index[selected], "in_signature"] = True
    return table
