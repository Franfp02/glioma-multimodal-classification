"""Estadística de la auditoría de ruido técnico: PCA con ``SNR_batch`` (Clase/Centro), SAR y tablas por gen de ``limma`` y ``variancePartition``.

Definiciones (``Z`` = Z-score de 06a de los genes del grupo, N pacientes; todas las varianzas son poblacionales):

* **SNR_batch en el espacio de componentes**: ``SNR_batch = Var_Clase / Var_Centro`` con ``Var_F = sum_k Var(E[PC_k | F])`` sobre PC1..PCK, es decir, la
  varianza de las medias por nivel del factor ``F`` en cada componente (marginal).
* **SAR** (*signal-to-artifact ratio*, versión marginal): ``SAR_g = |Δmediana_Clase| / (|Δmediana_Centro| + eps)`` con ``Δmediana_F`` la mayor diferencia entre las
  medianas por nivel de ``F`` (Z-score; la ``eps = 1e-5`` es comparable entre genes). La versión ajustada, ``sar_limma``, aplica el mismo cociente
  a los log2FC de limma: ``|log2FC_Clase| / (|log2FC_Centro| + eps)``.
"""

from __future__ import annotations

import itertools
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from glioma.evaluation.pca_snr import pca_from_gram

CLASS, CENTRE = "Clase_Molecular", "Centro_Secuenciacion"


def bh(p: np.ndarray) -> np.ndarray:
    """Valores q de Benjamini-Hochberg (los ``NaN`` se conservan)."""
    p = np.asarray(p, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    q[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return q


def _between_variance(scores: np.ndarray, labels: Sequence[str]) -> float:
    """``sum_k Var(E[PC_k | F])`` (varianza de las medias por nivel, ponderada por tamaño)."""
    labels, centred = np.asarray(labels), scores - scores.mean(axis=0)
    return float(sum(((labels == g).sum() / len(labels)) * (centred[labels == g].mean(axis=0) ** 2).sum() for g in np.unique(labels)))


def pca_snr_marginal(z: np.ndarray, clase: Sequence[str], centro: Sequence[str], n_components: int = 2) -> dict[str, Any]:
    """PCA de ``z`` (pacientes x genes) y ``SNR_batch`` marginal ``Var_Clase / Var_Centro`` en PC1..PCK.

    Returns:
        ``scores`` (N x K), ``explained`` (proporción de varianza), ``var_clase``, ``var_centro`` y ``snr``.
    """
    z = np.asarray(z, dtype=float)
    scores, explained = pca_from_gram(z - z.mean(axis=0), n_components)
    var_c, var_b = _between_variance(scores, clase), _between_variance(scores, centro)
    return {"scores": scores, "explained": explained, "var_clase": var_c, "var_centro": var_b, "snr": var_c / var_b if var_b > 0 else float("inf")}


def max_median_delta(values: pd.DataFrame, labels: Sequence[str]) -> pd.Series:
    """Mayor diferencia absoluta entre las medianas por nivel de ``labels`` para cada columna (gen) de ``values``."""
    med = values.groupby(np.asarray(labels)).median()
    return pd.Series({g: max((abs(med[g][a] - med[g][b]) for a, b in itertools.combinations(med.index, 2)), default=0.0) for g in med.columns})


def sar_table(z: pd.DataFrame, clase: Sequence[str], centro: Sequence[str], eps: float) -> pd.DataFrame:
    """``delta_median_clase``, ``delta_median_centro`` y ``sar`` por gen (columnas de ``z`` = ``gene_id``)."""
    out = pd.DataFrame({"delta_median_clase": max_median_delta(z, clase), "delta_median_centro": max_median_delta(z, centro)})
    out["sar"] = out["delta_median_clase"].abs() / (out["delta_median_centro"].abs() + eps)
    return out


def dominant(table: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Valor (con signo) y nombre de la columna de mayor ``|valor|`` en cada fila."""
    idx = table.abs().to_numpy().argmax(axis=1)
    return pd.Series(table.to_numpy()[np.arange(len(table)), idx], index=table.index), pd.Series(table.columns[idx], index=table.index)


def limma_summary(res: Mapping[str, Any], classes: Sequence[str]) -> pd.DataFrame:
    """Resumen por gen (todo el transcriptoma) de :func:`glioma.utils.r_bridge.r_limma_audit`.

    Columnas: ``log2FC_<contraste>`` y ``q_<contraste>`` (BH sobre todos los genes) de cada contraste, ``log2FC_clase``/``clase_dominante``,
    ``log2FC_centro``/``centro_dominante`` (contraste de mayor |log2FC|), ``q_clase`` y ``q_centro`` (contraste F moderado, BH), ``amean`` y ``sigma``.
    """
    logfc, p, tests = res["logfc"], res["p"], res["tests"]
    rest = [f"{c}_vs_rest" for c in classes]
    pairs = [c for c in logfc.columns if c not in rest]
    out = pd.DataFrame(index=logfc.index)
    for col in logfc.columns:
        out[f"log2FC_{col}"], out[f"q_{col}"] = logfc[col], bh(p[col].to_numpy())
    out["log2FC_clase"], out["clase_dominante"] = dominant(logfc[rest])
    out["log2FC_centro"], out["centro_dominante"] = dominant(logfc[pairs])
    out["q_clase"], out["q_centro"] = bh(tests["p_F_class"].to_numpy()), bh(tests["p_F_centre"].to_numpy())
    return out.join(res["gene_stats"])


def variance_table(fractions: pd.DataFrame) -> pd.DataFrame:
    """Porcentajes de varianza por gen (``pct_clase``, ``pct_centro``, ``pct_residual``) y comprobación de la suma (100 %)."""
    pct = 100.0 * fractions[[CLASS, CENTRE, "Residuals"]]
    out = pct.rename(columns={CLASS: "pct_clase", CENTRE: "pct_centro", "Residuals": "pct_residual"})
    out["pct_total"] = out.sum(axis=1)
    return out
