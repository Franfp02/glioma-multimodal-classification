"""Entrenamiento de los modelos transcriptómicos definitivos sobre el 100 % de la cohorte de desarrollo limpia (sin particiones).

Reutiliza sin duplicar lógica el material del torneo: Stabl (:func:`glioma.models.stabl_variants.fit_stabl`), la
rejilla y la CV interna de los clasificadores (:func:`glioma.models.rna_classifiers.fit_search`) y el preprocesamiento
(:class:`glioma.data.rna_preprocessor.RnaPreprocessor`). Aquí solo se añade lo propio del ajuste final: la configuración
de variables artificiales de Stabl, el ajuste de un grupo de variables y las tablas de la firma definitiva.

Los coeficientes de la regresión logística están en el espacio Z-score de entrenamiento (comparables entre genes).
"""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from glioma.models.rna_classifiers import DISPLAY_NAMES, fit_search, selected_columns
from glioma.models.stabl_variants import StablResult, fit_stabl

logger = logging.getLogger(__name__)


@dataclass
class GroupModel:
    """Clasificador definitivo de un grupo de variables (firma de Stabl o subpanel) y su trazabilidad."""

    group: str
    classifier: str
    estimator: Any                    # ``best_estimator_`` reajustado con el 100 % de la cohorte de desarrollo limpia (532 pacientes)
    columns: np.ndarray               # índices de columna sobre la matriz Z-score de entrenamiento
    gene_ids: list[str]
    symbols: list[str]
    best_params: dict[str, Any]
    cv_score: float
    seconds: float
    missing_genes: list[str]


def build_final_stabl_cfg(stabl_cfg: dict[str, Any], artificial_type: str, n_bootstraps: Optional[int] = None) -> dict[str, Any]:
    """Copia de ``stabl`` con el tipo de variable artificial (y, opcionalmente, los *bootstraps*) del entrenamiento final; el resto no cambia."""
    cfg = copy.deepcopy(stabl_cfg)
    cfg["common_params"]["artificial_type"] = artificial_type
    if n_bootstraps is not None:
        cfg["common_params"]["n_bootstraps"] = int(n_bootstraps)
    return cfg


def run_final_stabl(variant: str, x: np.ndarray, y: np.ndarray, stabl_cfg: dict[str, Any], n_jobs: Optional[int] = None) -> StablResult:
    """Stabl sobre la matriz de la cohorte de desarrollo limpia (100 %); se detiene si la firma queda vacía (no se entrena un modelo sin genes)."""
    result = fit_stabl(variant, x, y, stabl_cfg, cache=None, n_jobs=n_jobs, keep_model=True)
    if result.n_selected == 0:
        raise RuntimeError(f"Stabl {variant} no seleccionó ningún gen con el conjunto de entrenamiento: revisa n_bootstraps/ruido antes de continuar")
    return result


def fit_group_model(group: str, classifier: str, x: np.ndarray, y: np.ndarray, columns: Sequence[int], gene_ids: np.ndarray,
                    symbols: np.ndarray, clf_cfg: dict[str, Any], seed: int, grid_n_jobs: int, missing: Sequence[str] = ()) -> GroupModel:
    """Ajusta ``classifier`` (rejilla + CV interna de 5 particiones) con las ``columns`` de la matriz de entrenamiento."""
    columns = np.asarray(columns, dtype=int)
    if len(columns) == 0:
        raise ValueError(f"{group}: sin variables para entrenar")
    t0 = time.perf_counter()
    search = fit_search(classifier, selected_columns(x, columns), y, clf_cfg, seed, grid_n_jobs)
    seconds = time.perf_counter() - t0
    logger.info("%s | %s: %d genes, CV AUROC %.4f, %s (%.1f s)", group, DISPLAY_NAMES[classifier], len(columns), search.best_score_,
                search.best_params_, seconds)
    return GroupModel(group, classifier, search.best_estimator_, columns, gene_ids[columns].tolist(), [str(s) for s in symbols[columns]],
                      dict(search.best_params_), float(search.best_score_), seconds, list(missing))


def panel_columns(symbols: np.ndarray, genes: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    """Columnas de un subpanel (misma regla del torneo: símbolos HGNC presentes tras ``filterByExpr``) y símbolos ausentes."""
    mask = np.isin(symbols, list(genes))
    return np.flatnonzero(mask), sorted(set(genes) - set(symbols[mask]))


def signature_table(result: StablResult, gene_ids: np.ndarray, symbols: np.ndarray, model: GroupModel, classes: Sequence[str]) -> pd.DataFrame:
    """Firma definitiva: genes seleccionados, frecuencia de estabilidad máxima y coeficientes del clasificador por clase.

    Las columnas ``coef_<clase>`` proceden de ``coef_`` del clasificador (``NaN`` si no es lineal); ``coef_abs_sum`` es la suma de
    valores absolutos entre clases (importancia global del gen en el espacio Z-score).
    """
    cols = result.selected
    table = pd.DataFrame({"gene_id": gene_ids[cols], "gene_symbol": symbols[cols], "stability_max_frequency": result.max_scores[cols],
                          "stabl_theta": result.theta})
    coef = getattr(model.estimator, "coef_", None)
    for i, name in enumerate(classes):
        table[f"coef_{name}"] = coef[i] if coef is not None and coef.shape == (len(classes), len(cols)) else np.nan
    table["coef_abs_sum"] = table[[f"coef_{c}" for c in classes]].abs().sum(axis=1, min_count=1)
    return table.sort_values(["stability_max_frequency", "coef_abs_sum"], ascending=False, kind="mergesort").reset_index(drop=True)


def stability_scores_table(result: StablResult, gene_ids: np.ndarray, symbols: np.ndarray) -> pd.DataFrame:
    """Frecuencia de estabilidad máxima de todos los genes retenidos y marca de selección (diagnóstico de la firma)."""
    table = pd.DataFrame({"gene_id": gene_ids, "gene_symbol": symbols, "stability_max_frequency": result.max_scores})
    table["selected"] = False
    table.loc[result.selected, "selected"] = True
    return table.sort_values("stability_max_frequency", ascending=False, kind="mergesort").reset_index(drop=True)
