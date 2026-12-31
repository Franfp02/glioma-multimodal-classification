"""Contraste de un modelo de referencia sencillo frente al ganador de un torneo sobre las mismas 20 particiones (``t`` corregido de Nadeau-Bengio, BH por métrica)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

from glioma.evaluation.experimentos_complementarios.common import SIX_METRICS, ExperimentContext, bootstrap_ci, stratified_bootstrap_indices
from glioma.evaluation.experimentos_complementarios.nadeau_bengio import corrected_t, size_ratio
from glioma.evaluation.calibration_metrics import brier_score, expected_calibration_error
from glioma.evaluation.classification_metrics import macro_ovr_metrics

TOURNAMENT_METRICS: tuple[str, ...] = ("auroc", "auprc", "mcc", "f1_macro", "balanced_accuracy", "accuracy")


def full_metric_row(y: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """Las ocho métricas macro-OvR del torneo más Brier multiclase y ECE de unas probabilidades."""
    y, proba = np.asarray(y, dtype=int), np.asarray(proba, dtype=float)
    return {**macro_ovr_metrics(y, proba), "brier": brier_score(y, proba), "ece": expected_calibration_error(y, proba, n_bins)}


def nb_contrast(ctx: ExperimentContext, candidate: pd.DataFrame, reference: pd.DataFrame, metrics: Sequence[str] = TOURNAMENT_METRICS) -> pd.DataFrame:
    """Contrastes ``candidato - referencia`` por métrica (pareados por ``partition_id``), con ``p`` ingenuo, Wilcoxon y NB (BH sobre las métricas).

    Args:
        ctx: Contexto (para ``n_2/n_1``).
        candidate: Tabla con ``partition_id`` y las métricas del modelo de referencia.
        reference: Tabla con ``partition_id`` y las métricas del modelo ganador.
        metrics: Métricas a contrastar.
    """
    ratio = size_ratio(ctx)[0]
    cand, ref = candidate.set_index("partition_id").sort_index(), reference.set_index("partition_id").sort_index()
    if list(cand.index) != list(ref.index):
        raise ValueError("Las particiones de la línea base y del ganador no coinciden")
    rows = []
    for metric in metrics:
        diff = (cand[metric] - ref[metric]).to_numpy(dtype=float)
        t_nb, df, p_nb = corrected_t(diff, ratio)
        naive = stats.ttest_1samp(diff, 0.0)
        try:
            p_w = float(stats.wilcoxon(diff).pvalue)
        except ValueError:
            p_w = float("nan")
        rows.append({"metric": metric, "mean_baseline": float(cand[metric].mean()), "mean_winner": float(ref[metric].mean()), "mean_diff": float(diff.mean()),
                     "sd_diff": float(diff.std(ddof=1)), "t_naive": float(naive.statistic), "p_naive": float(naive.pvalue), "p_wilcoxon": p_w, "t_nb": t_nb,
                     "df": df, "p_nb": p_nb})
    frame = pd.DataFrame(rows)
    frame["p_bh_nb"] = multipletests(frame["p_nb"], method="fdr_bh")[1]
    frame["sig_nb"] = frame["p_bh_nb"] < 0.05
    return frame


N_BOOT = 2000


def macro_auroc(y: np.ndarray, proba: np.ndarray) -> float:
    """AUROC macro-OvR (sin renormalizar)."""
    return float(roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=list(range(proba.shape[1]))))


def paired_bootstrap_delta(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, seed: int) -> dict[str, float]:
    """Diferencia de AUROC ``a - b`` con IC 95 % percentil y ``p`` bilateral del *bootstrap* pareado estratificado (mismos remuestreos)."""
    deltas = np.array([macro_auroc(y[i], p_a[i]) - macro_auroc(y[i], p_b[i]) for i in stratified_bootstrap_indices(y, N_BOOT, seed)])
    p = float(min(1.0, 2 * min((deltas <= 0).mean(), (deltas >= 0).mean()) + 1.0 / (N_BOOT + 1)))
    return {"delta": macro_auroc(y, p_a) - macro_auroc(y, p_b), "ci_lo": float(np.percentile(deltas, 2.5)), "ci_hi": float(np.percentile(deltas, 97.5)), "p": p}


def test_comparison(ctx: ExperimentContext, y: np.ndarray, models: dict[str, np.ndarray]) -> tuple[list[dict[str, str]], dict[str, float]]:
    """Métricas del test con IC 95 % (bootstrap estratificado, mismos remuestreos) de dos modelos y Δ AUROC pareado del primero menos el segundo."""
    idx = stratified_bootstrap_indices(y, N_BOOT, ctx.seed)
    rows = []
    for name, proba in models.items():
        point, ci = full_metric_row(y, proba, ctx.ece_bins), bootstrap_ci(y, proba, idx, ctx.ece_bins)
        rows.append({"modelo": name, **{m: f"{point[m]:.3f} [{ci[m][0]:.3f}, {ci[m][1]:.3f}]" for m in SIX_METRICS}})
    first, second = list(models.values())[:2]
    return rows, paired_bootstrap_delta(y, first, second, ctx.seed)
