"""Flujo de la fusión tardía calibrada: validación interna sobre las 20 particiones, ajuste definitivo y persistencia.

Lo invoca ``scripts/06c_train_final_multimodal.py``. Trabaja sobre la tabla alineada de
:func:`glioma.data.tournament_predictions.align_predictions` (probabilidades ``out-of-fold`` de los ganadores de ambos torneos en las
20 particiones, 4 repeticiones x 5 particiones).

* **Validación interna** (:func:`evaluate_folds`). Cada repetición se procesa por separado (cada paciente aparece una vez en ella).
  Para cada partición ``f`` se ajustan ``(T_rna, T_wsi, alpha)`` con las probabilidades de los pacientes de la partición de entrenamiento (4/5) y se
  evalúa la fusión en la partición de validación (1/5), junto con los ganadores unimodales sin calibrar sobre exactamente esos pacientes.
* **Ajuste definitivo** (:func:`fit_definitive`). Las 20 particiones completas (``4N`` filas, cada paciente 4 veces con peso total ``1/N``).

Salvedad metodológica. Las probabilidades ``out-of-fold`` de los pacientes de la partición de entrenamiento proceden de modelos del torneo que se
entrenaron con filas de la partición de validación de esa partición. La fuga solo afecta a la calibración de 3 parámetros, no a las probabilidades de la
partición de validación evaluada (que ningún modelo vio), y se declara en los metadatos. El estimador honesto es el conjunto de prueba independiente del script 07.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from glioma.evaluation.calibration_metrics import FUSION_METRICS, fusion_metrics
from glioma.evaluation.fusion_plots import fold_metrics_figure, parameter_stability_figure
from glioma.models.multimodal_fusion import CalibratedLogOpinionPool
from glioma.utils.atomic_io import write_csv_atomic, write_json_atomic
from glioma.utils.model_io import write_manifest

logger = logging.getLogger(__name__)
METHODS: tuple[str, ...] = ("fusion", "rna", "wsi", "rna_calibrated", "wsi_calibrated")
BASELINES: tuple[str, ...] = ("rna", "wsi")
MODEL_NAME: str = "multimodal_final_model"


def modality_probabilities(table: pd.DataFrame, n_classes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Probabilidades transcriptómicas e histopatológicas y etiquetas de la tabla alineada."""
    return (table[[f"rna_{k}" for k in range(n_classes)]].to_numpy(), table[[f"wsi_{k}" for k in range(n_classes)]].to_numpy(),
            table["y_true"].to_numpy(dtype=int))


def evaluate_folds(table: pd.DataFrame, fusion_cfg: dict[str, Any], classes: list[str], n_bins: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ajusta y evalúa la fusión en cada una de las ``R x K`` particiones originales, repetición a repetición.

    Returns:
        ``(métricas por partición y método en formato largo, parámetros ajustados por partición)``.
    """
    rows, params = [], []
    for repeat, block in table.groupby("repeat", sort=True):
        if block["patient_id"].duplicated().any():
            raise ValueError(f"La repetición {repeat} contiene pacientes duplicados")
        for fold, test in block.groupby("fold", sort=True):
            fit = block[block["fold"] != fold]
            pool = CalibratedLogOpinionPool.from_config(fusion_cfg, classes).fit(*modality_probabilities(fit, len(classes)))
            p_rna, p_wsi, y = modality_probabilities(test, len(classes))
            predictions = {"fusion": pool.predict_proba(p_rna, p_wsi), "rna": p_rna, "wsi": p_wsi,
                           "rna_calibrated": pool.predict_proba(p_rna, None), "wsi_calibrated": pool.predict_proba(None, p_wsi)}
            pid = int(test["partition_id"].iloc[0])
            for method, proba in predictions.items():
                rows.append({"partition_id": pid, "repeat": int(repeat), "fold": int(fold), "method": method, "n_test": len(test),
                             **fusion_metrics(y, proba, n_bins)})
            params.append({"partition_id": pid, "repeat": int(repeat), "fold": int(fold), "n_fit_patients": len(fit), "T_rna": pool.t_rna,
                           "T_wsi": pool.t_wsi, "alpha": pool.alpha, "theta_rna": pool.theta_rna, "theta_wsi": pool.theta_wsi})
    return pd.DataFrame(rows), pd.DataFrame(params)


def summarize(folds: pd.DataFrame, params: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Media y desviación típica (``ddof = 1``) de las métricas por método y de los parámetros estimados en las particiones."""
    metric_summary = folds.groupby("method", sort=False)[list(FUSION_METRICS)].agg(["mean", "std"])
    metric_summary.columns = [f"{m}_{s}" for m, s in metric_summary.columns]
    columns = ["T_rna", "T_wsi", "alpha"]
    param_summary = params[columns].agg(["mean", "std", "min", "max"]).T.rename_axis("parameter").reset_index()
    return metric_summary.loc[list(METHODS)].reset_index(), param_summary


def paired_tests(folds: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Fusión frente a cada ganador unimodal (Wilcoxon bilateral pareado en las particiones) con ajuste de Benjamini-Hochberg.

    ``mean_diff`` es fusión menos ganador; para ``brier`` y ``ece`` un valor negativo favorece a la fusión. Las particiones de repeticiones
    distintas comparten pacientes, de modo que los valores p son descriptivos.
    """
    wide = {m: folds[folds["method"] == m].sort_values("partition_id").set_index("partition_id") for m in ("fusion", *BASELINES)}
    out = []
    for baseline in BASELINES:
        for metric in FUSION_METRICS:
            diff = wide["fusion"][metric].to_numpy() - wide[baseline][metric].to_numpy()
            p_value = 1.0 if np.allclose(diff, 0.0) else float(stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
            out.append({"comparison": f"fusion_vs_{baseline}", "metric": metric, "n_pairs": len(diff), "mean_diff": float(diff.mean()),
                        "std_diff": float(diff.std(ddof=1)), "median_diff": float(np.median(diff)), "p_value": p_value})
    frame = pd.DataFrame(out)
    reject, adjusted, _, _ = multipletests(frame["p_value"], alpha=alpha, method="fdr_bh")
    frame["p_bh"], frame["significant"] = adjusted, reject
    return frame


def fit_definitive(table: pd.DataFrame, fusion_cfg: dict[str, Any], classes: list[str], n_repeats: int
                   ) -> tuple[CalibratedLogOpinionPool, dict[str, Any]]:
    """Ajusta ``(T_rna*, T_wsi*, alpha*)`` con las 20 particiones (``4N`` filas, cada paciente ``R`` veces con peso total ``1/N``).

    Raises:
        ValueError: Si algún paciente no aparece exactamente ``n_repeats`` veces.
    """
    counts = table["patient_id"].value_counts()
    if not (counts == n_repeats).all():
        raise ValueError(f"Cada paciente debe aparecer exactamente {n_repeats} veces en las 20 particiones")
    n_patients = len(counts)
    pool = CalibratedLogOpinionPool.from_config(fusion_cfg, classes)
    p_rna, p_wsi, y = modality_probabilities(table, len(classes))
    pool.fit(p_rna, p_wsi, y, sample_weight=np.full(len(y), 1.0 / (n_repeats * n_patients)))
    return pool, {"n_rows": len(y), "n_patients": n_patients, "row_weight": 1.0 / (n_repeats * n_patients)}


def pooled_oof_metrics(table: pd.DataFrame, pool: CalibratedLogOpinionPool, n_bins: int) -> dict[str, dict[str, float]]:
    """Métricas de las ``4N`` filas con el ajuste definitivo (informativas: los 3 parámetros se ajustaron con las mismas filas)."""
    p_rna, p_wsi, y = modality_probabilities(table, len(pool.classes))
    return {"fusion": fusion_metrics(y, pool.predict_proba(p_rna, p_wsi), n_bins), "rna": fusion_metrics(y, p_rna, n_bins),
            "wsi": fusion_metrics(y, p_wsi, n_bins)}


def save_outputs(task: str, pool: CalibratedLogOpinionPool, fit_info: dict[str, Any], table: pd.DataFrame, folds: pd.DataFrame,
                 params: pd.DataFrame, tests: pd.DataFrame, hashes: dict[str, Any], seed: int, model_dir: Path,
                 out_paths: dict[str, Path], n_bins: int, config_inputs: dict[str, Any]) -> Path:
    """Guarda parámetros congelados, tablas, figuras, metadatos y manifiesto, y verifica la ida y vuelta del modelo en JSON."""
    summary, param_summary = summarize(folds, params)
    tables = out_paths["tables_dir"]
    for name, frame in (("fold_metrics", folds), ("summary", summary), ("fold_parameters", params), ("parameter_summary", param_summary),
                        ("paired_tests", tests)):
        write_csv_atomic(frame, tables / f"final_multimodal_{name}.csv")
    final = {"T_rna": pool.t_rna, "T_wsi": pool.t_wsi, "alpha": pool.alpha}
    fold_metrics_figure(folds, out_paths["plots_dir"] / "final_multimodal_fold_metrics")
    parameter_stability_figure(params, final, out_paths["plots_dir"] / "final_multimodal_parameter_stability")
    model_path = pool.save(model_dir / f"{MODEL_NAME}.json")
    reloaded = CalibratedLogOpinionPool.load(model_path)
    p_rna, p_wsi, _ = modality_probabilities(table, len(pool.classes))
    diff = float(np.abs(reloaded.predict_proba(p_rna, p_wsi) - pool.predict_proba(p_rna, p_wsi)).max())
    if diff > 1e-12:
        raise RuntimeError(f"El modelo recargado no reproduce las probabilidades (diferencia máx. {diff:.3g})")
    metadata = {"task": task, "seed": seed, "classes": list(pool.classes), "parameters": pool.to_dict(), "definitive_fit": fit_info,
                "n_rows": len(table), "n_patients": int(table["patient_id"].nunique()), "inputs": config_inputs, "input_sha256": hashes,
                "internal_validation_summary": summary.to_dict(orient="records"), "parameter_stability": param_summary.to_dict(orient="records"),
                "paired_tests": tests.to_dict(orient="records"), "pooled_oof_metrics_definitive_fit": pooled_oof_metrics(table, pool, n_bins),
                "roundtrip_max_abs_diff": diff,
                "notes": ["Las probabilidades out-of-fold de los pacientes de la partición de entrenamiento proceden de modelos del torneo entrenados con filas del "
                          "partición de validación de esa partición: la fuga solo afecta a la calibración de 3 parámetros y no a las probabilidades evaluadas.",
                          "Los valores p pareados son descriptivos (las repeticiones comparten pacientes).",
                          "En el script 07 el integrador recibe las probabilidades de los modelos definitivos de 06a (100 %) y 06b (85 %), "
                          "entrenados con más datos que los modelos del torneo, por lo que su confianza puede diferir ligeramente.",
                          "El conjunto de prueba independiente (20 %) no se abre en 06c."]}
    meta_path = write_json_atomic(metadata, model_dir / f"{MODEL_NAME}_metadata.json")
    write_json_atomic({k: v for k, v in metadata.items() if k not in ("paired_tests",)}, out_paths["metrics_dir"] / "final_multimodal_summary.json")
    write_manifest(model_dir, [model_path, meta_path], {"seed": seed, "task": task}, name=f"manifest_{MODEL_NAME}.json")
    logger.info("Parámetros definitivos T_rna=%.4f, T_wsi=%.4f, alpha=%.4f guardados en %s", pool.t_rna, pool.t_wsi, pool.alpha, model_path)
    return model_path
