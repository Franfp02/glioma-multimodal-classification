"""Experimento 4b: modelo de referencia histopatológico sencillo (regresión logística sobre el *mean pooling* de H-optimus-0) frente al ABMIL ganador.

Mismas 20 particiones congeladas y mismas métricas que el torneo MIL; el contraste usa el ``t`` corregido de Nadeau-Bengio. En el conjunto de prueba independiente
(N = 134) se ajusta con el 100 % de la cohorte de desarrollo y se compara con el ABMIL definitivo congelado (``final_test_patient_predictions.csv``).
La evaluación en el test es POST HOC y exploratoria: no modifica ni selecciona ningún modelo.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from glioma.evaluation.experimentos_complementarios.baseline_compare import full_metric_row, nb_contrast, test_comparison
from glioma.evaluation.experimentos_complementarios.common import (ExperimentContext, md_table, mean_sd, run_parallel, save_table)
from glioma.evaluation.experimentos_complementarios.embeddings import patient_means
from glioma.evaluation.experimentos_complementarios.oof import load_test_predictions, proba_columns
from glioma.evaluation.experimentos_complementarios.probes import fit_predict_logreg

logger = logging.getLogger(__name__)


def baseline_partition(pid: int, x: np.ndarray, y: np.ndarray, idx_train: np.ndarray, idx_test: np.ndarray, n_classes: int, seed: int, n_bins: int) -> dict[str, Any]:
    """Métricas de la sonda de clase molecular en una partición."""
    proba = fit_predict_logreg(x[idx_train], y[idx_train], x[idx_test], n_classes, seed)
    return {"partition_id": pid, **full_metric_row(y[idx_test], proba, n_bins)}


def run(ctx: ExperimentContext) -> dict[str, Any]:
    """Ejecuta el experimento 4b y devuelve la sección Markdown y las tablas."""
    info, x = patient_means(ctx)
    y, position, k = info["y"].to_numpy(dtype=int), {p: i for i, p in enumerate(info.index)}, len(ctx.classes)
    jobs = [(int(p["partition_id"]), x, y, np.array([position[q] for q in p["train_patients"]]), np.array([position[q] for q in p["test_patients"]]), k,
             ctx.seed + int(p["partition_id"]), ctx.ece_bins) for p in ctx.partitions]
    base = pd.DataFrame(run_parallel(baseline_partition, jobs, n_jobs=16)).sort_values("partition_id")
    winner = ctx.cfg_m["fusion"]["inputs"]["wsi"]["aggregator"]
    ref = pd.read_csv(ctx.paths["tables_dir"] / "wsi_tournament_metrics_per_partition.csv")
    ref = ref[ref["aggregator"] == winner].sort_values("partition_id")
    contrast = nb_contrast(ctx, base, ref)
    dev_idx = np.array(sorted({position[q] for p in ctx.partitions for q in p["test_patients"]}))   # los 532 pacientes de las particiones
    test = load_test_predictions(ctx)
    te_idx = np.array([position[p] for p in test["patient_id"]])
    if not np.array_equal(y[te_idx], test["y_true"].to_numpy()):
        raise ValueError("Las etiquetas del test no coinciden con las de las predicciones guardadas")
    p_base = fit_predict_logreg(x[dev_idx], y[dev_idx], x[te_idx], k, ctx.seed)
    p_abmil, y_test = proba_columns(test, "wsi", ctx.classes, False), test["y_true"].to_numpy()
    rows, delta = test_comparison(ctx, y_test, {"Mean pooling + LR (línea base)": p_base, f"{winner.upper()} (definitivo congelado)": p_abmil})
    per_part_out = base.assign(modelo="mean_pooling_lr")
    save_table(per_part_out, ctx, "baseline_wsi_meanpool_por_particion")
    save_table(contrast, ctx, "baseline_wsi_meanpool_contraste_nb")
    save_table(pd.DataFrame(rows), ctx, "baseline_wsi_meanpool_test")
    cv_rows = [{"modelo": "Mean pooling + LR", **{m: mean_sd(base[m].mean(), base[m].std()) for m in ("auroc", "auprc", "mcc", "f1_macro", "balanced_accuracy")}},
               {"modelo": winner.upper(), **{m: mean_sd(ref[m].mean(), ref[m].std()) for m in ("auroc", "auprc", "mcc", "f1_macro", "balanced_accuracy")}}]
    md = ["## 4b. Línea base histopatológica: mean pooling de H-optimus-0 + regresión logística", "",
          f"Vector medio por paciente (1536-D), regresión logística L2 con `C` interno, mismas {len(base)} particiones que el torneo MIL.", "",
          "### Validación 4x5 (media ± sd de las 20 particiones)", "", md_table(pd.DataFrame(cv_rows)), "",
          f"### Contraste `mean pooling − {winner}` (t corregido de Nadeau-Bengio, BH sobre las 6 métricas)", "", md_table(contrast), "",
          "### Conjunto de prueba independiente (N = 134; POST HOC, exploratorio): estimación [IC 95 % bootstrap estratificado, 2000 réplicas]", "", md_table(pd.DataFrame(rows)), "",
          f"Δ AUROC (mean pooling − {winner}) en el test = {delta['delta']:+.4f} (IC 95 % [{delta['ci_lo']:+.4f}, {delta['ci_hi']:+.4f}], p bootstrap pareado = "
          f"{delta['p']:.4f}).", ""]
    return {"markdown": "\n".join(md), "contrast": contrast, "cv": base, "test_delta": delta, "p_base_test": p_base}
