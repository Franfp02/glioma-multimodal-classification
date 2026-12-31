"""Experimento 2: rendimiento de los modelos definitivos restringido al subgrupo ``TCGA-LGG`` (validación 4x5 y conjunto de prueba independiente N = 134).

Solo reutiliza probabilidades ya guardadas (ganadores de los torneos en las 20 particiones, fusión re-evaluada con los parámetros ajustados en las
otras 4 particiones, y ``results/metrics/final_test_patient_predictions.csv``). No se reentrena ningún modelo.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from glioma.data.final_cohort import VALID_STAGES
from glioma.evaluation.experimentos_complementarios.common import (LGG, SIX_METRICS, ExperimentContext, bootstrap_ci, md_table, mean_sd, metric_row, per_class_counts,
                                                      save_table, stratified_bootstrap_indices, summarize_runs)
from glioma.evaluation.experimentos_complementarios.oof import add_nested_fusion, load_oof_table, load_test_predictions, proba_columns

logger = logging.getLogger(__name__)
MODELS = {"Transcriptómico (Stabl-AL + LR)": "rna", "Histopatológico (ABMIL)": "wsi", "Multimodal (fusión calibrada)": "mm"}
SUBSETS = ("Todos", LGG)


def verify_lgg_profile(ctx: ExperimentContext) -> pd.DataFrame:
    """Centro de secuenciación y aumento (MPP < 0.3 = 40x) de las láminas válidas de cada proyecto TCGA."""
    qc = pd.concat([pd.read_csv(f, dtype={"patient_id": str}) for f in sorted(ctx.paths["wsi_qc_dir"].glob("wsi_qc_batch_*.csv"))])
    counts = pd.read_csv(ctx.paths["wsi_patch_counts"], dtype={"patient_id": str})
    valid = counts[counts["stage"].isin(VALID_STAGES)][["slide_id", "patient_id"]].merge(qc[["slide_id", "mpp_x"]], on="slide_id", how="left")
    valid["project"] = ctx.patients.loc[valid["patient_id"], "cohort_project"].to_numpy()
    valid["x40"] = valid["mpp_x"] < 0.3
    rows = []
    for project, group in valid.groupby("project"):
        pats = ctx.patients[ctx.patients["cohort_project"] == project]
        rows.append({"proyecto": project, "pacientes": len(pats), "láminas válidas": len(group), "láminas 40x (MPP<0.3) %": 100 * group["x40"].mean(),
                     "centros de secuenciación": ",".join(f"{c}:{n}" for c, n in pats["Centro_Secuenciacion"].value_counts().items()),
                     "clases": ",".join(f"{c}:{n}" for c, n in pats["Clase_Molecular"].value_counts().items())})
    return pd.DataFrame(rows)


def fold_and_repeat_metrics(ctx: ExperimentContext, table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Métricas por partición (20) y agrupadas por repetición (las 5 particiones de una repetición cubren cada paciente una vez), por modelo y subgrupo."""
    table = table.assign(project=ctx.patients.loc[table["patient_id"], "cohort_project"].to_numpy())
    per_fold, per_repeat = [], []
    for subset in SUBSETS:
        sub = table if subset == "Todos" else table[table["project"] == subset]
        for name, prefix in MODELS.items():
            for pid, block in sub.groupby("partition_id"):
                per_fold.append({"subgrupo": subset, "modelo": name, "partition_id": pid, "n": len(block),
                                 **metric_row(block["y_true"].to_numpy(), proba_columns(block, prefix, ctx.classes, True), ctx.ece_bins)})
            for rep, block in sub.groupby("repeat"):
                per_repeat.append({"subgrupo": subset, "modelo": name, "repeat": rep, "n": len(block),
                                   **metric_row(block["y_true"].to_numpy(), proba_columns(block, prefix, ctx.classes, True), ctx.ece_bins)})
    return pd.DataFrame(per_fold), pd.DataFrame(per_repeat)


def blind_test_metrics(ctx: ExperimentContext, n_boot: int) -> pd.DataFrame:
    """Métricas puntuales y IC 95 % (*bootstrap* estratificado por clase, mismos remuestreos para los tres modelos) en el test, por subgrupo."""
    test = load_test_predictions(ctx)
    test["project"] = ctx.patients.loc[test["patient_id"], "cohort_project"].to_numpy()
    rows = []
    for subset in SUBSETS:
        sub = test if subset == "Todos" else test[test["project"] == subset]
        y = sub["y_true"].to_numpy()
        indices = stratified_bootstrap_indices(y, n_boot, ctx.seed)
        for name, prefix in MODELS.items():
            proba = proba_columns(sub, prefix, ctx.classes, False)
            point, ci = metric_row(y, proba, ctx.ece_bins), bootstrap_ci(y, proba, indices, ctx.ece_bins)
            rows.append({"subgrupo": subset, "modelo": name, "n": len(sub), **{m: point[m] for m in SIX_METRICS},
                         **{f"{m}_ic95": f"[{ci[m][0]:.3f}, {ci[m][1]:.3f}]" for m in SIX_METRICS}})
    return pd.DataFrame(rows)


def _wide(frame: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Tabla ``media ± DE`` por modelo y subgrupo."""
    summary = summarize_runs(frame, by)
    out = summary[by].copy()
    for m in SIX_METRICS:
        out[m] = [mean_sd(a, b) for a, b in zip(summary[f"{m}_mean"], summary[f"{m}_sd"])]
    return out


def consistency_with_06c(ctx: ExperimentContext, per_fold: pd.DataFrame) -> float:
    """Diferencia máxima entre las métricas por partición recalculadas (cohorte completa) y ``final_multimodal_fold_metrics.csv`` de 06c."""
    saved = pd.read_csv(ctx.paths["tables_dir"] / "final_multimodal_fold_metrics.csv")
    mapping = {"Transcriptómico (Stabl-AL + LR)": "rna", "Histopatológico (ABMIL)": "wsi", "Multimodal (fusión calibrada)": "fusion"}
    diffs = []
    for name, method in mapping.items():
        mine = per_fold[(per_fold["subgrupo"] == "Todos") & (per_fold["modelo"] == name)].set_index("partition_id").sort_index()
        ref = saved[saved["method"] == method].set_index("partition_id").sort_index()
        diffs += [float((mine[m] - ref[m]).abs().max()) for m in ("auroc", "mcc", "balanced_accuracy", "brier", "ece")]
    return max(diffs)


def run(ctx: ExperimentContext, n_boot: int = 2000) -> dict[str, Any]:
    """Ejecuta el experimento 2."""
    table = add_nested_fusion(ctx, load_oof_table(ctx))
    profile = verify_lgg_profile(ctx)
    per_fold, per_repeat = fold_and_repeat_metrics(ctx, table)
    test = blind_test_metrics(ctx, n_boot)
    for name, frame in (("lgg_por_particion", per_fold), ("lgg_por_repeticion", per_repeat), ("lgg_test", test), ("lgg_perfil", profile)):
        save_table(frame, ctx, name)
    lgg_dev = table.drop_duplicates("patient_id")
    lgg_dev = lgg_dev[ctx.patients.loc[lgg_dev["patient_id"], "cohort_project"].to_numpy() == LGG]
    test_all = load_test_predictions(ctx)
    lgg_test = test_all[ctx.patients.loc[test_all["patient_id"], "cohort_project"].to_numpy() == LGG]
    max_diff = consistency_with_06c(ctx, per_fold)
    nfold = per_fold[(per_fold["subgrupo"] == LGG) & (per_fold["modelo"] == list(MODELS)[0])]["n"]
    text = "\n".join([
        "## 2. Evaluación restringida al subgrupo `TCGA-LGG`",
        "",
        "Verificación del perfil del subgrupo (pacientes de desarrollo + test; láminas válidas):",
        "",
        md_table(profile.round(1)),
        "",
        f"LGG en desarrollo: {len(lgg_dev)} pacientes {per_class_counts(lgg_dev['y_true'].to_numpy(), ctx.classes)}; por partición de validación "
        f"{nfold.min()}-{nfold.max()} pacientes (media {nfold.mean():.1f}). LGG en test: {len(lgg_test)} pacientes "
        f"{per_class_counts(lgg_test['y_true'].to_numpy(), ctx.classes)}.",
        "",
        f"Control de consistencia: las métricas por partición recalculadas con la cohorte completa difieren como máximo {max_diff:.1e} de "
        "`results/tables/final_multimodal_fold_metrics.csv` (06c).",
        "",
        "### 2.1 Validación 4x5 (20 particiones): media ± sd entre particiones (cada partición evalúa solo sus pacientes LGG de la partición de validación)",
        "",
        md_table(_wide(per_fold, ["subgrupo", "modelo"])),
        "",
        "### 2.2 Validación 4x5 agrupada por repetición (cada paciente LGG aparece una vez por repetición; media ± sd de las 4 repeticiones)",
        "",
        md_table(_wide(per_repeat, ["subgrupo", "modelo"])),
        "",
        "### 2.3 Conjunto de prueba independiente (modelos definitivos 06a/06b/06c; IC 95 % por *bootstrap* estratificado por clase, 2000 réplicas)",
        "",
        md_table(test[["subgrupo", "modelo", "n", *SIX_METRICS]].round(4)),
        "",
        md_table(test[["subgrupo", "modelo", *[f"{m}_ic95" for m in SIX_METRICS]]]),
        "",
        "Nota: la fusión de la validación 4x5 se re-evalúa con los parámetros ajustados en las 4 particiones restantes (como `evaluate_folds` de 06c); "
        "en el test se usan las probabilidades `prob_mm_*` de 07. La clase IDH_WT en LGG es minoritaria (9 pacientes en test), así que sus "
        "métricas por clase tienen alta incertidumbre.",
        "",
    ])
    return {"markdown": text}
