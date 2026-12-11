"""Experimento 3: contrastes pareados con el estadístico ``t`` corregido de Nadeau y Bengio (2003) en los torneos transcriptómico y MIL.

Sobre las 20 particiones de la validación cruzada repetida 4x5 las diferencias ``d_j`` de una métrica entre dos modelos no son independientes
(los conjuntos de entrenamiento se solapan y los pacientes se reutilizan). Nadeau y Bengio corrigen la varianza de la media,

    t = mean(d) / sqrt((1/J + n_2/n_1) * s^2),    s^2 = var(d, ddof=1),    J = 20,    gl = J - 1,

donde ``n_1`` y ``n_2`` son los tamaños de entrenamiento y prueba (aquí ``n_2/n_1 ≈ 107/425``). Las familias de Benjamini-Hochberg son las mismas
que las de los contrastes originales (``tournament_stats.compare_metrics``): una por métrica (Fase 1 y torneo MIL) o por grupo y métrica (Fase 2).
"""

from __future__ import annotations

import itertools
import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from glioma.evaluation.experimentos_complementarios.common import ExperimentContext, md_table, save_table

logger = logging.getLogger(__name__)
ALPHA = 0.05


def corrected_t(diff: np.ndarray, ratio: float) -> tuple[float, float, float]:
    """Estadístico ``t`` corregido, grados de libertad y valor ``p`` bilateral de las diferencias pareadas ``diff``."""
    diff = np.asarray(diff, dtype=float)
    j = len(diff)
    var = float(diff.var(ddof=1))
    mean = float(diff.mean())
    if var == 0.0:
        return (0.0, j - 1, 1.0) if mean == 0.0 else (float(np.sign(mean) * np.inf), j - 1, 0.0)
    t = mean / np.sqrt((1.0 / j + ratio) * var)
    return float(t), float(j - 1), float(2 * stats.t.sf(abs(t), j - 1))


def pairwise_family(wide: pd.DataFrame, ratio: float) -> pd.DataFrame:
    """Contrastes corregidos entre todos los pares de columnas de ``wide`` (filas = particiones) con BH dentro de la familia."""
    rows = []
    for a, b in itertools.combinations(wide.columns, 2):
        diff = (wide[a] - wide[b]).to_numpy()
        t, df, p = corrected_t(diff, ratio)
        rows.append({"model_a": a, "model_b": b, "mean_diff": float(diff.mean()), "sd_diff": float(diff.std(ddof=1)), "t_nb": t, "df": df, "p_nb": p})
    frame = pd.DataFrame(rows)
    frame["p_bh_nb"] = multipletests(frame["p_nb"], method="fdr_bh")[1]
    return frame


def size_ratio(ctx: ExperimentContext) -> tuple[float, float, float]:
    """``(n_2/n_1 medio por partición, n_1 medio, n_2 medio)`` de las 20 particiones congeladas."""
    n_train = np.array([len(p["train_patients"]) for p in ctx.partitions], dtype=float)
    n_test = np.array([len(p["test_patients"]) for p in ctx.partitions], dtype=float)
    return float(np.mean(n_test / n_train)), float(n_train.mean()), float(n_test.mean())


def _merge_original(nb: pd.DataFrame, original: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Une los contrastes corregidos con los de Wilcoxon originales y marca los cambios de significación (``p_bh < 0.05``)."""
    cols = [*keys, "model_a", "model_b", "median_diff_a_minus_b", "p_value", "p_bh"]
    out = nb.merge(original[cols].rename(columns={"p_value": "p_wilcoxon", "p_bh": "p_bh_wilcoxon"}), on=[*keys, "model_a", "model_b"], how="left", validate="1:1")
    out["sig_wilcoxon"], out["sig_nb"] = out["p_bh_wilcoxon"] < ALPHA, out["p_bh_nb"] < ALPHA
    out["cambia"] = out["sig_wilcoxon"] != out["sig_nb"]
    return out


def phase1(ctx: ExperimentContext, ratio: float) -> pd.DataFrame:
    """Fase 1 del torneo transcriptómico (``lasso`` vs ``adaptive_lasso``: esparsidad, estabilidad de Jaccard y AUROC)."""
    tables = ctx.paths["tables_dir"]
    values = pd.read_csv(tables / "rnaseq_tournament_knockoff_phase1_values.csv")
    rows = []
    for metric, block in values.groupby("metric", sort=False):
        wide = block.set_index("partition_id")[["lasso", "adaptive_lasso"]].sort_index()
        rows.append(pairwise_family(wide, ratio).assign(metric=metric))
    original = pd.read_csv(tables / "rnaseq_tournament_knockoff_phase1_posthoc_wilcoxon_bh.csv")
    return _merge_original(pd.concat(rows, ignore_index=True), original, ["metric"]).assign(torneo="RNA Fase 1")


def phase2(ctx: ExperimentContext, ratio: float) -> pd.DataFrame:
    """Fase 2 del torneo transcriptómico (3 clasificadores dentro de cada grupo de genes, 8 métricas)."""
    tables = ctx.paths["tables_dir"]
    metrics = pd.read_csv(tables / "rnaseq_tournament_knockoff_metrics_per_partition.csv")
    original = pd.read_csv(tables / "rnaseq_tournament_knockoff_phase2_posthoc_wilcoxon_bh.csv")
    names = list(dict.fromkeys(original["metric"]))
    rows = []
    for group, block in metrics.groupby("group", sort=False):
        for metric in names:
            wide = block.pivot(index="partition_id", columns="classifier", values=metric).sort_index()
            rows.append(pairwise_family(wide, ratio).assign(group=group, metric=metric))
    return _merge_original(pd.concat(rows, ignore_index=True), original, ["group", "metric"]).assign(torneo="RNA Fase 2")


def mil(ctx: ExperimentContext, ratio: float) -> pd.DataFrame:
    """Torneo MIL (ABMIL, CLAM-SB, CLAM-MB, DTFD-MIL; métricas del post-hoc original)."""
    tables = ctx.paths["tables_dir"]
    metrics = pd.read_csv(tables / "wsi_tournament_metrics_per_partition.csv")
    original = pd.read_csv(tables / "wsi_tournament_posthoc_wilcoxon_bh.csv")
    order = list(pd.unique(pd.concat([original["model_a"], original["model_b"]], ignore_index=True)))   # mismo orden de pares que el original
    rows = []
    for metric in dict.fromkeys(original["metric"]):
        wide = metrics.pivot(index="partition_id", columns="aggregator", values=metric).sort_index()[order]
        rows.append(pairwise_family(wide, ratio).assign(metric=metric))
    return _merge_original(pd.concat(rows, ignore_index=True), original, ["metric"]).assign(torneo="MIL")


def summary_counts(table: pd.DataFrame) -> pd.DataFrame:
    """Número de contrastes, significativos (p_BH < 0.05) con Wilcoxon y con Nadeau-Bengio, y cambios, por torneo."""
    rows = []
    for torneo, block in table.groupby("torneo", sort=False):
        rows.append({"torneo": torneo, "contrastes": len(block), "significativos Wilcoxon-BH": int(block["sig_wilcoxon"].sum()),
                     "significativos NB-BH": int(block["sig_nb"].sum()), "cambian de decisión": int(block["cambia"].sum()),
                     "p_BH mínimo Wilcoxon": block["p_bh_wilcoxon"].min(), "p_BH mínimo NB": block["p_bh_nb"].min()})
    return pd.DataFrame(rows)


def run(ctx: ExperimentContext) -> dict[str, Any]:
    """Ejecuta el experimento 3."""
    ratio, n1, n2 = size_ratio(ctx)
    parts = [phase1(ctx, ratio), phase2(ctx, ratio), mil(ctx, ratio)]
    table = pd.concat(parts, ignore_index=True)
    save_table(table, ctx, "nadeau_bengio_contrastes")
    counts = summary_counts(table)
    cols = ["model_a", "model_b", "metric", "mean_diff", "t_nb", "p_wilcoxon", "p_bh_wilcoxon", "p_nb", "p_bh_nb", "sig_wilcoxon", "sig_nb"]
    p2 = parts[1]
    p2_main = p2[p2["metric"].isin(["auroc", "mcc"])][["group", *cols]]
    flips = table[table["cambia"]][["torneo", *(["group"] if "group" in table else []), *cols]]
    text = "\n".join([
        "## 3. Contrastes t corregidos de Nadeau y Bengio (2003)",
        "",
        f"J = 20 particiones, n_1 ≈ {n1:.0f} (entrenamiento), n_2 ≈ {n2:.0f} (prueba), n_2/n_1 = {ratio:.4f} (media por partición; el enunciado usa 107/425 = "
        f"{107 / 425:.4f}); factor de varianza (1/J + n_2/n_1) = {1 / 20 + ratio:.4f} frente a 1/J = 0.0500 del t pareado ingenuo (inflación de la "
        f"varianza ×{(1 / 20 + ratio) / 0.05:.2f}, es decir, t/{np.sqrt((1 / 20 + ratio) / 0.05):.2f}). Familias BH idénticas a las originales. "
        "Se compara con el post-hoc original (Wilcoxon bilateral + BH, `p_bh_wilcoxon`). Modelos del torneo transcriptómico con ruido `knockoff` "
        "(el usado en los modelos definitivos).",
        "",
        "### Resumen por torneo",
        "",
        md_table(counts, 4),
        "",
        "### Fase 1 RNA (Stabl_Lasso vs Stabl_AL)",
        "",
        md_table(parts[0][cols], 4),
        "",
        "### Torneo MIL (todos los contrastes)",
        "",
        md_table(parts[2][cols], 4),
        "",
        "### Fase 2 RNA: contrastes de clasificadores (AUROC y MCC; las 8 métricas están en el CSV)",
        "",
        md_table(p2_main, 4),
        "",
        "### Contrastes que cambian de decisión a α = 0.05",
        "",
        md_table(flips, 4) if len(flips) else "Ninguno.",
        "",
    ])
    return {"markdown": text, "counts": counts}

