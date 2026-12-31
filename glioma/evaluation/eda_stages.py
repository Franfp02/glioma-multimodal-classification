"""Etapas del EDA transcriptómico (solo cohorte de entrenamiento). Cada etapa escribe sus tablas y figuras y devuelve un resumen."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from glioma.data.rnaseq_preproc import log2_cpm_tmm, zscore_columns
from glioma.evaluation import eda_plots as plots
from glioma.evaluation.association_matrix import association_matrices
from glioma.evaluation.confounding import run_confounding
from glioma.evaluation.eda_qc import library_sizes
from glioma.evaluation.figure_io import save_figure
from glioma.evaluation.outlier_detection import decide_outliers
from glioma.evaluation.pca_snr import loo_delta_snr, snr_of_expression
from glioma.evaluation.plot_labels import DEFAULT_LABELS, PlotLabels
from glioma.evaluation.pvca import PvcaResult, run_pvca
from glioma.evaluation.pvca_design import select_random_effects
from glioma.evaluation.stabl_correlation import pearson_pair_stats, recommend_noise

logger = logging.getLogger(__name__)


def depth_stage(counts: pd.DataFrame, meta: pd.DataFrame, min_reads: float, dirs: dict[str, Path],
                plot_labels: PlotLabels = DEFAULT_LABELS) -> tuple[pd.Series, pd.Series]:
    """Paso 1: tamaños de librería, descarte < ``min_reads`` y Plot 1. Devuelve (todos los tamaños, los descartados)."""
    sizes = library_sizes(counts)
    low = sizes[sizes < min_reads]
    pd.DataFrame({"sample_id": sizes.index, "patient_id": meta.loc[sizes.index, "patient_id"].to_numpy(),
                  "Clase_Molecular": meta.loc[sizes.index, "Clase_Molecular"].to_numpy(), "library_size": sizes.to_numpy(),
                  "passes_depth": (sizes >= min_reads).to_numpy()}).to_csv(dirs["tables"] / "eda_library_sizes_train.csv", index=False)
    save_figure(plots.plot_library_sizes(sizes, meta.loc[sizes.index, "Clase_Molecular"], min_reads, plot_labels),
                dirs["plots"] / "eda_01_library_sizes")
    logger.info("Profundidad: %d/%d muestras con N_i < %.0f lecturas (mediana %.1f M)", len(low), len(sizes), min_reads,
                sizes.median() / 1e6)
    return sizes, low


def confounding_stage(meta: pd.DataFrame, qc: dict[str, Any], seed: int, dirs: dict[str, Path],
                      plot_labels: PlotLabels = DEFAULT_LABELS) -> pd.DataFrame:
    """Paso 2: Chi-cuadrado/Fisher de ``Clase_Molecular`` vs centro y TSS, tablas y Plot 2."""
    cfg = qc["confounding"]
    results, tables = run_confounding(meta, cfg["target"], cfg["variables"], cfg["fisher_simulations"], seed, cfg["alpha"])
    results.to_csv(dirs["tables"] / "eda_confounding_tests.csv", index=False)
    for variable, table in tables.items():
        table.to_csv(dirs["tables"] / f"eda_contingency_{cfg['target']}_vs_{variable}.csv")
    center = qc["pca_snr"]["plot_center_variable"]
    row = results.set_index("variable").loc[center]
    text = f"Fisher p = {row['fisher_p']:.2e} | χ² p = {row['chi2_p']:.2e} | V de Cramér = {row['cramers_v']:.2f}"
    save_figure(plots.plot_confounding(tables[center], center, cfg["target"], text, plot_labels), dirs["plots"] / "eda_02_confounding_center")
    return results


def association_stage(meta: pd.DataFrame, qc: dict[str, Any], terms: list[str], seed: int, dirs: dict[str, Path],
                      plot_labels: PlotLabels = DEFAULT_LABELS) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Matriz de asociación (V de Cramér, NMI, U de Theil, Fisher/Chi²) entre factores técnicos y ``Clase_Molecular`` + Plot 5."""
    cfg = qc["association"]
    wanted = [qc["confounding"]["target"], *cfg["variables"], *[f for t in terms for f in t.split(":")]]
    variables = [v for i, v in enumerate(wanted) if v in meta.columns and v not in wanted[:i]]
    missing = [v for v in cfg["variables"] if v not in meta.columns]
    if missing:
        logger.warning("Variables ausentes en los metadatos (se omiten en la matriz de asociación): %s", missing)
    mats, pairs = association_matrices(meta, variables, cfg["fisher_simulations"], seed, cfg["max_exact_cells"])
    for name in ("cramers_v_bc", "cramers_v", "nmi", "theil_u", "fisher_p"):
        mats[name].to_csv(dirs["tables"] / f"eda_association_{name}.csv")
    pairs.to_csv(dirs["tables"] / "eda_association_pairs.csv", index=False)
    save_figure(plots.plot_association(mats, plot_labels), dirs["plots"] / "eda_05_association_matrix")
    return mats, pairs


def snr_stage(counts: pd.DataFrame, meta: pd.DataFrame, cfg: dict[str, Any], dirs: dict[str, Path], seed: int,
              plot_labels: PlotLabels = DEFAULT_LABELS) -> dict[str, Any]:
    """Pasos 3-4: preprocesado, PCA-SNR global, LOO, decisión robusta de outliers y Plots 3A/3B."""
    pre, snr_cfg = cfg["preprocessing"], cfg["quality_control_eda"]["pca_snr"]
    expr = log2_cpm_tmm(counts, meta[snr_cfg["group_variable"]].tolist(), pre["edger_filter_by_expr"], pre["tmm_normalization"])
    x, labels, zs = expr.log_cpm.to_numpy(), meta[snr_cfg["group_variable"]].to_numpy(), pre["zscore_scaling"]
    snr, scores, ratio = snr_of_expression(x, labels, snr_cfg["n_components"], zs["with_mean"], zs["with_std"])
    loo = loo_delta_snr(x, labels, snr_cfg["n_components"], snr_cfg["n_jobs"], zs["with_mean"], zs["with_std"])
    delta = pd.Series(loo.delta_db, index=counts.columns, name="delta_snr_db")
    rules = snr_cfg["robust_outliers"]
    strata = meta[rules["strata"]].astype(str).agg("|".join, axis=1).to_numpy()
    decision = decide_outliers(delta, scores, strata, rules, seed, cfg["quality_control_eda"]["confounding"]["fisher_simulations"])
    diag = decision.diagnostics.assign(snr_without_sample_db=loo.snr_loo_db)
    diag.to_csv(dirs["tables"] / "eda_outlier_diagnostics.csv", index_label="sample_id")
    diag[["snr_without_sample_db", "delta_snr_db", "removed"]].rename(columns={"removed": "is_outlier"}).to_csv(
        dirs["tables"] / "eda_snr_loo.csv", index_label="sample_id")
    ring = diag["candidate"].to_numpy()
    label = "Outlier descartado" if diag["removed"].any() else "Candidato robusto (retenido)"
    save_figure(plots.plot_pca(scores, ratio, labels, meta[snr_cfg["plot_center_variable"]].to_numpy(), snr, ring, label,
                               plot_labels, snr_cfg["plot_center_variable"]), dirs["plots"] / "eda_03a_pca_snr")
    save_figure(plots.plot_delta_snr(delta, set(decision.candidates), decision.mad_threshold_db),
                dirs["plots"] / "eda_03b_delta_snr_loo")
    pd.Series(expr.log_cpm.columns, name="gene_id").to_csv(dirs["tables"] / "eda_genes_pass_filterByExpr_train.csv", index=False)
    logger.info("SNR global = %.2f dB (métrica descriptiva)", snr)
    return {"snr_db": snr, "pc_variance": ratio.tolist(), "genes_after_filter": expr.n_genes_kept, "decision": decision,
            "tmm_reference_sample": expr.tmm_state.ref_sample}


def pvca_stage(x: np.ndarray, meta: pd.DataFrame, qc: dict[str, Any], mats: dict[str, pd.DataFrame], zs: dict[str, Any],
               dirs: dict[str, Path], plot_labels: PlotLabels = DEFAULT_LABELS) -> dict[str, Any]:
    """Paso 5: PVCA con el diseño estable (poda por anidamiento/identificabilidad) y sensibilidad con el diseño configurado."""
    cfg, terms = qc["pvca"], qc["pvca"]["random_effects"]
    design = cfg["stable_design"]
    if design["enabled"]:
        kept, decisions = select_random_effects(terms, mats["theil_u"], meta, design["protected"], design["nested_threshold"], design["min_cell_size"])
        decisions.to_csv(dirs["tables"] / "eda_pvca_design_decisions.csv", index=False)
    else:
        kept, decisions = list(terms), pd.DataFrame({"term": terms, "kept": True, "reason": "diseño de config (poda desactivada)"})
    primary: PvcaResult = run_pvca(x, meta, kept, cfg["variance_threshold"], zs["with_mean"], zs["with_std"])
    sensitivity: PvcaResult = primary if kept == list(terms) else run_pvca(x, meta, terms, cfg["variance_threshold"], zs["with_mean"], zs["with_std"])
    if primary.singular_weight > design["max_singular_weight"]:
        logger.warning("PVCA: %.0f %% de la varianza ponderada en ajustes singulares (> %.0f %%): interpretar con cautela",
                       primary.singular_weight * 100, design["max_singular_weight"] * 100)
    table = pd.DataFrame({"percent_stable_design": primary.percent, "percent_config_design": sensitivity.percent})
    table.to_csv(dirs["tables"] / "eda_pvca_variance.csv", index_label="factor")
    dropped = [plot_labels.term(t) for t in decisions.loc[~decisions["kept"], "term"]]
    note = (f"Diseño estable: {len(kept)} términos; excluidos: {', '.join(dropped) if dropped else 'ninguno'} | "
            f"peso de ajustes singulares {primary.singular_weight * 100:.0f} %")
    save_figure(plots.plot_pvca(primary.percent, primary.n_components, primary.cumulative_variance, note, plot_labels),
                dirs["plots"] / "eda_04_pvca")
    return {"pvca_percent": primary.percent.to_dict(), "pvca_percent_config_design": sensitivity.percent.to_dict(),
            "pvca_terms_kept": kept, "pvca_design_decisions": decisions.to_dict("records"), "pvca_n_components": primary.n_components,
            "pvca_cumulative_variance": primary.cumulative_variance, "pvca_fit_status": primary.fit_status,
            "pvca_singular_weight": primary.singular_weight, "pvca_singular_weight_config_design": sensitivity.singular_weight}


def structure_stage(counts: pd.DataFrame, meta: pd.DataFrame, cfg: dict[str, Any], mats: dict[str, pd.DataFrame],
                    dirs: dict[str, Path], plot_labels: PlotLabels = DEFAULT_LABELS) -> dict[str, Any]:
    """Pasos 5-6 sobre la cohorte final: SNR final, PVCA estable y correlación gen-gen para recomendar el tipo de variable artificial de Stabl."""
    pre, qc = cfg["preprocessing"], cfg["quality_control_eda"]
    group, zs = qc["pca_snr"]["group_variable"], pre["zscore_scaling"]
    expr = log2_cpm_tmm(counts, meta[group].tolist(), pre["edger_filter_by_expr"], pre["tmm_normalization"])
    x = expr.log_cpm.to_numpy()
    final_snr = snr_of_expression(x, meta[group].to_numpy(), qc["pca_snr"]["n_components"], zs["with_mean"], zs["with_std"])[0]
    logger.info("SNR de la cohorte final (sin outliers) = %.2f dB", final_snr)
    pvca = pvca_stage(x, meta, qc, mats, zs, dirs, plot_labels)
    z, _, _ = zscore_columns(x, zs["with_mean"], zs["with_std"])
    nid = qc["noise_injection_decision"]
    corr = pearson_pair_stats(z, nid["pearson_threshold"], nid["block_size"], nid["n_jobs"])
    choice, reason = recommend_noise(corr, nid["decision_rule"], nid["min_pair_fraction"], nid["min_partner_fraction"])
    configured = cfg["stabl"]["common_params"]["artificial_type"]
    logger.info("RECOMENDACIÓN STABL: %s | %s | config actual artificial_type='%s'", choice.upper(), reason, configured)
    return {"final_snr_db": final_snr, **pvca, "correlation": corr, "stabl_noise_recommendation": choice, "stabl_noise_reason": reason,
            "stabl_configured_artificial_type": configured}
