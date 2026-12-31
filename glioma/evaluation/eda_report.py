"""Resumen justificado de las decisiones de diseño del EDA (se escribe en el ``.log``), generado con los números de la ejecución."""

from __future__ import annotations

from typing import Any

import pandas as pd


def _pair(pairs: pd.DataFrame, a: str, b: str) -> pd.Series | None:
    """Fila de ``eda_association_pairs`` para el par (a, b) en cualquier orden, con U orientadas como ``a|b``."""
    hit = pairs[(pairs["variable_a"] == a) & (pairs["variable_b"] == b)]
    if len(hit):
        row = hit.iloc[0]
        return pd.Series({**row.to_dict(), "u_a_given_b": row["theil_x_given_y"], "u_b_given_a": row["theil_y_given_x"]})
    hit = pairs[(pairs["variable_a"] == b) & (pairs["variable_b"] == a)]
    if len(hit):
        row = hit.iloc[0]
        return pd.Series({**row.to_dict(), "u_a_given_b": row["theil_y_given_x"], "u_b_given_a": row["theil_x_given_y"]})
    return None


def decision_summary(summary: dict[str, Any], pairs: pd.DataFrame, cfg: dict[str, Any]) -> list[str]:
    """Líneas de texto con las 5 decisiones de diseño y su justificación estadística."""
    qc, steps, det = cfg["quality_control_eda"], summary["gene_cleaning_steps"], summary["gene_cleaning_details"]
    rules, nid = qc["pca_snr"]["robust_outliers"], qc["noise_injection_decision"]
    corr, out = summary["correlation"], summary["outlier_decision"]
    lines = ["=" * 100, "RESUMEN JUSTIFICADO DE DECISIONES DE DISEÑO (EDA transcriptómico)", "=" * 100]

    lines.append("[1] COLINEALIDAD ENTRE FACTORES (matriz de asociación, cohorte de entrenamiento; V corregida / NMI / U de Theil):")
    for a, b in (("cohort_project", "Centro_Secuenciacion"), ("Clase_Molecular", "Centro_Secuenciacion"), ("Clase_Molecular", "cohort_project"),
                 ("Centro_Secuenciacion", "TSS"), ("Centro_Secuenciacion", "plate")):
        p = _pair(pairs, a, b)
        if p is not None:
            lines.append(f"    {a} ~ {b}: V={p['cramers_v_bc']:.2f}, NMI={p['nmi']:.2f}, U({a}|{b})={p['u_a_given_b']:.2f}, "
                         f"U({b}|{a})={p['u_b_given_a']:.2f}, Fisher p={p['fisher_p']:.1e} [{p['fisher_method']}]")
    lines.append("    U(x|y)=1 => y determina por completo a x (agrupación más gruesa): su varianza aleatoria no es identificable por separado.")

    lines.append("[2] OUTLIERS (N > 500): ΔSNR se diluye ~1/N; la decisión se basa en un consenso robusto (máx. ΔSNR observado %.3f dB)." % out["max_delta_snr_db"])
    lines.append(f"    z_MAD>{rules['mad_z_threshold']:g}: {out['n_flag_z_mad']} muestras (la cola de ΔSNR es asimétrica, por sí solo marca una fracción fija); "
                 f"Mahalanobis estratificado (MCD, Bonferroni<{rules['mahalanobis_fwer']:g}): {out['n_flag_mahalanobis']} de {out['n_mahalanobis_evaluated']} evaluadas "
                 "(el Mahalanobis global marcaría lotes/biología enteros).")
    lines.append(f"    Consenso: {out['reason']}")
    lines.append(f"    Resultado: {out['n_removed_robust']} descartadas por consenso robusto; lista de vigilancia en "
                 "results/tables/eda_outlier_diagnostics.csv. Sin descartes arbitrarios: se retiene lo que es subestructura (no ruido aleatorio).")
    lines.append(f"    Profundidad: {summary['n_depth_failed']} muestras < {cfg['preprocessing']['sequencing_depth']['min_read_counts']:.0e} lecturas.")

    lines.append(f"[3] VARIABLES ARTIFICIALES DE STABL: {corr['fraction_above']:.2%} de las parejas de genes tiene |R|>{nid['pearson_threshold']} "
                 f"(|R| medio {corr['mean_abs_r']:.2f}; {corr['fraction_genes_with_partner']:.1%} de los genes tiene algún compañero por encima del umbral).")
    rec = summary["stabl_noise_recommendation"]
    lines.append(f"    Criterio ({nid['decision_rule']}): {summary['stabl_noise_reason']}.")
    lines.append(f"    Recomendación: {rec.upper()} (config actual: '{summary['stabl_configured_artificial_type']}'). Es informativa: Stabl lee el tipo de "
                 "variables artificiales de stabl.common_params.artificial_type en config_rnaseq.yaml.")

    lines.append(f"[4] CONJUNTO DE GENES CONGELADO: {steps['input']} IDs -> {steps['after_biotype']} (biotipo) -> {steps['after_hgnc']} (HGNC) -> "
                 f"{steps['after_symbol_dedup']} (símbolos únicos). Recuperados por nombre GENCODE oficial: {det.get('symbols_recovered_from_gencode_name', 0)}.")
    lines.append(f"    Sin símbolo HGNC (excluidos): {det['genes_without_valid_hgnc']}, mayoritariamente lncRNA de clon (RP11-..., AC0...) sin nomenclatura oficial.")
    lines.append(f"    filterByExpr sobre todo el train deja {summary['genes_after_filter_by_expr']} genes (solo diagnóstico): el filtro de expresión se reajusta "
                 "en cada partición de entrenamiento; congelar esa lista filtraría información de las particiones de validación. Los Parquet guardan el conjunto estructural.")
    pvca_lines: list[str] = []
    kept, dropped = summary["pvca_terms_kept"], [d for d in summary["pvca_design_decisions"] if not d["kept"]]
    pvca_lines.append(f"[5] PVCA - ESPECIFICACIÓN DEL MODELO MIXTO (REML): se conservan {kept}")
    pvca_lines += [f"    eliminado '{d['term']}': {d['reason']}" for d in dropped]
    pvca_lines.append(f"    peso de ajustes singulares: {summary['pvca_singular_weight'] * 100:.0f} % (diseño configurado completo: "
                 f"{summary['pvca_singular_weight_config_design'] * 100:.0f} %): las singularidades del diseño completo provenían de términos no identificables, no del tamaño muestral.")
    pvca_lines.append("    % varianza (diseño estable): " + ", ".join(f"{k} {v:.1f}" for k, v in summary["pvca_percent"].items()))
    pvca_lines.append("    % varianza (diseño configurado, sensibilidad): " + ", ".join(f"{k} {v:.1f}" for k, v in summary["pvca_percent_config_design"].items()))
    pvca_lines.append("    Cautela: Clase_Molecular y Centro_Secuenciacion siguen parcialmente confundidos (mutantes casi solo en un centro); "
                 "la parte atribuida a la clase incluye varianza no separable del lote.")

    lines += pvca_lines
    lines.append("=" * 100)
    return lines
