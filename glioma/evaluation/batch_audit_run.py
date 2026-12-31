"""Cálculo de la auditoría de ruido técnico (parte 1) y del GSEA con mapeo de la firma (parte 2) sobre la cohorte de desarrollo limpia."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from glioma.data.batch_audit_data import AuditData, contingency
from glioma.evaluation.batch_audit_stats import limma_summary, pca_snr_marginal, sar_table, variance_table
from glioma.evaluation.batch_audit_tables import with_groups
from glioma.evaluation.gsea_audit import class_rankings, map_signature_to_pathways, run_gsea_all, signature_gene_mapping
from glioma.utils.r_bridge import r_fisher_test, r_limma_audit, r_variance_partition

logger = logging.getLogger(__name__)
CLASS, CENTRE = "Clase_Molecular", "Centro_Secuenciacion"


@dataclass
class NoiseAudit:
    """Resultados de la parte 1.

    Attributes:
        pca: ``{grupo: salida de pca_snr_marginal}``.
        variance: ``batch_effect_variance_partition`` (una fila por gen de los grupos auditados).
        limma_sar: ``batch_effect_limma_sar`` (una fila por gen: log2FC, q de Clase y Centro, SAR marginal y ``sar_limma``).
        limma: Salida cruda de :func:`glioma.utils.r_bridge.r_limma_audit` (transcriptoma completo).
        confounding: Diagnóstico de la confusión Clase-Centro.
    """

    pca: dict[str, dict[str, Any]]
    variance: pd.DataFrame
    limma_sar: pd.DataFrame
    limma: dict[str, Any]
    confounding: dict[str, Any]


@dataclass
class BiologyAudit:
    """Resultados de la parte 2: rankings, GSEA completo, rutas con genes de la firma y mapeo por gen."""

    rankings: dict[str, pd.Series]
    gsea: pd.DataFrame
    mapped: pd.DataFrame
    gene_mapping: pd.DataFrame


def confounding_diagnostics(meta: pd.DataFrame, seed: int) -> dict[str, Any]:
    """Tabla de contingencia Clase x Centro, V de Cramér, chi-cuadrado y Fisher r x c (Monte Carlo si la tabla es grande)."""
    table = contingency(meta)
    chi2, p_chi2, dof, _ = chi2_contingency(table.to_numpy())
    p_fisher, method = r_fisher_test(table.to_numpy(), 10000, seed)
    cramers_v = float(np.sqrt(chi2 / (table.to_numpy().sum() * (min(table.shape) - 1))))
    return {"contingency": {c: {k: int(v) for k, v in row.items()} for c, row in table.to_dict("index").items()}, "cramers_v": cramers_v,
            "chi2": float(chi2), "chi2_dof": int(dof), "chi2_p": float(p_chi2), "fisher_p": p_fisher, "fisher_method": method}


def run_noise_audit(data: AuditData, cfg_b: Mapping[str, Any], seed: int) -> NoiseAudit:
    """PCA y ``SNR_batch``, ``variancePartition`` (genes de los grupos), ``limma`` (todo el transcriptoma) y SAR."""
    meta, groups, names = data.meta, data.groups, cfg_b["groups"]
    clase, centro = meta[CLASS].tolist(), meta[CENTRE].tolist()
    pca = {k: pca_snr_marginal(data.zscore[g["gene_id"]].to_numpy(), clase, centro, cfg_b["pca"]["n_components"]) for k, g in groups.items()}
    for k, res in pca.items():
        logger.info("PCA %s | SNR marginal %.3f", k, res["snr"])
    ids = pd.Index(pd.concat([g["gene_id"] for g in groups.values()]).unique())
    fractions = r_variance_partition(data.log_cpm[ids].T, clase, centro, cfg_b["variance_partition"]["formula"])
    lim = cfg_b["limma"]
    limma = r_limma_audit(data.log_cpm.T, clase, centro, data.classes, data.centres, lim["reference_centre"], lim["trend"], lim["robust"])
    logger.info("limma | rango del diseño %d (%s), df residual %.0f", limma["info"]["rank"], limma["info"]["design_columns"], limma["info"]["df_residual"])
    summary = limma_summary(limma, data.classes)
    eps = cfg_b["sar_epsilon"]
    sar = sar_table(data.zscore[ids], clase, centro, eps)
    per_gene = summary.loc[ids].join(sar)
    per_gene["sar_limma"] = per_gene["log2FC_clase"].abs() / (per_gene["log2FC_centro"].abs() + eps)
    return NoiseAudit(pca, with_groups(variance_table(fractions), groups, names), with_groups(per_gene, groups, names), limma,
                      confounding_diagnostics(meta, seed))


def run_biology(data: AuditData, audit: NoiseAudit, collections: Mapping[str, pd.DataFrame], gsea_cfg: Mapping[str, Any],
                signature_key: str, seed: int) -> BiologyAudit:
    """Rankings ``S_g`` por clase, GSEA por colección y mapeo de los genes de ``signature_key`` sobre las rutas con FDR < umbral."""
    rankings = class_rankings(audit.limma, data.classes, data.symbols)
    gsea = run_gsea_all(rankings, collections, gsea_cfg, seed)
    signature = data.groups[signature_key]
    mapped = map_signature_to_pathways(gsea, collections, signature, gsea_cfg["fdr_threshold"])
    logger.info("GSEA | %d rutas significativas (FDR < %.2f), %d con genes de la firma", int(gsea["significant"].sum()), gsea_cfg["fdr_threshold"], len(mapped))
    return BiologyAudit(rankings, gsea, mapped, signature_gene_mapping(signature, rankings, collections, mapped))
