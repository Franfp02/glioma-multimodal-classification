"""Salidas de la auditoría de ruido técnico y biología: tablas, figuras, resumen con SHA-256 y manifiesto."""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd

from glioma.data.batch_audit_data import AuditData
from glioma.evaluation.batch_audit_plots import audit_figure
from glioma.evaluation.batch_audit_run import BiologyAudit, NoiseAudit
from glioma.evaluation.batch_audit_tables import write_limma_sar_table, write_pathways_table, write_variance_table
from glioma.evaluation.gsea_audit import select_pathways
from glioma.evaluation.gsea_plots import biology_figure
from glioma.utils.atomic_io import write_csv_atomic, write_json_atomic
from glioma.utils.integrity import file_sha256
from glioma.utils.model_io import environment_versions, write_manifest
from glioma.utils.r_bridge import r_versions

SUMMARY_NAME = "biological_audit_summary.json"
MANIFEST_NAME = "manifest_batch_audit.json"


def write_artifacts(data: AuditData, noise: NoiseAudit, bio: BiologyAudit, collections: Mapping[str, pd.DataFrame], cfg_r: Mapping[str, Any],
                    signature_key: str, tables_dir: Path, plots_dir: Path, seed: int) -> list[Path]:
    """Tablas (CSV y LaTeX), tabla completa del GSEA, mapeo por gen y las dos figuras; devuelve todas las rutas escritas."""
    cfg_b, gsea_cfg = cfg_r["batch_audit"], cfg_r["downstream_interpretation"]["gsea"]
    names = cfg_b["groups"]
    paths = write_variance_table(noise.variance, tables_dir / "batch_effect_variance_partition")
    paths += write_limma_sar_table(noise.limma_sar, tables_dir / "batch_effect_limma_sar")
    paths += write_pathways_table(bio.mapped, tables_dir / "gsea_signature_pathways")
    paths += [write_csv_atomic(bio.gsea, tables_dir / "gsea_all_results.csv"), write_csv_atomic(bio.gene_mapping, tables_dir / "gsea_signature_gene_mapping.csv")]
    paths += audit_figure(noise.pca, data.meta, data.centres, noise.variance, noise.limma_sar, names, plots_dir / "fig_batch_effect_audit")
    members = {n: t.groupby("term")["gene"].agg(set).to_dict() for n, t in collections.items()}
    selected = select_pathways(bio.mapped, cfg_b["cnetplot"]["n_curves"])
    network = select_pathways(bio.mapped.drop_duplicates(["collection", "term"]), cfg_b["cnetplot"]["max_pathways"], keys=("signature_genes",))
    signature = data.groups[signature_key]
    sig_table = noise.limma_sar[noise.limma_sar["group"] == signature_key].set_index("gene_symbol")
    logfc = pd.DataFrame({c: sig_table[f"log2FC_{c}_vs_rest"] for c in data.classes})
    paths += biology_figure(bio.rankings, members, selected, network, signature["gene_symbol"].tolist(), logfc, gsea_cfg["exponent"], seed,
                            plots_dir / "fig_biological_interpretation_gsea_cnetplot")
    return paths


def _finite(value: float) -> Optional[float]:
    """``float`` para JSON estricto (``None`` si no es finito)."""
    return float(value) if np.isfinite(value) else None


def _summary_payload(data: AuditData, noise: NoiseAudit, bio: BiologyAudit, cfg_r: Mapping[str, Any], seed: int) -> dict[str, Any]:
    """Métricas principales de la auditoría para el resumen JSON."""
    gsea_cfg = cfg_r["downstream_interpretation"]["gsea"]
    var = noise.variance.groupby("group")[["pct_clase", "pct_centro", "pct_residual"]].agg(["median", "mean"])
    sar = noise.limma_sar.groupby("group")[["sar", "sar_limma"]].median()
    counts = bio.gsea.groupby(["contrast", "collection"])["significant"].sum()
    return {
        "task": "08_audit_batch_effects_and_biology", "seed": seed, "cohort": "desarrollo limpia (06a), 100 %; el conjunto de prueba independiente no se lee",
        "n_patients": len(data.meta), "n_test_patients_used": 0, "n_genes_limma": int(data.log_cpm.shape[1]), "classes": data.classes, "centres": data.centres,
        "class_counts": data.meta["Clase_Molecular"].value_counts().to_dict(), "centre_counts": data.meta["Centro_Secuenciacion"].value_counts().to_dict(),
        "confounding": noise.confounding,
        "limma": {**{k: (_finite(v) if isinstance(v, float) else v) for k, v in noise.limma["info"].items()}, "trend": cfg_r["batch_audit"]["limma"]["trend"],
                  "robust": cfg_r["batch_audit"]["limma"]["robust"]},
        "pca": {k: {m: (float(v) if np.isscalar(v) else np.asarray(v).tolist()) for m, v in res.items() if m != "scores"} for k, res in noise.pca.items()},
        "variance_partition_pct": {g: {f"{c}_{s}": float(var.loc[g, (c, s)]) for c in var.columns.levels[0] for s in ("median", "mean")} for g in var.index},
        "variance_partition_max_abs_sum_error": float((noise.variance["pct_total"] - 100.0).abs().max()),
        "sar_median": {g: {c: float(sar.loc[g, c]) for c in sar.columns} for g in sar.index},
        "gsea": {"msigdb_release": gsea_cfg["msigdb_release"], "fdr_threshold": gsea_cfg["fdr_threshold"], "permutations": gsea_cfg["permutations"],
                 "n_significant": {f"{c}|{k}": int(v) for (c, k), v in counts.items()},
                 "n_pathways_with_signature_genes": len(bio.mapped), "signature_genes_without_sets": bio.gene_mapping.loc[bio.gene_mapping["n_sets"] == 0, "gene_symbol"].tolist()},
        "r_versions": r_versions(),
    }


def write_summary(path: Path, root: Path, data: AuditData, noise: NoiseAudit, bio: BiologyAudit, cfg_r: Mapping[str, Any], seed: int,
                  inputs: Mapping[str, Path], outputs: list[Path], efficiency: Optional[Mapping[str, Any]]) -> list[Path]:
    """``biological_audit_summary.json`` (métricas principales, SHA-256 de entradas y salidas, entorno y tiempos) y manifiesto de los artefactos."""
    rel = lambda p: str(Path(p).relative_to(root)) if Path(p).is_relative_to(root) else str(p)  # noqa: E731
    payload = _summary_payload(data, noise, bio, cfg_r, seed)
    payload.update({"input_sha256": {name: file_sha256(p) for name, p in inputs.items()}, "output_sha256": {rel(p): file_sha256(p) for p in outputs},
                    "efficiency": dict(efficiency or {}), "environment": {**environment_versions(), "platform": platform.platform()},
                    "notes": ["Clase y Centro están confundidos (Codel solo en el centro 07; los centros 01 y 41 son casi todo IDH_WT): el SNR y el SAR marginales "
                              "pueden sobrestimar el efecto de clase o de centro; se reporta también el SAR moderado de limma (sar_limma, ajustado por el otro factor).",
                              "limma usa el diseño ~ 0 + Clase + Centro; los q de Clase y Centro son BH del F-test moderado sobre todo el transcriptoma.",
                              "variancePartition ajusta Clase como efecto aleatorio de solo 3 niveles (según el enunciado): sus estimaciones son inestables."]})
    summary = write_json_atomic(payload, path)
    manifest = write_manifest(Path(root) / "results", [*outputs, summary], {"task": "08_audit_batch_effects_and_biology", "seed": seed}, MANIFEST_NAME)
    return [summary, manifest]
