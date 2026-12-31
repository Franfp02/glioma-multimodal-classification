"""Análisis exploratorio, control de calidad y detección de *outliers* de la cohorte transcriptómica (solo entrenamiento).

La fase A realiza la limpieza estructural y la partición. Es la única que toca el conjunto de test, y solo para escribirlo.

1. Ensamblado de los 666 conteos crudos (STAR ``unstranded``), limpieza de la anotación génica (versión de Ensembl, duplicados y
   biotipos ``protein_coding`` y ``lncRNA`` con símbolo HGNC) y división según ``patient_splits.csv``.
2. Escritura de ``counts_train_raw.parquet`` y ``counts_test_raw.parquet`` (genes por muestras, ZSTD). El test queda congelado
   (solo lectura y SHA-256 registrado) y no se vuelve a leer ni a analizar.

La fase B realiza el análisis exploratorio exclusivamente sobre ``counts_train_raw.parquet`` (etapas en ``glioma.evaluation.eda_stages``).

3. Profundidad de lectura (menos de 10 M de lecturas), con la figura 1.
4. Confundimiento de ``Clase_Molecular`` con centro y TSS (figura 2) y matriz de asociación entre todos los factores (V de Cramér,
   NMI y U de Theil, figura 5).
5. ``filterByExpr``, TMM, ``log2(CPM + 1)`` y Z-score, seguidos de PCA-SNR, *Leave-One-Out* y *outliers* robustos (z_MAD,
   Mahalanobis estratificado y test de aleatoriedad), con las figuras 3A y 3B.
6. PVCA con modelos lineales mixtos (REML) de diseño estable, con la figura 4.
7. Correlación entre genes y recomendación del tipo de variable artificial de Stabl. Al final se registra un resumen razonado de las decisiones.

Salidas: ``counts_train_eda_clean.parquet``, ``outliers_transcriptomica_train.csv``, tablas, métricas y registro.

Uso: ``PYTHONHASHSEED=42 python scripts/02_eda_transcriptomics.py [--output-root RUTA]``
"""

from glioma.utils.reproducibility import set_global_seed  # noqa: I001  (primer import científico)

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Callable, Collection, Optional

import pandas as pd

from glioma.data.development import read_patient_splits
from glioma.data.gene_annotation import SymbolMapper, clean_gene_annotation, orgdb_official_symbols, orgdb_symbol_mapper
from glioma.data.rnaseq_matrix import (BlindTestOverwriteError, assemble_counts_matrix, read_counts_parquet,
                                       write_blind_test_parquet, write_counts_parquet)
from glioma.evaluation.eda_qc import build_outlier_report, robust_filter_label
from glioma.evaluation.eda_report import decision_summary
from glioma.utils.integrity import file_sha256
from glioma.evaluation.eda_stages import (association_stage, confounding_stage, depth_stage, snr_stage, structure_stage)
from glioma.evaluation.plot_labels import PlotLabels
from glioma.utils.config import load_config, resolve_paths
from glioma.utils.efficiency_tracker import track_efficiency
from glioma.utils.r_bridge import r_versions
from glioma.utils.logging_utils import setup_logging
from glioma.utils.atomic_io import write_json_atomic
from glioma.utils.cli import add_output_root

ROOT_DIR = Path(__file__).resolve().parents[1]
logger = logging.getLogger("02_eda_transcriptomics")


def load_inputs(paths: dict[str, Path]) -> pd.DataFrame:
    """Metadatos transcriptómicos (1 muestra por paciente) validados contra ``patient_splits.csv`` (fuente de verdad)."""
    splits = read_patient_splits(paths)[["patient_id", "split"]]
    meta = pd.read_csv(paths["transcriptomics_metadata_csv"], dtype=str, keep_default_na=False)
    if meta["patient_id"].duplicated().any() or meta["sample_barcode"].duplicated().any():
        raise ValueError("Los metadatos deben tener exactamente 1 muestra por paciente")
    merged = meta.merge(splits, on="patient_id", how="left", suffixes=("", "_splits"), validate="one_to_one")
    if merged["split_splits"].isna().any() or (merged["split"] != merged["split_splits"]).any():
        raise ValueError("La columna 'split' de los metadatos no coincide con patient_splits.csv")
    return merged.drop(columns="split_splits")


def split_and_freeze(meta: pd.DataFrame, paths: dict[str, Path], cfg: dict[str, Any], root: Path, symbol_mapper: SymbolMapper,
                     official_provider: Callable[[], Collection[str]]) -> dict[str, Any]:
    """Fase A: ensambla, limpia genes y escribe los Parquet de train y de test (congelado). No analiza nada."""
    pre, qc = cfg["preprocessing"], cfg["quality_control_eda"]
    matrix, annotation = assemble_counts_matrix([root / p for p in meta["counts_relpath"]], meta["sample_barcode"].tolist(),
                                                qc["counts_matrix"]["counts_column"], qc["counts_matrix"]["n_read_workers"])
    train_ids = meta.loc[meta["split"] == "train", "sample_barcode"].tolist()
    test_ids = meta.loc[meta["split"] == "test", "sample_barcode"].tolist()
    official = official_provider() if pre["biotypes"].get("recover_hgnc_from_gencode_name") else None
    cleaned = clean_gene_annotation(matrix, annotation, pre["biotypes"]["allowed_biotypes"], train_ids, pre["biotypes"]["require_valid_hgnc"],
                                    symbol_mapper, pre["ensembl_cleaning"]["remove_version"], official)
    del matrix
    cleaned.annotation.to_csv(paths["gene_annotation_clean"], index=False)
    opts = {"compression": qc["parquet"]["compression"], "compression_level": qc["parquet"]["compression_level"]}
    write_counts_parquet(cleaned.counts[train_ids], paths["counts_train_raw"], **opts)
    test_sha = write_blind_test_parquet(cleaned.counts[test_ids], paths["counts_test_raw"], read_only=qc["parquet"]["test_read_only"], **opts)
    logger.info("Partición: %d train / %d test | %d genes limpios", len(train_ids), len(test_ids), len(cleaned.counts))
    return {"gene_cleaning_steps": cleaned.steps, "gene_cleaning_details": cleaned.details, "test_sha256": test_sha}


def run_eda(meta_train: pd.DataFrame, paths: dict[str, Path], cfg: dict[str, Any], dirs: dict[str, Path],
            seed: int) -> tuple[dict[str, Any], pd.DataFrame]:
    """Fase B: lee solo ``counts_train_raw.parquet`` y encadena las etapas. Devuelve (resumen, tabla de pares de asociación)."""
    qc, pre = cfg["quality_control_eda"], cfg["preprocessing"]
    counts = read_counts_parquet(paths["counts_train_raw"])
    meta = meta_train.set_index("sample_barcode").loc[counts.columns]
    min_reads, pl = pre["sequencing_depth"]["min_read_counts"], PlotLabels.from_config(qc.get("plot_labels"))
    _, low = depth_stage(counts, meta, min_reads, dirs, pl)
    kept = [s for s in counts.columns if s not in low.index]
    counts_d, meta_d = counts[kept], meta.loc[kept]
    confounding = confounding_stage(meta_d, qc, seed, dirs, pl)
    mats, pairs = association_stage(meta_d, qc, qc["pvca"]["random_effects"], seed, dirs, pl)
    snr = snr_stage(counts_d, meta_d, cfg, dirs, seed, pl)
    dec, rules = snr["decision"], qc["pca_snr"]["robust_outliers"]
    failures = {}
    if len(dec.removed_robust):
        failures[robust_filter_label(rules["mad_z_threshold"], rules["mahalanobis_fwer"])] = dec.removed_robust
    build_outlier_report(meta["patient_id"], low, failures, min_reads).to_csv(paths["eda_outliers"], index=False)
    removed = set(dec.removed_robust.index)
    clean = [s for s in kept if s not in removed]
    write_counts_parquet(counts[clean], paths["counts_train_eda_clean"], qc["parquet"]["compression"], qc["parquet"]["compression_level"])
    structure = structure_stage(counts[clean], meta.loc[clean], cfg, mats, dirs, pl)
    diag = dec.diagnostics
    outlier_summary = {"max_delta_snr_db": float(diag["delta_snr_db"].max()), "n_flag_z_mad": int(diag["flag_z_mad"].sum()),
                       "n_flag_mahalanobis": int(diag["flag_mahalanobis"].sum()), "n_mahalanobis_evaluated": int(diag["mahalanobis_p"].notna().sum()),
                       "n_candidates": len(dec.candidates), "candidates": dec.candidates, "structure_p": dec.structure_p, "reason": dec.reason,
                       "n_removed_robust": len(dec.removed_robust), "mad_threshold_db": dec.mad_threshold_db, "n_loo_cohort": len(diag)}
    logger.info("Cohorte train: %d -> %d muestras (descartadas: %d por profundidad, %d por ΔSNR)", counts.shape[1], len(clean), len(low), len(removed))
    return ({"n_train": counts.shape[1], "n_depth_failed": len(low), "n_outliers_removed": len(removed), "n_train_clean": len(clean),
             "confounding": confounding.to_dict("records"), "snr_db": snr["snr_db"], "pc_variance": snr["pc_variance"],
             "genes_after_filter_by_expr": snr["genes_after_filter"], "tmm_reference_sample": snr["tmm_reference_sample"], "outlier_decision": outlier_summary,
             "association_pairs": pairs.to_dict("records"), **structure}, pairs)


def run(opts: argparse.Namespace, root: Path = ROOT_DIR, symbol_mapper: SymbolMapper = orgdb_symbol_mapper,
        official_provider: Callable[[], Collection[str]] = orgdb_official_symbols) -> dict[str, Any]:
    """Ejecuta las fases A y B y devuelve el resumen (también escrito en ``results/metrics``)."""
    cfg_g, cfg = load_config("global"), load_config("rnaseq")
    paths = resolve_paths(root, cfg_g)
    dirs = {"plots": paths["plots_dir"], "tables": paths["tables_dir"]}
    for folder in (paths["eda_dir"], paths["metrics_dir"], *dirs.values()):
        folder.mkdir(parents=True, exist_ok=True)
    meta = load_inputs(paths)
    summary = split_and_freeze(meta, paths, cfg, root, symbol_mapper, official_provider)
    eda, pairs = run_eda(meta[meta["split"] == "train"], paths, cfg, dirs, cfg_g["reproducibility"]["master_seed"])
    summary.update(eda)
    summary["test_sha256_after"] = file_sha256(paths["counts_test_raw"])
    summary["test_untouched"] = summary["test_sha256_after"] == summary["test_sha256"]
    summary["software"] = r_versions()
    summary["decision_summary"] = decision_summary(summary, pairs, cfg)
    for line in summary["decision_summary"]:
        logger.info(line)
    write_json_atomic(summary, paths["metrics_dir"] / "eda_transcriptomics_summary.json")
    logger.info("Conjunto de prueba independiente %s (sha256 %s)", "INTACTO" if summary["test_untouched"] else "¡MODIFICADO!", summary["test_sha256_after"][:16])
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_output_root(parser, ROOT_DIR, "raíz de datos, resultados y registros (pruebas bajo scratch/)")
    return parser


@track_efficiency("02_eda_transcriptomics", track_gpu=False)  # solo CPU: no abrir CUDA
def main(argv: Optional[list[str]] = None) -> int:
    """Punto de entrada no interactivo. Códigos: 0 correcto, 2 entradas inválidas, 3 conjunto de prueba independiente alterado o protegido."""
    cfg_g = load_config("global")
    set_global_seed(cfg_g["reproducibility"]["master_seed"])
    opts = build_arg_parser().parse_args(argv)
    log_path = opts.output_root / cfg_g["paths"]["eda_log"]
    setup_logging(log_path)
    try:
        summary = run(opts, opts.output_root)
    except BlindTestOverwriteError as exc:
        logger.error("Conjunto de prueba independiente protegido: %s", exc)
        return 3
    except (FileNotFoundError, ValueError) as exc:
        logger.error("Entradas inválidas: %s", exc)
        return 2
    return 0 if summary["test_untouched"] else 3


if __name__ == "__main__":
    sys.exit(main())
