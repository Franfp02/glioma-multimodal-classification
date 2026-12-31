"""Auditoría de ruido técnico (efecto de centro) e interpretación biológica de la firma de Stabl, solo con la cohorte de desarrollo (532 pacientes).

Matriz: la de 06a (``filterByExpr`` + TMM + ``log2(CPM_TMM + 1)`` y Z-score, preprocesador congelado). El conjunto de prueba independiente no se lee en ningún momento.
Todas las llamadas a R (``limma``, ``variancePartition``, ``clusterProfiler``) pasan por :mod:`glioma.utils.r_bridge`.

1. **Auditoría** de la firma (9 genes) y del Subpanel 2 (20 genes): PCA con ``SNR_batch = Var_Clase / Var_Centro`` (PC1-PC2), ``variancePartition`` con
   ``(1|Clase) + (1|Centro)`` (porcentajes exactos) y ``limma`` (``lmFit`` + ``eBayes``, ``~ 0 + Clase + Centro``, transcriptoma completo) con
   SAR (marginal, medianas de Z-score) = |Δmediana_Clase| / (|Δmediana_Centro| + 1e-5); ``sar_limma`` es la versión ajustada, con los log2FC.
2. **Biología**: ranking ``S_g = sign(log2FC) * (-log10 p)`` por clase (cada clase frente al resto, ajustado por centro), GSEA con MSigDB Hallmark y GO BP
   (FDR < 0.05) y mapeo de los genes de la firma sobre las rutas significativas.
3. **Salidas**: tablas CSV/LaTeX en ``results/tables/``, figuras PNG/PDF en ``results/plots/`` y ``results/metrics/biological_audit_summary.json``
   con SHA-256 de entradas y salidas (+ ``results/manifest_batch_audit.json``).

Sin ``--run`` solo se comprueban las entradas (cohorte de 06a, conjuntos MSigDB con su SHA-256) y se imprime el plan.

Uso: ``PYTHONHASHSEED=42 python scripts/08_audit_batch_effects_and_biology.py [--run]``
"""

from glioma.utils.reproducibility import set_global_seed  # noqa: I001  (primer import científico)

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Optional

from glioma.data.batch_audit_data import METADATA_NAME, load_audit_data, read_final_metadata
from glioma.data.msigdb import load_collections
from glioma.evaluation.batch_audit_outputs import SUMMARY_NAME, write_artifacts, write_summary
from glioma.evaluation.batch_audit_run import run_biology, run_noise_audit
from glioma.utils.cli import run_guarded
from glioma.utils.config import CONFIG_DIR, load_config, resolve_paths
from glioma.utils.efficiency_tracker import EfficiencyTracker
from glioma.utils.logging_utils import setup_logging

ROOT_DIR = Path(__file__).resolve().parents[1]
TASK_NAME = "08_audit_batch_effects_and_biology"
SIGNATURE_KEY = "stabl_signature"
logger = logging.getLogger(TASK_NAME)


def build_arg_parser() -> argparse.ArgumentParser:
    """Argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="store_true", help="ejecuta la auditoría (sin esta opción solo se verifican las entradas)")
    parser.add_argument("--data-root", type=Path, default=ROOT_DIR, help="raíz de las entradas (conteos, preprocesador 06a y MSigDB)")
    parser.add_argument("--output-root", type=Path, default=ROOT_DIR, help="raíz de las salidas (tablas, figuras, métricas y registros)")
    return parser


def input_files(in_paths: dict[str, Path], cfg_r: dict[str, Any]) -> dict[str, Path]:
    """Archivos de entrada cuyo SHA-256 se registra (datos de desarrollo, estado de 06a, MSigDB y configuración)."""
    model_dir = in_paths["final_models_dir"] / "rnaseq"
    files = {"patient_splits": in_paths["processed_splits"], "counts_train_eda_clean": in_paths[cfg_r["final_models"]["input_counts"]],
             "transcriptomics_metadata": in_paths["transcriptomics_metadata_csv"], "gene_annotation_clean": in_paths["gene_annotation_clean"],
             "rna_preprocessor_npz": model_dir / "rna_preprocessor.npz", "rna_preprocessor_json": model_dir / "rna_preprocessor.json",
             "final_rnaseq_metadata": model_dir / METADATA_NAME, "config_rnaseq": CONFIG_DIR / "config_rnaseq.yaml",
             "config_global": CONFIG_DIR / "config_global.yaml"}
    gsea_cfg = cfg_r["downstream_interpretation"]["gsea"]
    files.update({f"msigdb_{name}": in_paths["msigdb_dir"] / spec["file"] for name, spec in gsea_cfg["msigdb_collections"].items()})
    return files


def execute(opts: argparse.Namespace, cfg_g: dict[str, Any], cfg_r: dict[str, Any]) -> int:
    """Verifica las entradas y, con ``--run``, ejecuta la auditoría y exporta todos los artefactos."""
    seed, cfg_b, gsea_cfg = cfg_g["reproducibility"]["master_seed"], cfg_r["batch_audit"], cfg_r["downstream_interpretation"]["gsea"]
    in_paths, out_paths = resolve_paths(opts.data_root, cfg_g), resolve_paths(opts.output_root, cfg_g)
    collections = load_collections(in_paths["msigdb_dir"], gsea_cfg)
    inputs = input_files(in_paths, cfg_r)
    missing = [str(p) for p in inputs.values() if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"faltan entradas: {missing}")
    meta = read_final_metadata(in_paths["final_models_dir"] / "rnaseq")
    if not opts.run:
        logger.info("PLAN | %d pacientes de desarrollo (06a), grupos %s, MSigDB %s (%s); con --run se escribirá en %s", len(meta["patients"]),
                    list(cfg_b["groups"]), gsea_cfg["msigdb_release"], {k: len(v["term"].unique()) for k, v in collections.items()},
                    out_paths["tables_dir"].parent)
        return 0
    with EfficiencyTracker(TASK_NAME, output_dir=out_paths["efficiency_dir"], track_gpu=False) as tracker:
        data = load_audit_data(in_paths, cfg_g, cfg_r)
        noise = run_noise_audit(data, cfg_b, seed)
        bio = run_biology(data, noise, collections, gsea_cfg, SIGNATURE_KEY, seed)
        outputs = write_artifacts(data, noise, bio, collections, cfg_r, SIGNATURE_KEY, out_paths["tables_dir"], out_paths["plots_dir"], seed)
    extra = write_summary(out_paths["metrics_dir"] / SUMMARY_NAME, opts.output_root, data, noise, bio, cfg_r, seed, inputs, outputs,
                          getattr(tracker, "metrics", None))
    logger.info("Auditoría completada: %d archivos; resumen en %s", len(outputs) + len(extra), extra[0])
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    """Punto de entrada no interactivo. Devuelve 0 si es correcto, 1 si faltan entradas y 2 si son inválidas."""
    cfg_g, cfg_r = load_config("global"), load_config("rnaseq")
    set_global_seed(cfg_g["reproducibility"]["master_seed"])
    opts = build_arg_parser().parse_args(argv)
    setup_logging(resolve_paths(opts.output_root, cfg_g)["batch_audit_log"])
    return run_guarded(lambda: execute(opts, cfg_g, cfg_r), logger, "Entradas ausentes", "Entrada inválida", invalid_errors=(ValueError, RuntimeError))


if __name__ == "__main__":
    sys.exit(main())
