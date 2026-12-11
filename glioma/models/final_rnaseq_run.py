"""Flujo completo del ajuste definitivo transcriptómico (preprocesamiento, firma de Stabl, clasificadores y diagnósticos).

El módulo concentra la lógica que invoca ``scripts/06a_train_final_rnaseq.py``, que queda limitado a la interfaz de línea de
comandos. TODO el ajuste (``filterByExpr``, TMM, Z-score, Stabl y clasificadores de la firma y de los sub-paneles de la literatura)
usa el 100 % de la cohorte de desarrollo limpia (:mod:`glioma.data.final_cohort`, 532 pacientes), de modo que todas las aproximaciones
transcriptómicas se entrenan con exactamente los mismos pacientes. No queda ningún conjunto de validación interno, y el rendimiento
honesto es el del conjunto de prueba independiente (script 07) y el de las 20 particiones del torneo. Todas las rutas de entrada (cohorte de desarrollo, tabla de recurrencia del torneo) y de salida (modelos, tablas,
métricas, figuras) se reciben como diccionarios resueltos, de modo que las pruebas pueden redirigirlas a ``scratch/``.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from glioma.data.rna_preprocessor import RnaPreprocessor
from glioma.data.rnaseq_fold import TournamentData, encode_labels
from glioma.evaluation.final_rnaseq_diagnostics import DiagnosticsInputs, run_diagnostics
from glioma.evaluation.final_rnaseq_stats import read_recurrence_table
from glioma.models.final_rnaseq import (GroupModel, build_final_stabl_cfg, fit_group_model, panel_columns, run_final_stabl,
                                        signature_table, stability_scores_table)
from glioma.models.stabl_snapshot import SNAPSHOT_NAME, load_snapshot, save_snapshot
from glioma.utils.atomic_io import write_csv_atomic, write_json_atomic
from glioma.utils.integrity import file_sha256
from glioma.utils.model_io import load_classifier, save_classifier, write_manifest

logger = logging.getLogger(__name__)
SIGNATURE_GROUP: str = "stabl_signature"


def print_plan(fit: TournamentData, cfg: dict[str, Any], classes: list[str], out_dir: Path, out_paths: dict[str, Path]) -> None:
    """Muestra la cohorte, las decisiones configuradas y las salidas previstas, sin ejecutar ningún ajuste."""
    final = cfg["final_models"]
    counts = fit.labels.value_counts().reindex(classes).to_dict()
    logger.info("PLAN | %d genes x %d pacientes de la cohorte de desarrollo limpia (100 %%) | clases %s", *fit.counts.shape, counts)
    logger.info("  Stabl %s con ruido %s, n_bootstraps=%s", final["signature"]["stabl_variant"], final["signature"]["artificial_type"],
                final["signature"]["n_bootstraps"] or cfg["stabl"]["common_params"]["n_bootstraps"])
    logger.info("  clasificadores por grupo: %s | salidas en %s", final["classifiers"], out_dir)
    logger.info("  diagnósticos: figuras en %s y tablas de la firma en %s", out_paths["plots_dir"], out_paths["tables_dir"])
    logger.info("Con --run se entrena y con --diagnostics-only se regeneran los diagnósticos de unos modelos ya guardados.")


def check_preprocessor(pre: RnaPreprocessor, data: TournamentData, x: np.ndarray) -> float:
    """Diferencia máxima entre ``transform`` de los conteos de entrenamiento y la matriz Z-score del ajuste (en unidades Z)."""
    diff = float(np.abs(pre.transform(data.counts) - x).max())
    logger.info("Comprobación del preprocesador: |transform(entrenamiento) - ajuste| máx. = %.3g (unidades Z)", diff)
    return diff


def save_models(models: list[GroupModel], model_dir: Path) -> dict[str, Path]:
    """Guarda cada clasificador y verifica que el modelo recargado reproduce las probabilidades sobre una matriz aleatoria."""
    files: dict[str, Path] = {}
    rng = np.random.default_rng(0)
    for model in models:
        path = save_classifier(model.estimator, model_dir, f"{model.group}__{model.classifier}")
        probe = rng.normal(size=(8, len(model.columns)))
        if not np.allclose(load_classifier(path).predict_proba(probe), model.estimator.predict_proba(probe), atol=1e-10):
            raise RuntimeError(f"{path.name}: el modelo recargado no reproduce las probabilidades")
        files[model.group] = path
    return files


def diagnostics_inputs(cfg: dict[str, Any], x: np.ndarray, y: np.ndarray, gene_ids: np.ndarray, symbols: np.ndarray,
                       classes: list[str], signature: pd.DataFrame, stabl: Any, in_paths: dict[str, Path],
                       out_paths: dict[str, Path], seed: int) -> DiagnosticsInputs:
    """Agrupa las entradas de los diagnósticos, con la ruta de la tabla del torneo y los directorios de salida."""
    diag = cfg["final_models"]["diagnostics"]
    return DiagnosticsInputs(x, y, gene_ids, symbols, classes, signature, stabl, cfg["final_models"]["signature"]["stabl_variant"], seed,
                             diag, in_paths["tables_dir"] / diag["tournament_signature_frequency"],
                             out_paths["plots_dir"], out_paths["tables_dir"], out_paths["metrics_dir"])


def regenerate_diagnostics(data: TournamentData, cfg: dict[str, Any], classes: list[str], in_paths: dict[str, Path],
                           out_paths: dict[str, Path], model_dir: Path, seed: int) -> None:
    """Regenera figuras y tablas desde el preprocesador, la firma y la instantánea de Stabl ya guardados.

    Raises:
        FileNotFoundError: Si no existen modelos definitivos en ``model_dir``.
        ValueError: Si los pacientes de la matriz actual difieren de los del entrenamiento definitivo.
    """
    if not (model_dir / "manifest.json").exists():
        raise FileNotFoundError(f"No hay modelos definitivos en {model_dir}: ejecuta antes --run")
    meta = json.loads((model_dir / "final_rnaseq_metadata.json").read_text(encoding="utf-8"))
    patients = list(data.counts.columns)
    if patients != meta["patients"]:
        raise ValueError("Los pacientes de la matriz actual no coinciden con los del entrenamiento definitivo (¿cambió el EDA?)")
    pre = RnaPreprocessor.load(model_dir)
    x, y = pre.transform(data.counts), encode_labels(data.labels[patients], classes)
    symbols = data.symbols.reindex(pre.gene_ids).to_numpy()
    signature = pd.read_csv(out_paths["tables_dir"] / "final_rnaseq_signature.csv", keep_default_na=False, na_values=[""])
    summary = run_diagnostics(diagnostics_inputs(cfg, x, y, pre.gene_ids, symbols, classes, signature,
                                                 load_snapshot(model_dir / SNAPSHOT_NAME), in_paths, out_paths, seed))
    logger.info("Diagnósticos regenerados: %s", summary["figures"])


def _fit_models(cfg: dict[str, Any], x: np.ndarray, y: np.ndarray, result: Any, gene_ids: np.ndarray, symbols: np.ndarray,
                seed: int, grid_jobs: int) -> list[GroupModel]:
    """Ajusta el clasificador definitivo de la firma de Stabl y el de cada sub-panel de la literatura."""
    final = cfg["final_models"]
    models = [fit_group_model(SIGNATURE_GROUP, final["classifiers"][SIGNATURE_GROUP], x, y, result.selected, gene_ids, symbols,
                              cfg["classifiers"], seed, grid_jobs)]
    for panel, spec in cfg["literature_subpanels"].items():
        cols, missing = panel_columns(symbols, spec["genes"])
        if missing:
            logger.warning("%s: genes ausentes tras filterByExpr: %s", panel, missing)
        models.append(fit_group_model(panel, final["classifiers"][panel], x, y, cols, gene_ids, symbols, cfg["classifiers"], seed,
                                      grid_jobs, missing))
    return models


def _summary(task: str, seed: int, classes: list[str], patients: list[str], y: np.ndarray, pre: RnaPreprocessor, diff: float,
             result: Any, stabl_cfg: dict[str, Any], models: list[GroupModel], files: dict[str, Any], final: dict[str, Any],
             sig_csv: Path) -> dict[str, Any]:
    """Metadatos completos del ajuste definitivo (preprocesamiento, Stabl, modelos, decisiones posteriores y notas)."""
    sig_cfg = final["signature"]
    return {"task": task, "seed": seed, "classes": classes, "n_patients": len(patients), "patients": patients,
            "training_set": "100 % de la cohorte de desarrollo limpia (sin reparto de validación)",
            "class_counts": {c: int((y == i).sum()) for i, c in enumerate(classes)}, "preprocessing": pre.info,
            "preprocessor_roundtrip_max_abs_diff": diff,
            "stabl": {"variant": result.variant, "artificial_type": stabl_cfg["common_params"]["artificial_type"],
                      "n_bootstraps": stabl_cfg["common_params"]["n_bootstraps"], "theta": result.theta,
                      "min_fdp_plus": result.min_fdp_plus, "n_selected": result.n_selected, "seconds": result.seconds},
            "models": [{"group": m.group, "classifier": m.classifier, "n_genes": len(m.columns), "gene_ids": m.gene_ids,
                        "symbols": m.symbols, "best_params": m.best_params, "inner_cv_auroc": m.cv_score, "seconds": m.seconds,
                        "missing_genes": m.missing_genes, "file": files["models"][m.group].name} for m in models],
            "decisions_post_hoc": final["classifiers"] | {"stabl_variant": sig_cfg["stabl_variant"]},
            "notes": ["inner_cv_auroc es optimista para la firma de Stabl, porque los genes se eligieron con los mismos pacientes de "
                      "entrenamiento. Las estimaciones no sesgadas por la selección de genes son las del torneo (20 particiones) y las del "
                      "conjunto de prueba independiente (script 07).",
                      f"Las variables artificiales de Stabl son de tipo '{stabl_cfg['common_params']['artificial_type']}', según final_models.signature "
                      "en config_rnaseq.yaml."],
            "signature_csv_sha256": file_sha256(sig_csv)}


def train_and_save(task: str, data: TournamentData, cfg: dict[str, Any], classes: list[str], opts: argparse.Namespace,
                   in_paths: dict[str, Path], out_paths: dict[str, Path], model_dir: Path, seed: int) -> None:
    """Preprocesa, selecciona la firma y entrena los modelos con ``data`` (100 % de la cohorte de desarrollo limpia).

    Exporta modelos, preprocesador, tablas, metadatos y diagnósticos; el preprocesador queda ajustado con los 532 pacientes.
    """
    final, sig_cfg = cfg["final_models"], cfg["final_models"]["signature"]
    read_recurrence_table(in_paths["tables_dir"] / final["diagnostics"]["tournament_signature_frequency"], sig_cfg["stabl_variant"])
    patients = list(data.counts.columns)
    y = encode_labels(data.labels[patients], classes)
    pre, x = RnaPreprocessor.fit(data.counts, data.labels[patients].tolist(), cfg["preprocessing"])
    diff = check_preprocessor(pre, data, x)
    gene_ids, symbols = pre.gene_ids, data.symbols.reindex(pre.gene_ids).to_numpy()
    stabl_cfg = build_final_stabl_cfg(cfg["stabl"], sig_cfg["artificial_type"], opts.n_bootstraps or sig_cfg["n_bootstraps"])
    result = run_final_stabl(sig_cfg["stabl_variant"], x, y, stabl_cfg, opts.stabl_jobs)
    models = _fit_models(cfg, x, y, result, gene_ids, symbols, seed, opts.grid_jobs or final["grid_n_jobs"])
    files = {"preprocessor": pre.save(model_dir), "models": save_models(models, model_dir),
             "stabl_snapshot": save_snapshot(result.model, model_dir / SNAPSHOT_NAME)}
    signature = signature_table(result, gene_ids, symbols, models[0], classes)
    sig_csv = write_csv_atomic(signature, out_paths["tables_dir"] / "final_rnaseq_signature.csv")
    write_csv_atomic(stability_scores_table(result, gene_ids, symbols), out_paths["tables_dir"] / "final_rnaseq_stability_scores.csv")
    summary = _summary(task, seed, classes, patients, y, pre, diff, result, stabl_cfg, models, files, final, sig_csv)
    write_json_atomic(summary, model_dir / "final_rnaseq_metadata.json")
    write_json_atomic({k: v for k, v in summary.items() if k != "patients"}, out_paths["metrics_dir"] / "final_rnaseq_summary.json")
    manifest = write_manifest(model_dir, [*files["preprocessor"], *files["models"].values(), files["stabl_snapshot"],
                                          model_dir / "final_rnaseq_metadata.json"], {"seed": seed, "task": task})
    logger.info("Firma definitiva de %d genes; modelos y manifiesto en %s (%s)", result.n_selected, model_dir, manifest.name)
    try:
        run_diagnostics(diagnostics_inputs(cfg, x, y, gene_ids, symbols, classes, signature, result.model, in_paths, out_paths, seed))
    except Exception as exc:  # noqa: BLE001  (los modelos ya están guardados y no debe perderse el entrenamiento)
        raise RuntimeError(f"Los diagnósticos fallaron ({type(exc).__name__}: {exc}); los modelos ya están guardados, "
                           "por lo que basta corregir y ejecutar --diagnostics-only") from exc
