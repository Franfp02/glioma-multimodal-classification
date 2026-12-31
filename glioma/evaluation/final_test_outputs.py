"""Salidas de la evaluación del conjunto de prueba independiente: tablas CSV/LaTeX, paneles ROC/PR, predicciones por paciente y resumen con SHA-256."""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd

from glioma.evaluation.classification_metrics import METRIC_NAMES, macro_pr_curve, macro_roc_curve
from glioma.evaluation.final_test_plots import MODEL_COLORS, ModelCurves, roc_pr_panel
from glioma.evaluation.final_test_tables import (MAIN_COLUMNS, SUPPLEMENTARY_COLUMNS, hypothesis_table, long_metrics_table,
                                                 performance_table, write_table)
from glioma.models.final_test_run import KEYS, TABLE_LABELS, FrozenContext, TestStatistics
from glioma.utils.atomic_io import write_csv_atomic, write_json_atomic
from glioma.utils.integrity import file_sha256
from glioma.utils.model_io import environment_versions

SUMMARY_NAME = "final_test_summary.json"
PREDICTIONS_NAME = "final_test_patient_predictions.csv"


def plot_labels(ctx: FrozenContext) -> dict[str, str]:
    """Títulos de fila de los paneles, con el número de genes de cada modelo transcriptómico."""
    n = {k: len(m.columns) for k, m in ctx.rna_models.items()}
    return {"rna": f"RNA Stabl ({n['rna']} genes)", "panel1": f"Sub-panel 1 ({n['panel1']} genes)",
            "panel2": f"Sub-panel 2 ({n['panel2']} genes)", "wsi": "WSI ABMIL (H-optimus-0)", "mm": "Multimodal (fusión calibrada)"}


def _interval_text(point: float, interval: tuple[float, float]) -> str:
    """``Puntual (IC 95%: a-b)`` con tres decimales."""
    return f"{point:.3f} (IC 95%: {interval[0]:.3f}-{interval[1]:.3f})"


def _band(samples: np.ndarray, point: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Curva puntual y percentiles 2.5 y 97.5 punto a punto de las curvas de los remuestreos."""
    low, high = np.percentile(samples, [2.5, 97.5], axis=0)
    return point, low, high


def _curves(key: str, label: str, ctx: FrozenContext, probas: Mapping[str, np.ndarray], stats: TestStatistics) -> ModelCurves:
    """Curvas puntuales (muestra original) y banda percentil de un modelo, con los textos de los títulos."""
    boot, point, interval = stats.boot[key], stats.point[key], stats.interval[key]
    return ModelCurves(label, MODEL_COLORS[key], _band(boot.roc, macro_roc_curve(ctx.y, probas[key], stats.fpr_grid)),
                       _band(boot.pr, macro_pr_curve(ctx.y, probas[key], stats.recall_grid)),
                       _interval_text(point["auroc"], interval["auroc"]), _interval_text(point["auprc"], interval["auprc"]))


def write_figures(ctx: FrozenContext, probas: Mapping[str, np.ndarray], stats: TestStatistics, plots_dir: Path) -> list[Path]:
    """Figura 1 (modelos transcriptómicos) y figura 2 (modelos definitivos), en PNG 300 dpi y PDF."""
    labels, prevalence = plot_labels(ctx), float(np.mean([np.mean(ctx.y == k) for k in range(len(ctx.classes))]))
    suffix = f"Test independiente (n = {len(ctx.y)} pacientes), bootstrap estratificado (B = {stats.n_boot})"
    paths = []
    for name, rows, title in (("fig_final_test_rnaseq_baselines_roc_pr", ("rna", "panel1", "panel2"), "Modelos transcriptómicos"),
                              ("fig_final_test_multimodal_vs_unimodal_roc_pr", ("rna", "wsi", "mm"), "Modelos definitivos")):
        models = [_curves(k, labels[k], ctx, probas, stats) for k in rows]
        paths += roc_pr_panel(models, stats.fpr_grid, stats.recall_grid, prevalence, plots_dir / name, f"{title}\n{suffix}")
    return paths


def write_tables(stats: TestStatistics, tables_dir: Path, n_patients: int) -> list[Path]:
    """Las cuatro tablas pedidas (CSV y LaTeX) y la tabla larga numérica con todas las métricas e intervalos."""
    caption_ci = f"Puntual [IC 95\\,\\%] por \\textit{{bootstrap}} estratificado de pacientes (B = {stats.n_boot}, n = {n_patients})."
    paths = write_table(performance_table(KEYS, TABLE_LABELS, stats.point, stats.interval, MAIN_COLUMNS),
                        tables_dir / "final_test_performance_main", f"Rendimiento en el test independiente. {caption_ci}",
                        "tab:final_test_performance_main")
    paths += write_table(performance_table(KEYS, TABLE_LABELS, stats.point, stats.interval, SUPPLEMENTARY_COLUMNS),
                         tables_dir / "final_test_performance_supplementary", f"Métricas adicionales en el test independiente. {caption_ci}",
                         "tab:final_test_performance_supplementary")
    note = ("$\\Delta$AUROC = primer modelo $-$ segundo. Valor $p$ bilateral del \\textit{bootstrap} pareado (mismas réplicas), "
            f"acotado inferiormente a $1/B = {1 / stats.n_boot:.4f}$; ajuste de Benjamini-Hochberg dentro de cada tabla.")
    for block, stem, text in (("rnaseq_baselines", "final_test_hypothesis_rnaseq_baselines", "Contrastes del modelo transcriptómico definitivo frente a los sub-paneles de la literatura"),
                              ("final_models", "final_test_hypothesis_final_models", "Contrastes pareados entre los modelos definitivos")):
        paths += write_table(hypothesis_table(stats.blocks[block]), tables_dir / stem, f"{text} (AUROC Macro OvR).", f"tab:{stem}", note)
    paths.append(write_csv_atomic(long_metrics_table(KEYS, TABLE_LABELS, stats.point, stats.interval, METRIC_NAMES, stats.n_boot),
                                  tables_dir / "final_test_metrics_bootstrap.csv"))
    return paths


def _relative(path: Path, root: Path) -> str:
    """Ruta relativa a ``root`` si es posible."""
    try:
        return str(Path(path).relative_to(root))
    except ValueError:
        return str(path)


def write_summary(path: Path, root: Path, ctx: FrozenContext, stats: TestStatistics, outputs: list[Path], seed: int,
                  efficiency: Optional[Mapping[str, Any]], device: str, ext_cfg: Mapping[str, Any]) -> Path:
    """``final_test_summary.json``: métricas con IC, contrastes, SHA-256 de entradas y salidas, semilla, entorno y tiempos."""
    metrics = {TABLE_LABELS[k]: {m: {"point": stats.point[k][m], "ci95": list(stats.interval[k][m])} for m in METRIC_NAMES} for k in KEYS}
    tests = {name: [{k: v for k, v in r.items() if k not in ("a", "b")} for r in rows] for name, rows in stats.blocks.items()}
    payload = {"task": "07_evaluate_final_models_test", "seed": seed, "n_bootstrap": stats.n_boot, "ci_level": ext_cfg["ci_level"],
               "bootstrap": "estratificado por clase a nivel de paciente; mismas réplicas para todos los modelos",
               "p_value_floor": 1.0 / stats.n_boot, "classes": ctx.classes, "n_patients": len(ctx.patients),
               "class_counts": {c: int((ctx.y == i).sum()) for i, c in enumerate(ctx.classes)}, "n_test_slides": int(len(ctx.slides)),
               "wsi_slides_per_patient": ctx.slides.groupby("patient_id").size().describe().round(3).to_dict(),
               "device": device, "metrics": metrics, "paired_tests_auroc": tests,
               "input_sha256": ctx.input_sha256,
               "output_sha256": {_relative(p, root): file_sha256(p) for p in outputs},
               "efficiency": dict(efficiency or {}), "environment": {**environment_versions(), "platform": platform.platform()},
               "notes": ["El conjunto de prueba independiente se usa una sola vez; no se reajusta ni calibra nada con él.",
                         "Las etiquetas del test solo se pasan a la interfaz de MIL-Lab para calcular la pérdida; ABMIL no las usa al predecir.",
                         "evidence_vector_* = z_m / T_m (CLR dividido por la temperatura congelada de 06c)."]}
    return write_json_atomic(payload, path)
