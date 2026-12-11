"""Regeneración de tablas y figuras del test independiente a partir de las predicciones por paciente ya guardadas (sin re-evaluar los modelos).

Solo se usa cuando cambia el texto o el formato de las salidas: no abre los conteos del test, no carga el ABMIL ni ejecuta ninguna
inferencia. Las probabilidades de ``final_test_patient_predictions.csv`` se alinean con los pacientes verificados, el *bootstrap* se repite
con la misma semilla y se exige que las estimaciones puntuales coincidan con las de ``final_test_summary.json`` antes de escribir nada.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from glioma.evaluation.final_test_outputs import PREDICTIONS_NAME, SUMMARY_NAME, write_figures, write_tables
from glioma.models.final_test_run import KEYS, TABLE_LABELS, FrozenContext, TestStatistics, compute_statistics
from glioma.utils.atomic_io import write_json_atomic
from glioma.utils.integrity import file_sha256


def load_saved_probabilities(path: Path, ctx: FrozenContext) -> dict[str, np.ndarray]:
    """Probabilidades ``[pacientes, K]`` de los cinco modelos leídas del CSV de predicciones, alineadas con ``ctx.patients``.

    Raises:
        ValueError: Si los pacientes o las etiquetas del CSV no coinciden con los del contexto verificado.
    """
    table = pd.read_csv(path).set_index("patient_id")
    if set(table.index) != set(ctx.patients):
        raise ValueError("Los pacientes de las predicciones guardadas no coinciden con el test verificado")
    table = table.loc[ctx.patients]
    if not np.array_equal(table["true_class"].map({c: i for i, c in enumerate(ctx.classes)}).to_numpy(), ctx.y):
        raise ValueError("Las etiquetas de las predicciones guardadas no coinciden con el test verificado")
    return {k: table[[f"prob_{k}_{c}" for c in ctx.classes]].to_numpy(dtype=float) for k in KEYS}


def assert_matches_summary(stats: TestStatistics, summary_path: Path, tolerance: float = 1e-9) -> None:
    """Comprueba que las estimaciones puntuales y los IC recalculados coinciden con ``final_test_summary.json``.

    Raises:
        ValueError: Si alguna métrica difiere más de ``tolerance``.
    """
    saved = json.loads(Path(summary_path).read_text(encoding="utf-8"))["metrics"]
    for key in KEYS:
        for metric, entry in saved[TABLE_LABELS[key]].items():
            new = [stats.point[key][metric], *stats.interval[key][metric]]
            if not np.allclose(new, [entry["point"], *entry["ci95"]], rtol=0, atol=tolerance):
                raise ValueError(f"{TABLE_LABELS[key]} / {metric}: las predicciones guardadas no reproducen el resumen ({new} frente a {entry})")


def refresh_summary_hashes(summary_path: Path, root: Path, outputs: list[Path], note: str) -> Path:
    """Actualiza en el resumen el SHA-256 de los archivos regenerados y anota la regeneración en ``notes``."""
    payload = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    for path in outputs:
        payload["output_sha256"][str(Path(path).relative_to(root))] = file_sha256(path)
    payload["notes"] = [*payload["notes"], note]
    return write_json_atomic(payload, summary_path)



def replot(ctx: FrozenContext, out_paths: Mapping[str, Path], ext_cfg: Mapping[str, Any], seed: int, root: Path) -> list[Path]:
    """Regenera tablas y figuras desde las predicciones guardadas, verificando antes que reproducen ``final_test_summary.json``.

    Returns:
        Rutas de las tablas y figuras escritas (las predicciones y las métricas no se modifican; solo cambian los hashes del resumen).
    """
    summary_path = Path(out_paths["metrics_dir"]) / SUMMARY_NAME
    probas = load_saved_probabilities(Path(out_paths["metrics_dir"]) / PREDICTIONS_NAME, ctx)
    stats = compute_statistics(ctx.y, probas, ext_cfg, seed)
    assert_matches_summary(stats, summary_path)
    outputs = [*write_tables(stats, out_paths["tables_dir"], len(ctx.patients)), *write_figures(ctx, probas, stats, out_paths["plots_dir"])]
    refresh_summary_hashes(summary_path, root, outputs, "Tablas y figuras regeneradas desde las predicciones guardadas (sin re-evaluar los modelos) "
                                                         "tras cambiar solo el texto; las métricas coinciden con las originales.")
    return outputs
