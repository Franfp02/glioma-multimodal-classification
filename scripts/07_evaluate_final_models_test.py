"""Evaluación final e insesgada de los 5 modelos definitivos sobre la cohorte ciega de test independiente (20 %).

Modelos: transcriptómico definitivo (firma de Stabl de 9 genes + regresión logística L2, 06a), subpaneles de la literatura 1 y 2 (06a),
ABMIL con H-optimus-0 (06b) y fusión tardía calibrada ``CalibratedLogOpinionPool`` (06c). Todos se cargan congelados: el test no se
usa para ajustar, calibrar ni elegir nada.

1. **Integridad** (:func:`glioma.models.final_test_run.verify_frozen_inputs`): SHA-256 de ``patient_splits.csv`` frente al valor fijado en
   ``config_global.yaml``, manifiestos de los artefactos, ``patient_id`` idénticos en partición, RNA-Seq y láminas, e intersección vacía
   con los pacientes de desarrollo y de entrenamiento/validación de cada modelo. Sin ``--run`` solo se ejecuta este paso (plan).
2. **Inferencia:** conteos del test proyectados con el preprocesador de 06a (``project_log2_cpm`` + ``apply_zscore``), ABMIL con las
   probabilidades ``softmax`` promediadas por paciente y fusión con ``(alpha*, T_rna*, T_wsi*)`` congelados.
3. **Estadística** (:mod:`glioma.evaluation.bootstrap_inference`): *bootstrap* estratificado por clase (B = 2000, semilla 42, mismos remuestreos
   para todos los modelos), IC 95 % por percentiles, contrastes pareados del AUROC y Benjamini-Hochberg por bloque de comparaciones.
4. **Salidas:** tablas CSV/LaTeX en ``results/tables/``, paneles ROC/PR en ``results/plots/``, predicciones por paciente y resumen con
   SHA-256 en ``results/metrics/``.

El conjunto de prueba independiente solo debe evaluarse UNA vez: si ``results/metrics/final_test_summary.json`` existe, se exige ``--overwrite``.
Con ``--replot`` se regeneran tablas y figuras desde las predicciones guardadas (sin inferencia ni nueva evaluación), tras verificar que
reproducen las métricas del resumen.

Uso: ``PYTHONHASHSEED=42 python scripts/07_evaluate_final_models_test.py [--run [--overwrite] | --replot]``
"""

from glioma.utils.reproducibility import set_global_seed  # noqa: I001  (primer import científico)

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Optional

import torch

from glioma.evaluation.final_test_replot import replot
from glioma.evaluation.final_test_outputs import PREDICTIONS_NAME, SUMMARY_NAME, write_figures, write_summary, write_tables
from glioma.models.final_test_run import compute_statistics, predict_all, prediction_table, verify_frozen_inputs
from glioma.utils.atomic_io import write_csv_atomic
from glioma.utils.cli import run_guarded
from glioma.utils.config import load_config, resolve_paths
from glioma.utils.efficiency_tracker import EfficiencyTracker
from glioma.utils.logging_utils import setup_logging

ROOT_DIR = Path(__file__).resolve().parents[1]
TASK_NAME = "07_evaluate_final_models_test"
logger = logging.getLogger(TASK_NAME)


def build_arg_parser() -> argparse.ArgumentParser:
    """Argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="store_true", help="evalúa el conjunto de prueba independiente (sin esta opción solo se verifica la integridad)")
    parser.add_argument("--replot", action="store_true", help="regenera tablas y figuras desde las predicciones guardadas (no re-evalúa los modelos)")
    parser.add_argument("--overwrite", action="store_true", help="permite repetir la evaluación y sobrescribir los resultados previos")
    parser.add_argument("--data-root", type=Path, default=ROOT_DIR, help="raíz de las entradas (partición, test, modelos y embeddings)")
    parser.add_argument("--output-root", type=Path, default=ROOT_DIR, help="raíz de las salidas (tablas, figuras, métricas y registros)")
    return parser


def execute(opts: argparse.Namespace, cfg_g: dict[str, Any], cfg_w: dict[str, Any]) -> int:
    """Verifica la integridad y, con ``--run``, evalúa los cinco modelos y exporta todos los artefactos."""
    seed, ext_cfg = cfg_g["reproducibility"]["master_seed"], cfg_g["statistical_testing"]["external_test"]
    in_paths, out_paths = resolve_paths(opts.data_root, cfg_g), resolve_paths(opts.output_root, cfg_g)
    summary_path = out_paths["metrics_dir"] / SUMMARY_NAME
    if opts.run and summary_path.exists() and not opts.overwrite:
        raise ValueError(f"{summary_path} ya existe: el conjunto de prueba independiente se evalúa una sola vez; usa --overwrite solo con una decisión explícita")
    checkpoint = in_paths["final_models_dir"] / "abmil_final_model.pt"
    ctx = verify_frozen_inputs(in_paths, cfg_g, cfg_w, checkpoint, in_paths["final_models_dir"] / "multimodal_final_model.json")
    if opts.replot:
        done = replot(ctx, out_paths, ext_cfg, seed, opts.output_root)
        logger.info("Regeneradas %d tablas y figuras desde las predicciones guardadas", len(done))
        return 0
    if not opts.run:
        logger.info("PLAN | integridad correcta. Con --run se evaluarán 5 modelos (B = %d) sobre %d pacientes y se escribirá en %s",
                    ext_cfg["n_bootstraps"], len(ctx.patients), out_paths["tables_dir"].parent)
        return 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with EfficiencyTracker(TASK_NAME, output_dir=out_paths["efficiency_dir"], track_gpu=device.type == "cuda") as tracker:
        probas = predict_all(ctx, in_paths, cfg_w, checkpoint, device, seed)
        stats = compute_statistics(ctx.y, probas, ext_cfg, seed)
        predictions = write_csv_atomic(prediction_table(ctx, probas), out_paths["metrics_dir"] / PREDICTIONS_NAME)
        outputs = [predictions, *write_tables(stats, out_paths["tables_dir"], len(ctx.patients)),
                   *write_figures(ctx, probas, stats, out_paths["plots_dir"])]
    write_summary(summary_path, opts.output_root, ctx, stats, outputs, seed, getattr(tracker, "metrics", None), device.type, ext_cfg)
    logger.info("Evaluación completada: %d archivos; resumen en %s", len(outputs) + 1, summary_path)
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    """Punto de entrada no interactivo. Devuelve 0 si es correcto, 1 si faltan entradas y 2 si son inválidas o la salida ya existe."""
    cfg_g, cfg_w = load_config("global"), load_config("wsi")
    set_global_seed(cfg_g["reproducibility"]["master_seed"])
    opts = build_arg_parser().parse_args(argv)
    setup_logging(resolve_paths(opts.output_root, cfg_g)["final_test_log"])
    return run_guarded(lambda: execute(opts, cfg_g, cfg_w), logger, "Entradas ausentes", "Entrada inválida",
                       invalid_errors=(ValueError, RuntimeError))


if __name__ == "__main__":
    sys.exit(main())
