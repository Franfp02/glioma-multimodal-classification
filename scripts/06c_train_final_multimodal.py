"""Modelo multimodal definitivo: fusión tardía calibrada (``CalibratedLogOpinionPool``) de los ganadores de los dos torneos.

El flujo, implementado en :mod:`glioma.data.tournament_predictions`, :mod:`glioma.models.multimodal_fusion` y
:mod:`glioma.models.final_multimodal_run`, consta de los pasos siguientes.

1. Lee las predicciones de la partición de validación de los ganadores (transcriptómico ``Stabl_Adaptive_Lasso`` + regresión logística l2, en
   ``results/checkpoints/rnaseq_tournament_knockoff``, e histopatológico ``ABMIL``, en ``results/checkpoints/wsi_tournament``; véase
   ``config_multimodal.yaml``, ``fusion.inputs``). Ordena ambas tablas por ``(partition_id, patient_id)`` y verifica la coincidencia exacta
   de partición, paciente y etiqueta, que cada partición contiene los ``test_patients`` del manifiesto, que ningún paciente se repite
   dentro de una repetición, que los pacientes únicos son los 532 de desarrollo (80 %) y que no hay intersección con el conjunto de prueba independiente (20 %).
2. Validación interna sobre las 4 x 5 = 20 particiones originales, repetición a repetición. Para cada partición se ajustan
   ``(T_rna, T_wsi, alpha)`` con las probabilidades ``out-of-fold`` de la partición de entrenamiento y se evalúan en la partición de validación, junto con los
   ganadores unimodales sobre los mismos pacientes (AUROC, AUPRC, MCC, *Balanced Accuracy*, Brier y ECE, con media y desviación típica,
   y Wilcoxon pareado con Benjamini-Hochberg).
3. Ajuste definitivo ``(T_rna*, T_wsi*, alpha*)`` con las 20 particiones completas (4N filas, cada paciente 4 veces con peso total 1/N).
   Se guardan en ``results/checkpoints/final_models/multimodal_final_model.json`` junto con las métricas de estabilidad y los SHA-256 de los
   archivos de predicciones de entrada.

No entrena redes y el conjunto de prueba independiente (20 %) no se abre: su evaluación es del script ``07``. Sin argumentos se muestra el plan y con ``--run`` se
ejecuta. ``--data-root`` (entradas) y ``--output-root`` (salidas) permiten pruebas bajo ``scratch/``.

Uso: ``PYTHONHASHSEED=42 python scripts/06c_train_final_multimodal.py [--run] [--overwrite]``
"""

from glioma.utils.reproducibility import set_global_seed  # noqa: I001  (primer import científico)

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Optional

from glioma.data.development import read_patient_splits
from glioma.data.tournament_predictions import (align_predictions, development_and_test_patients, input_hashes,
                                                read_winner_predictions)
from glioma.models.final_multimodal_run import MODEL_NAME, evaluate_folds, fit_definitive, paired_tests, save_outputs, summarize
from glioma.utils.cli import run_guarded
from glioma.utils.config import load_config, resolve_paths
from glioma.utils.efficiency_tracker import EfficiencyTracker
from glioma.utils.logging_utils import setup_logging

ROOT_DIR = Path(__file__).resolve().parents[1]
TASK_NAME = "06c_train_final_multimodal"
logger = logging.getLogger(TASK_NAME)


def build_arg_parser() -> argparse.ArgumentParser:
    """Argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="store_true", help="valida y ajusta la fusión (sin esta opción solo se muestra el plan)")
    parser.add_argument("--overwrite", action="store_true", help="permite sobrescribir un modelo multimodal ya guardado")
    parser.add_argument("--data-root", type=Path, default=ROOT_DIR, help="raíz de las entradas (particiones y predicciones de los torneos)")
    parser.add_argument("--output-root", type=Path, default=ROOT_DIR, help="raíz de las salidas (modelo, tablas, figuras y registros)")
    return parser


def execute(opts: argparse.Namespace, cfg_g: dict[str, Any], cfg_m: dict[str, Any]) -> int:
    """Muestra el plan o ejecuta la validación interna y el ajuste definitivo, según las opciones."""
    seed = cfg_g["reproducibility"]["master_seed"]
    in_paths, out_paths = resolve_paths(opts.data_root, cfg_g), resolve_paths(opts.output_root, cfg_g)
    fusion, evaluation = cfg_m["fusion"], cfg_m["evaluation"]
    inputs, classes = fusion["inputs"], list(cfg_g["project"]["classes"])
    rna_dir, wsi_dir = opts.data_root / inputs["rna"]["checkpoint_dir"], opts.data_root / inputs["wsi"]["checkpoint_dir"]
    rna_name, wsi_name = f"{inputs['rna']['group']}__{inputs['rna']['classifier']}", inputs["wsi"]["aggregator"]
    model_dir = out_paths["final_models_dir"]
    if not opts.run:
        logger.info("PLAN | fusión tardía calibrada de %s (%s) y %s (%s), %d particiones (%d repeticiones x %d particiones)", rna_name, rna_dir,
                    wsi_name, wsi_dir, inputs["n_partitions"], inputs["n_repeats"], inputs["n_folds"])
        logger.info("Con --run se verifica la alineación, se validan las 20 particiones y se guardan los parámetros en %s",
                    model_dir / f"{MODEL_NAME}.json")
        return 0
    if (model_dir / f"{MODEL_NAME}.json").exists() and not opts.overwrite:
        raise ValueError(f"{model_dir / (MODEL_NAME + '.json')} ya existe; usa --overwrite para sustituirlo")
    manifest = json.loads(in_paths["tournament_partitions"].read_text(encoding="utf-8"))
    development, test = development_and_test_patients(read_patient_splits(in_paths))
    ids = [int(p["partition_id"]) for p in manifest["partitions"]]
    with EfficiencyTracker(TASK_NAME, output_dir=out_paths["efficiency_dir"], track_gpu=False):
        rna, rna_files = read_winner_predictions(rna_dir, rna_name, ids, classes, "rna")
        wsi, wsi_files = read_winner_predictions(wsi_dir, wsi_name, ids, classes, "wsi")
        table = align_predictions(rna, wsi, manifest["partitions"], development, test, len(classes), inputs["n_repeats"])
        folds, params = evaluate_folds(table, fusion, classes, evaluation["ece_bins"])
        summary, param_summary = summarize(folds, params)
        tests = paired_tests(folds, evaluation["paired_tests"]["alpha"])
        logger.info("Validación interna (%d particiones)\n%s\n%s", len(params), summary.round(4).to_string(index=False),
                    param_summary.round(4).to_string(index=False))
        pool, fit_info = fit_definitive(table, fusion, classes, inputs["n_repeats"])
        save_outputs(TASK_NAME, pool, fit_info, table, folds, params, tests, input_hashes(rna_files, wsi_files, opts.data_root), seed,
                     model_dir, out_paths, evaluation["ece_bins"], {"rna": inputs["rna"], "wsi": inputs["wsi"]})
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    """Punto de entrada no interactivo. Devuelve 0 si es correcto, 1 si faltan entradas y 2 si son inválidas o la salida ya existe."""
    cfg_g, cfg_m = load_config("global"), load_config("multimodal")
    set_global_seed(cfg_g["reproducibility"]["master_seed"])
    opts = build_arg_parser().parse_args(argv)
    setup_logging(resolve_paths(opts.output_root, cfg_g)["final_multimodal_log"])
    return run_guarded(lambda: execute(opts, cfg_g, cfg_m), logger, "Entradas ausentes", "Entrada inválida",
                       invalid_errors=(ValueError, RuntimeError))


if __name__ == "__main__":
    sys.exit(main())
