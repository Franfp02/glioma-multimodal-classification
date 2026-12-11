"""Agregador histopatológico definitivo (ABMIL) entrenado con el 85 % de la cohorte de desarrollo limpia y parada temprana sobre la pérdida del 15 % de validación.

El flujo, implementado en :mod:`glioma.data.final_cohort`, :mod:`glioma.models.final_wsi` y :mod:`glioma.models.final_wsi_run`, consta de
los pasos siguientes.

1. Cohorte limpia: pacientes de ``split == 'train'`` con RNA-Seq sin *outliers* transcriptómicos y al menos una lámina válida (etapa
   igual o posterior a ``PROCESSED`` y ``.npy`` ``float16`` de *H-optimus-0*, 1536 dimensiones, con cabecera coherente con
   ``wsi_patch_counts.csv``). Las láminas corruptas o sin procesar no entran.
2. Reparto 85/15 (``splits.early_stopping_val_ratio``, estratificado por ``Clase_Molecular`` y a nivel de paciente), congelado en
   ``data/processed/splits/final_validation_split.json`` y exportado a ``final_validation_patients.csv``: el 85 % (452 pacientes)
   entrena y el 15 % (80) solo controla la parada. Solo 06b usa este reparto (06a entrena con el 100 %).
3. Entrenamiento del agregador de ``config_wsi.yaml`` (``final_model.aggregator``) con la receta del torneo: ``AdamW``,
   inicialización Xavier, una lámina por paso, muestreo ponderado si la razón de desbalance supera el umbral de
   ``mil_tournament.class_balancing``, parada temprana IDÉNTICA a la del torneo (``training.early_stopping``: AUROC Macro OvR por paciente, desempate por pérdida, paciencia 15 y
   máximo de 100 épocas) y restauración de los pesos de la mejor época.
4. Guardado de los pesos (``state_dict`` y metadatos primitivos, cargables con ``weights_only=True``) en
   ``results/checkpoints/final_models/abmil_final_model.pt``, con historia de entrenamiento, metadatos y manifiesto (SHA-256), y
   verificación de que el modelo recargado reproduce los logits.

El conjunto de prueba independiente no se abre. Sin argumentos se muestra el plan y no se escribe nada, y con ``--run`` se entrena. Las opciones
``--data-root`` y ``--output-root`` separan entradas y salidas para pruebas bajo ``scratch/``.

Uso: ``PYTHONHASHSEED=42 python scripts/06b_train_final_wsi.py [--run] [--max-epochs N] [--no-progress] [--overwrite]``
"""

from glioma.utils.reproducibility import set_global_seed  # noqa: I001  (primer import científico)

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Optional

import torch

from glioma.data.final_cohort import fit_val_slides, load_final_cohort, shared_split
from glioma.models.final_wsi import train_final_aggregator
from glioma.models.final_wsi_run import describe, save_outputs
from glioma.models.mil_factory import DISPLAY_NAMES, build_aggregator
from glioma.utils.cli import run_guarded
from glioma.utils.config import load_config, resolve_paths
from glioma.utils.count_parameters import count_parameters
from glioma.utils.efficiency_tracker import EfficiencyTracker
from glioma.utils.logging_utils import setup_logging

ROOT_DIR = Path(__file__).resolve().parents[1]
TASK_NAME = "06b_train_final_wsi"
logger = logging.getLogger(TASK_NAME)


def build_arg_parser() -> argparse.ArgumentParser:
    """Argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="store_true", help="entrena y guarda el modelo (sin esta opción solo se muestra el plan)")
    parser.add_argument("--max-epochs", type=int, default=None, help="anula training.early_stopping.max_epochs (solo pruebas)")
    parser.add_argument("--num-workers", type=int, default=None, help="anula dataloader.num_workers")
    parser.add_argument("--no-progress", action="store_true", help="desactiva la barra de progreso (registros de ejecución no interactiva)")
    parser.add_argument("--overwrite", action="store_true", help="permite sobrescribir un modelo definitivo ya guardado")
    parser.add_argument("--data-root", type=Path, default=ROOT_DIR, help="raíz de las entradas (particiones y embeddings)")
    parser.add_argument("--output-root", type=Path, default=ROOT_DIR,
                        help="raíz de las salidas (modelo, reparto de validación, tablas y registros)")
    return parser


def execute(opts: argparse.Namespace, cfg_g: dict[str, Any], cfg_w: dict[str, Any], cfg_r: dict[str, Any]) -> int:
    """Muestra el plan o entrena y guarda el agregador definitivo, según las opciones."""
    seed = cfg_g["reproducibility"]["master_seed"]
    in_paths, out_paths = resolve_paths(opts.data_root, cfg_g), resolve_paths(opts.output_root, cfg_g)
    final = cfg_w["final_model"]
    name, model_dir = final["aggregator"], out_paths["final_models_dir"]
    ckpt = model_dir / f"{name}_final_model.pt"
    if opts.num_workers is not None:
        cfg_w["dataloader"]["num_workers"] = opts.num_workers
    cohort = load_final_cohort(in_paths, cfg_g, cfg_w, cfg_r["final_models"]["input_counts"])
    classes = cohort.classes
    split = shared_split(cohort, out_paths["final_validation_split"], out_paths["final_validation_patients"],
                         cfg_g["splits"]["early_stopping_val_ratio"], seed, create=opts.run)
    fit_slides, val_slides = fit_val_slides(cohort, split)
    threshold = cfg_w["mil_tournament"]["class_balancing"]["imbalance_ratio_threshold"]
    info = {"fit": describe(fit_slides, classes, threshold, "fit", True), "val": describe(val_slides, classes, threshold, "val", False)}
    params = count_parameters(build_aggregator(name, cfg_w["aggregators"], len(classes)))["trainable_parameters"]
    logger.info("%s con %s parámetros | validación interna compartida de %d pacientes | entrenamiento de %d pacientes",
                DISPLAY_NAMES[name], f"{params:,}", len(split["val_patients"]), len(split["fit_patients"]))
    if not opts.run:
        logger.info("Con --run se entrena y se congela %s. Punto de control: %s", out_paths["final_validation_split"], ckpt)
        return 0
    if ckpt.exists() and not opts.overwrite:
        raise ValueError(f"{ckpt} ya existe; usa --overwrite para sustituirlo")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with EfficiencyTracker(TASK_NAME, output_dir=out_paths["efficiency_dir"], track_gpu=device.type == "cuda") as tracker:
        model, result, train_info = train_final_aggregator(name, fit_slides, val_slides, cfg_w, classes, device, seed, opts.max_epochs,
                                                           progress=final["progress_bar"] and not opts.no_progress)
        logger.info("Mejor época %d de %d (pérdida de validación %.4f, AUROC de validación por paciente %.4f)", result.best_epoch,
                    result.stopped_epoch, result.best_val_loss, result.best_val_auroc)
        save_outputs(TASK_NAME, model, result, train_info, info, split, fit_slides, classes, cfg_w, name, seed, device, model_dir,
                     out_paths)
    logger.info("Eficiencia: %.0f s, RAM pico %.0f MB, VRAM pico %.0f MB", tracker.metrics["elapsed_seconds"],
                tracker.metrics["ram_peak_mb"], tracker.metrics["vram_peak_mb"])
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    """Punto de entrada no interactivo. Devuelve 0 si es correcto, 1 si faltan entradas y 2 si son inválidas o la salida ya existe."""
    cfg_g, cfg_w, cfg_r = load_config("global"), load_config("wsi"), load_config("rnaseq")
    set_global_seed(cfg_g["reproducibility"]["master_seed"])
    opts = build_arg_parser().parse_args(argv)
    setup_logging(resolve_paths(opts.output_root, cfg_g)["final_wsi_log"])
    return run_guarded(lambda: execute(opts, cfg_g, cfg_w, cfg_r), logger, "Entradas ausentes", "Entrada inválida",
                       invalid_errors=(ValueError, RuntimeError))


if __name__ == "__main__":
    sys.exit(main())
