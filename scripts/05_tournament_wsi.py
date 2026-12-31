"""Torneo histopatológico MIL (ABMIL, CLAM-SB, CLAM-MB y DTFD-MIL) sobre *embeddings* H-optimus-0 con ``split == 'train'``.

1. Carga, sin regenerarlas, de las 20 particiones pareadas de ``data/processed/splits/tournament_partitions.json`` (las mismas
   del torneo transcriptómico).
2. Reserva en cada partición de entrenamiento del 15 % de los pacientes (estratificado por ``Clase_Molecular``) para la parada temprana, con
   congelación de los identificadores en ``data/processed/splits/mil_validation_splits.json`` (reutilizable).
3. Entrenamiento de cada agregador por lámina (una WSI por paso, ``AdamW``, paciencia de 15 épocas, máximo de 100 épocas y muestreo
   ponderado si hay desbalance) con los ``.npy`` ``float16`` de ``data/wsi_cache/h_optimus_0_features`` (``np.load(mmap_mode='r')``).
4. Evaluación en la partición de validación promediando las probabilidades de las láminas de cada paciente. Las métricas, los contrastes de
   Friedman y Wilcoxon con Benjamini-Hochberg sobre el AUROC y las figuras (panel ROC y PR de 4 por 2 y diagramas de caja) se
   calculan sobre esas probabilidades por paciente. El script no designa ningún agregador ganador y escribe además el
   registro de reproducibilidad ``wsi_tournament_provenance.json``.

El conjunto de prueba independiente (``split == 'test'``) no se abre. El proceso es reanudable por agregador y partición. Sin argumentos se ejecuta
``--dry-run``, que muestra el plan.

Uso: ``PYTHONHASHSEED=42 python scripts/05_tournament_wsi.py [--run] [--partitions 0 1 ...] [--aggregators abmil ...] [--analyze-only]``
"""

from glioma.utils.reproducibility import set_global_seed  # noqa: I001  (primer import científico)

import argparse
import copy
import logging
import sys
from pathlib import Path
from typing import Any, Optional

import torch

from glioma.data.mil_validation import load_or_create_validation_splits
from glioma.data.partitions import load_or_create_partitions
from glioma.data.wsi_bags import balance_report, build_slide_table
from glioma.evaluation.mil_report import run_report
from glioma.models.mil_factory import AGGREGATORS, DISPLAY_NAMES, build_aggregator
from glioma.models.mil_tournament import MilContext, partition_tables, pending, run_partition
from glioma.utils.config import load_config, resolve_paths
from glioma.utils.count_parameters import count_parameters
from glioma.utils.efficiency_tracker import EfficiencyTracker
from glioma.utils.logging_utils import setup_logging
from glioma.utils.cli import add_output_root, run_guarded
from glioma.data.development import development_patients

ROOT_DIR = Path(__file__).resolve().parents[1]
TASK_NAME = "05_tournament_wsi"
logger = logging.getLogger(TASK_NAME)


def build_context(root: Path, cfg_g: dict[str, Any], cfg_w: dict[str, Any], opts: argparse.Namespace) -> MilContext:
    """Carga el manifest congelado, congela las validaciones internas y arma el contexto (con los valores sobrescritos desde la CLI)."""
    paths = resolve_paths(root, cfg_g)
    if not paths["tournament_partitions"].exists():
        raise FileNotFoundError(f"{paths['tournament_partitions']}: ejecuta antes scripts/04_tournament_rnaseq.py (crea las 20 particiones)")
    repro, target, classes = cfg_g["reproducibility"], cfg_g["project"]["target_variable"], list(cfg_g["project"]["classes"])
    train = development_patients(paths, target)
    manifest = load_or_create_partitions(paths["tournament_partitions"], train, target, repro["master_seed"],
                                         repro["n_tournament_seeds"], repro["n_folds"])
    label_ids = train.set_index("patient_id")[target].map({c: i for i, c in enumerate(classes)})
    slides = build_slide_table(paths["wsi_patch_counts"], paths["wsi_features_cache"], label_ids, train["patient_id"].tolist(),
                               cfg_w["feature_extraction"]["embedding_dim"])
    val_splits = load_or_create_validation_splits(paths["wsi_validation_splits"], manifest, train.set_index("patient_id")[target].to_dict(),
                                                  cfg_g["splits"]["early_stopping_val_ratio"], repro["master_seed"],
                                                  slides["patient_id"].unique().tolist())
    cfg_w = copy.deepcopy(cfg_w)
    if opts.max_epochs is not None:
        cfg_w["training"]["early_stopping"]["max_epochs"] = opts.max_epochs
    if opts.num_workers is not None:
        cfg_w["dataloader"]["num_workers"] = opts.num_workers
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return MilContext(slides, manifest, val_splits, classes, cfg_w, paths["wsi_tournament_dir"], device,
                      tuple(opts.aggregators or cfg_w["mil_tournament"]["aggregator_order"]))


def print_plan(ctx: MilContext, selected: list[int]) -> None:
    """Plan (dry-run): tamaños por partición, decisión de balanceo, pendientes y parámetros de cada agregador."""
    logger.info("PLAN | %d láminas de %d pacientes de train | dispositivo %s | agregadores %s", len(ctx.slides),
                ctx.slides["patient_id"].nunique(), ctx.device, [DISPLAY_NAMES[a] for a in ctx.aggregators])
    for name in AGGREGATORS:
        counts = count_parameters(build_aggregator(name, ctx.wsi_cfg["aggregators"], len(ctx.classes)))
        logger.info("  %-9s parámetros entrenables: %s", DISPLAY_NAMES[name], f"{counts['trainable_parameters']:,}")
    threshold = ctx.wsi_cfg["mil_tournament"]["class_balancing"]["imbalance_ratio_threshold"]
    for pid in selected:
        tables = partition_tables(ctx, pid)
        bal = balance_report(tables["fit"]["label"], len(ctx.classes), threshold)
        logger.info("  p%02d | pacientes fit/val/test %d/%d/%d | láminas %d/%d/%d | razón %.2f (ponderado: %s) | pendientes: %s", pid,
                    *(tables[k]["patient_id"].nunique() for k in ("fit", "val", "test")), *(len(tables[k]) for k in ("fit", "val", "test")),
                    bal["imbalance_ratio"], bal["weighted_sampling"], pending(ctx, pid) or "ninguno")
    logger.info("Añade --run para entrenar (reanudable) o --analyze-only para agregar resultados ya calculados.")


def build_arg_parser() -> argparse.ArgumentParser:
    """Argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="store_true", help="entrena lo pendiente y después analiza (si se piden las 20 particiones)")
    parser.add_argument("--analyze-only", action="store_true", help="solo métricas, estadística y figuras (requiere las 20 completas)")
    parser.add_argument("--partitions", type=int, nargs="*", default=None, help="subconjunto de particiones 0-19 (por defecto todas)")
    parser.add_argument("--aggregators", nargs="*", choices=AGGREGATORS, default=None, help="subconjunto de agregadores")
    parser.add_argument("--max-epochs", type=int, default=None, help="anula training.early_stopping.max_epochs (solo pruebas)")
    parser.add_argument("--num-workers", type=int, default=None, help="anula dataloader.num_workers")
    add_output_root(parser, ROOT_DIR)
    return parser


def execute(opts: argparse.Namespace, cfg_g: dict[str, Any], cfg_w: dict[str, Any]) -> int:
    """Plan, entrenamiento o análisis según las opciones; las excepciones esperadas las traduce ``run_guarded``."""
    ctx = build_context(opts.output_root, cfg_g, cfg_w, opts)
    selected = opts.partitions if opts.partitions is not None else list(range(len(ctx.manifest["partitions"])))
    paths = resolve_paths(opts.output_root, cfg_g)

    def analyze() -> None:
        run_report(ctx.out_dir, ctx.wsi_cfg, cfg_g, paths["tables_dir"], paths["plots_dir"], paths["metrics_dir"], ctx.manifest,
                   paths["wsi_validation_splits"])

    if opts.analyze_only:
        analyze()
        return 0
    if not opts.run:
        print_plan(ctx, selected)
        return 0
    for pid in selected:
        run_partition(ctx, pid, opts.aggregators)
    if opts.partitions is None and opts.aggregators is None:
        analyze()
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    """Punto de entrada no interactivo. Devuelve 0 si es correcto, 1 si el torneo está incompleto y 2 si las entradas no son válidas."""
    cfg_g, cfg_w = load_config("global"), load_config("wsi")
    set_global_seed(cfg_g["reproducibility"]["master_seed"])
    opts = build_arg_parser().parse_args(argv)
    setup_logging(opts.output_root / cfg_g["paths"]["wsi_tournament_log"])
    task = f"{TASK_NAME}_analysis" if opts.analyze_only else TASK_NAME
    with EfficiencyTracker(task, track_gpu=False):  # la VRAM se registra por modelo (EfficiencyTracker en cada ajuste)
        return run_guarded(lambda: execute(opts, cfg_g, cfg_w), logger, "Torneo incompleto o entradas ausentes")


if __name__ == "__main__":
    sys.exit(main())
