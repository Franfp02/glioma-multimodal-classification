"""Selecciona de forma objetiva y reproducible los 7 pacientes/láminas del test independiente para las figuras de explicabilidad (post-hoc, informativo).

Grupo 1 (Gold Standard, 1 por clase) y Grupo 2 (2A rescate por RNA-seq, 2B rescate por WSI, 2C frontera, 2D fallo de alta confianza) a partir de
``results/metrics/final_test_patient_predictions.csv`` (script 07) y de la inferencia del ABMIL congelado POR LÁMINA (eval + inference_mode, misma ruta que 07) sobre los
embeddings de referencia (solapamiento 0 %). Sin coincidencia exacta se intenta ``RELAXED_FALLBACK`` (umbrales +-0.10) y, si no, ``NOT_FOUND`` (la ejecución nunca se detiene). Los umbrales se definen en
``config_wsi.yaml -> explainability.candidates``. Salidas en ``results/explainability/``: ``selected_candidates.csv`` y ``selected_candidates_report.json``.

Uso: ``PYTHONHASHSEED=42 python scripts/09f_select_candidates.py [--predictions RUTA.csv]``
"""

from glioma.utils.reproducibility import set_global_seed  # noqa: I001  (primer import científico)

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from glioma.explainability.candidate_report import commands, console_table, report_dict, summary_frame
from glioma.explainability.candidate_rules import build_archetypes, passing_mask, prepare_patients
from glioma.explainability.candidate_selection import select_all
from glioma.explainability.candidate_slides import slide_frame
from glioma.explainability.context import ExplainContext, add_common_args, build_context, load_abmil, resolve_device
from glioma.explainability.slide_scores import slide_probabilities
from glioma.utils.atomic_io import write_csv_atomic, write_json_atomic
from glioma.utils.cli import run_guarded
from glioma.utils.config import load_config
from glioma.utils.efficiency_tracker import EfficiencyTracker
from glioma.utils.logging_utils import setup_logging

ROOT_DIR = Path(__file__).resolve().parents[1]
TASK_NAME = "09f_select_candidates"
CSV_NAME, REPORT_NAME = "selected_candidates.csv", "selected_candidates_report.json"
logger = logging.getLogger(TASK_NAME)


def build_arg_parser() -> argparse.ArgumentParser:
    """Argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--predictions", type=Path, default=None, help="final_test_patient_predictions.csv (por defecto results/metrics/ bajo --data-root)")
    add_common_args(parser, ROOT_DIR)
    return parser


def execute(opts: argparse.Namespace, ctx: ExplainContext) -> int:
    """Lee las predicciones, infiere por lámina a los pacientes candidatos, selecciona y escribe tabla, informe y comandos."""
    cfg_g, cfg_w = load_config("global"), load_config("wsi")
    th = ctx.cfg["candidates"]
    path = opts.predictions or Path(opts.data_root) / "results" / "metrics" / "final_test_patient_predictions.csv"
    device = resolve_device(opts.device)
    model, classes = load_abmil(ctx, device)
    patients = prepare_patients(pd.read_csv(path), classes)
    archetypes = build_archetypes(classes)
    superset = pd.Series(False, index=patients.index)
    for archetype in archetypes:                                                     # pacientes candidatos con el margen máximo (superconjunto de todos los niveles)
        superset |= passing_mask(archetype, patients, float(th["relax_margin"]), th)
    logger.info("%d pacientes de %d son candidatos de algún arquetipo (umbrales relajados incluidos)", int(superset.sum()), len(patients))
    with EfficiencyTracker(TASK_NAME, output_dir=ctx.paths["efficiency_dir"], track_gpu=device.type == "cuda"):
        slides, check = slide_probabilities(ctx.paths, cfg_g, cfg_w, model, classes, patients.loc[superset, "patient_id"].tolist(), device, ctx.seed, patients)
        results = select_all(archetypes, patients, slide_frame(slides, patients, classes), th)
    out_dir = ctx.paths["explainability_results_dir"]
    frame = summary_frame(results)
    meta = {"predictions": str(path), "n_patients": len(patients), "n_candidate_patients": int(superset.sum()), "n_slides_scored": len(slides), "device": device.type,
            "seed": ctx.seed, "thresholds": th, "max_abs_diff_slide_mean_vs_patient_csv": check, "note": "probabilidades por lámina solo informativas (elección de lámina)"}
    files = [write_csv_atomic(frame, out_dir / CSV_NAME), write_json_atomic(report_dict(results, int(th["top_n"]), meta), out_dir / REPORT_NAME)]
    cmd = commands(frame)
    print("\n" + console_table(frame) + "\n")                                         # noqa: T201  (resumen de consola; el script es no interactivo)
    missing = [f"{r.archetype.key}={r.status}" for r in results if r.status != "EXACT_MATCH"]
    print("Sin coincidencia exacta:", missing or "ninguno")                            # noqa: T201
    for phase, lines in cmd.items():
        print(f"\n# {phase}" + "".join(f"\n{line}" for line in lines))               # noqa: T201
    logger.info("Escrito: %s", [str(f) for f in files])
    return 0


def main(argv: Any = None) -> int:
    """Punto de entrada."""
    set_global_seed()
    opts = build_arg_parser().parse_args(argv)
    ctx = build_context(opts.data_root, opts.output_root)
    setup_logging(ctx.paths["explainability_log"])
    return run_guarded(lambda: execute(opts, ctx), logger, "Entradas ausentes (predicciones, embeddings o checkpoint)", "Entradas inválidas")


if __name__ == "__main__":
    sys.exit(main())
