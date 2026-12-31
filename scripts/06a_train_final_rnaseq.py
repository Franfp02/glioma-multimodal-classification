"""Modelos transcriptómicos definitivos entrenados con el 100 % de la cohorte de desarrollo limpia (532 pacientes, sin *outliers* ni láminas corruptas).

El flujo, implementado en :mod:`glioma.data.final_cohort` y :mod:`glioma.models.final_rnaseq_run`, consta de los pasos siguientes.

1. Cohorte limpia completa (``load_final_cohort``). No hay reparto de validación: la firma de Stabl, el modelo de la firma y los
   dos subpaneles de la literatura se entrenan con los mismos pacientes, lo que garantiza una comparación limpia entre todas las
   aproximaciones transcriptómicas. El reparto 85/15 solo lo usa 06b.
2. Preprocesamiento de los 532 pacientes con :mod:`glioma.data.rnaseq_preproc` (``filterByExpr``, TMM, ``log2(CPM_TMM + 1)`` y
   Z-score por gen con la media y la desviación de los 532), con guardado del estado (``rna_preprocessor.npz`` y ``.json``) para
   proyectar el conjunto de prueba independiente con exactamente estos parámetros.
3. Stabl con la variante y el tipo de variable artificial de ``config_rnaseq.yaml`` (sección ``final_models.signature``: ``adaptive_lasso`` con ``knockoff``)
   sobre los 532 pacientes, lo que produce la firma definitiva (genes, frecuencias de estabilidad y coeficientes) en
   ``results/tables/final_rnaseq_signature.csv``.
4. Clasificador definitivo (regresión logística L2) sobre la firma y sobre los dos subpaneles de la literatura
   (``final_models.classifiers``), con la rejilla y la validación cruzada interna de 5 particiones del torneo, sobre los 532 pacientes.
5. Guardado de modelos (``joblib`` o JSON de XGBoost), preprocesador, instantánea de Stabl (``stabl_diagnostics.npz``),
   ``manifest.json`` (SHA-256 y versiones) y metadatos, con verificación de que cada modelo guardado reproduce sus predicciones.
6. Diagnósticos de la firma (panel 2x2 ``final_rnaseq_diagnostic_panel``, mapa de coeficientes ``final_rnaseq_coefficients`` y tabla
   estadística ``final_rnaseq_biological_table.{csv,tex}``) en ``results/plots`` y ``results/tables``. La opción
   ``--diagnostics-only`` los regenera desde los modelos guardados sin reentrenar.

Solo se lee ``counts_train_eda_clean.parquet`` (``load_tournament_data`` se detiene si hay pacientes fuera de ``train``), de modo que
el conjunto de prueba independiente no se abre. Sin argumentos se muestra el plan y con ``--run`` se entrena. Las opciones ``--data-root`` (entradas) y
``--output-root`` (salidas) permiten pruebas bajo ``scratch/`` sin tocar los modelos definitivos.

Uso: ``PYTHONHASHSEED=42 python scripts/06a_train_final_rnaseq.py [--run | --diagnostics-only] [--n-bootstraps N] [--overwrite]``
"""

from glioma.utils.reproducibility import set_global_seed  # noqa: I001  (primer import científico)

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

from glioma.data.final_cohort import load_final_cohort
from glioma.models.final_rnaseq_run import print_plan, regenerate_diagnostics, train_and_save
from glioma.utils.cli import run_guarded
from glioma.utils.config import load_config, resolve_paths
from glioma.utils.efficiency_tracker import EfficiencyTracker
from glioma.utils.logging_utils import setup_logging

ROOT_DIR = Path(__file__).resolve().parents[1]
TASK_NAME = "06a_train_final_rnaseq"
logger = logging.getLogger(TASK_NAME)


def build_arg_parser() -> argparse.ArgumentParser:
    """Argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="store_true", help="entrena y guarda los modelos (sin esta opción solo se muestra el plan)")
    parser.add_argument("--diagnostics-only", action="store_true",
                        help="regenera figuras y tablas diagnósticas desde los modelos ya guardados (sin reentrenar Stabl)")
    parser.add_argument("--n-bootstraps", type=int, default=None, help="anula final_models.signature.n_bootstraps (solo pruebas)")
    parser.add_argument("--stabl-jobs", type=int, default=None, help="anula stabl.common_params.n_jobs")
    parser.add_argument("--grid-jobs", type=int, default=None, help="anula final_models.grid_n_jobs")
    parser.add_argument("--overwrite", action="store_true", help="permite sobrescribir modelos definitivos ya guardados")
    parser.add_argument("--data-root", type=Path, default=ROOT_DIR, help="raíz de las entradas (datos procesados y particiones)")
    parser.add_argument("--output-root", type=Path, default=ROOT_DIR, help="raíz de las salidas (modelos, tablas, métricas y registros)")
    return parser


def execute(opts: argparse.Namespace, cfg_g: dict, cfg: dict, cfg_w: dict) -> int:
    """Ejecuta el plan, el ajuste definitivo o la regeneración de diagnósticos según las opciones."""
    seed = cfg_g["reproducibility"]["master_seed"]
    in_paths, out_paths = resolve_paths(opts.data_root, cfg_g), resolve_paths(opts.output_root, cfg_g)
    model_dir = out_paths["final_models_dir"] / "rnaseq"
    if opts.run and opts.diagnostics_only:
        raise ValueError("--run y --diagnostics-only son excluyentes")
    cohort = load_final_cohort(in_paths, cfg_g, cfg_w, cfg["final_models"]["input_counts"])
    fit, classes = cohort.rna, cohort.classes                      # 100 % de la cohorte de desarrollo limpia
    if opts.diagnostics_only:
        with EfficiencyTracker(TASK_NAME + "_diagnostics", output_dir=out_paths["efficiency_dir"], track_gpu=False):
            regenerate_diagnostics(fit, cfg, classes, in_paths, out_paths, model_dir, seed)
        return 0
    if not opts.run:
        print_plan(fit, cfg, classes, model_dir, out_paths)
        return 0
    if (model_dir / "manifest.json").exists() and not opts.overwrite:
        raise ValueError(f"{model_dir} ya contiene modelos definitivos; usa --overwrite para sustituirlos")
    with EfficiencyTracker(TASK_NAME, output_dir=out_paths["efficiency_dir"], track_gpu=False):
        train_and_save(TASK_NAME, fit, cfg, classes, opts, in_paths, out_paths, model_dir, seed)
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    """Punto de entrada no interactivo. Devuelve 0 si es correcto, 1 si faltan entradas y 2 si son inválidas o la salida ya existe."""
    cfg_g, cfg, cfg_w = load_config("global"), load_config("rnaseq"), load_config("wsi")
    set_global_seed(cfg_g["reproducibility"]["master_seed"])
    opts = build_arg_parser().parse_args(argv)
    setup_logging(resolve_paths(opts.output_root, cfg_g)["final_rnaseq_log"])
    return run_guarded(lambda: execute(opts, cfg_g, cfg, cfg_w), logger, "Entradas ausentes", "Entrada inválida",
                       invalid_errors=(ValueError, RuntimeError))


if __name__ == "__main__":
    sys.exit(main())
