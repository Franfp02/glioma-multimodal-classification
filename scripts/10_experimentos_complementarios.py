"""Experimentos complementarios: cuatro análisis con los artefactos ya guardados del proyecto.

1. PVCA: agregación sobre las k primeras componentes principales, ANOVA de PC1 frente a la clase molecular y descomposición del residual.
2. Rendimiento restringido a TCGA-LGG (20 subdivisiones entrenamiento-validación y conjunto de prueba independiente).
3. Contrastes t corregidos de Nadeau y Bengio con corrección de Benjamini-Hochberg en los torneos transcriptómico y MIL.
4. Líneas base rápidas: (a) 4 variables cromosómicas de RNA-Seq y (b) *mean pooling* de las representaciones de las láminas con regresión logística.

No reentrena Stabl ni redes MIL. Escribe ``results/experimentos_complementarios.md`` y las tablas
``results/tables/experimentos_complementarios_*.csv``. El conjunto de prueba independiente solo se usa a posteriori y de forma exploratoria,
tras verificar la suma de verificación SHA-256 de la partición.

Uso: ``PYTHONHASHSEED=42 python scripts/10_experimentos_complementarios.py [--only 1,2,3,4a,4b] [--n-boot 2000]``
"""

from glioma.utils.reproducibility import set_global_seed  # noqa: I001  (primer import científico)

import argparse
import importlib
import logging
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

from glioma.evaluation.experimentos_complementarios.common import ExperimentContext, build_context
from glioma.evaluation.experimentos_complementarios.report import TITLES, assemble
from glioma.utils.cli import run_guarded
from glioma.utils.config import load_config, resolve_paths
from glioma.utils.efficiency_tracker import EfficiencyTracker
from glioma.utils.logging_utils import setup_logging

ROOT_DIR = Path(__file__).resolve().parents[1]
TASK_NAME = "10_experimentos_complementarios"
PACKAGE = "glioma.evaluation.experimentos_complementarios"
LOG_PATH = ROOT_DIR / "logs" / "execution_logs" / f"{TASK_NAME}.log"
REPORT_NAME = "experimentos_complementarios.md"
logger = logging.getLogger(TASK_NAME)


def build_arg_parser() -> argparse.ArgumentParser:
    """Argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", default="", help="lista separada por comas de experimentos a ejecutar (por defecto todos)")
    parser.add_argument("--n-boot", type=int, default=2000, help="réplicas bootstrap del experimento 2")
    parser.add_argument("--output-root", type=Path, default=ROOT_DIR, help="raíz del informe (por defecto la del proyecto)")
    return parser


def experiments(n_boot: int) -> dict[str, Callable[[ExperimentContext], dict[str, Any]]]:
    """Función ``run(ctx)`` de cada experimento, importada de forma perezosa (el import de R solo ocurre si hace falta)."""
    def load(module: str, **kwargs: Any) -> Callable[[ExperimentContext], dict[str, Any]]:
        return lambda ctx: importlib.import_module(f"{PACKAGE}.{module}").run(ctx, **kwargs)
    return {"1": load("pvca_check"), "2": load("lgg_check", n_boot=n_boot), "3": load("nadeau_bengio"),
            "4a": load("chrom_baseline"), "4b": load("wsi_baseline")}


def execute(opts: argparse.Namespace) -> int:
    """Ejecuta los experimentos pedidos, escribe el informe y devuelve 0 si todos terminan sin error."""
    ctx = build_context(ROOT_DIR)
    split_sha = ctx.verify_test_split()
    wanted = [c.strip() for c in opts.only.split(",") if c.strip()] or list(TITLES)
    unknown = sorted(set(wanted) - set(TITLES))
    if unknown:
        raise ValueError(f"Experimentos desconocidos: {unknown}; disponibles: {list(TITLES)}")
    sections: dict[str, str] = {}
    timings: dict[str, float] = {}
    failures: dict[str, str] = {}
    with EfficiencyTracker(TASK_NAME, output_dir=resolve_paths(opts.output_root, load_config("global"))["efficiency_dir"], track_gpu=False):
        for key, func in experiments(opts.n_boot).items():
            if key not in wanted:
                continue
            start = time.perf_counter()
            logger.info("Experimento %s: %s", key, TITLES[key])
            try:
                sections[key] = func(ctx)["markdown"]
            except Exception as exc:  # noqa: BLE001  (se registra y se continúa con el resto; el código de salida refleja el fallo)
                logger.exception("El experimento %s falló", key)
                failures[key] = f"{type(exc).__name__}: {exc}"
            timings[key] = time.perf_counter() - start
            logger.info("Experimento %s terminado en %.0f s", key, timings[key])
    report = opts.output_root / "results" / REPORT_NAME
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(assemble(ctx, split_sha, sections, timings, failures), encoding="utf-8")
    logger.info("Informe escrito en %s (%d ejecutados, %d con error)", report, len(sections), len(failures))
    return 0 if not failures else 2


def main(argv: Optional[list[str]] = None) -> int:
    """Punto de entrada no interactivo. Devuelve 0 si es correcto, 1 si faltan entradas y 2 si algún experimento falla o las entradas son inválidas."""
    cfg_g = load_config("global")
    set_global_seed(cfg_g["reproducibility"]["master_seed"])
    opts = build_arg_parser().parse_args(argv)
    setup_logging(LOG_PATH)
    return run_guarded(lambda: execute(opts), logger, "Entradas ausentes", "Entrada inválida", invalid_errors=(ValueError, RuntimeError))


if __name__ == "__main__":
    sys.exit(main())
