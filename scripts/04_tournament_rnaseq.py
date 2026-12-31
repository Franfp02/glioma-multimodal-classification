"""Torneo transcriptómico (Stabl, clasificadores y subpaneles de la literatura) sobre la cohorte de desarrollo.

El script ejecuta, de forma reanudable, las 20 particiones pareadas (5 particiones y 4 semillas hijas, a nivel de paciente y
estratificadas por ``Clase_Molecular``) congeladas en ``data/processed/splits/tournament_partitions.json``, que también
emplea el torneo WSI. En cada partición, todo el ajuste se realiza con la partición de entrenamiento y se proyecta sobre la partición de validación
(``filterByExpr``, TMM con la muestra de referencia de entrenamiento, ``log2(CPM_TMM + 1)`` y Z-score). Se ajustan después
las dos variantes de Stabl (Lasso y Adaptive Lasso), tres clasificadores sobre cada firma y los mismos tres sobre cada
subpanel de 4 y 20 genes, con validación cruzada interna de 5 particiones dentro de la partición de entrenamiento.

El análisis (``--run`` al terminar o ``--analyze-only``) reúne en una sola etapa las métricas macro-OvR, el tamaño de la firma, la
estabilidad de Jaccard, la estabilidad insesgada de Nogueira con su contraste, los contrastes de Friedman y Wilcoxon con
corrección de Benjamini-Hochberg, las figuras y el registro de reproducibilidad. El script no designa ningún modelo ganador.

Solo se lee ``counts_train_eda_clean.parquet``, de modo que el conjunto de prueba independiente no se abre en ningún momento. Sin argumentos se
muestra únicamente el plan de ejecución. El tipo de variables artificiales de Stabl se lee de
``stabl.common_params.artificial_type`` en ``config_rnaseq.yaml`` y puede anularse con ``--artificial-type``. Las salidas
(*checkpoints*, registro, tablas, figuras, resúmenes y eficiencia) del tipo ``random_permutation`` no llevan sufijo y las de
cualquier otro tipo reciben ``_<tipo>`` (por ejemplo ``_knockoff``), de modo que los resultados de cada tipo no se leen ni
se sobrescriben entre sí.

Uso: ``PYTHONHASHSEED=42 python scripts/04_tournament_rnaseq.py [--run] [--partitions 0 1 ...] [--analyze-only]
[--artificial-type {random_permutation,knockoff}] [--nogueira-d N]``
"""

from glioma.utils.reproducibility import set_global_seed  # noqa: I001  (primer import científico)

import argparse
import copy
import json
import logging
import sys
from pathlib import Path
from typing import Any, Optional

from glioma.data.development import development_patients
from glioma.data.partitions import load_or_create_partitions
from glioma.data.rnaseq_fold import load_tournament_data
from glioma.evaluation.tournament_report import run_report
from glioma.models.rnaseq_tournament import TournamentContext, _pending, run_partition
from glioma.utils.atomic_io import write_json_atomic
from glioma.utils.cli import add_output_root, run_guarded
from glioma.utils.config import load_config, resolve_paths
from glioma.utils.efficiency_tracker import EfficiencyTracker
from glioma.utils.logging_utils import setup_logging

ROOT_DIR = Path(__file__).resolve().parents[1]
TASK_NAME = "04_tournament_rnaseq"
ARTIFICIAL_TYPES = ("random_permutation", "knockoff")
UNSUFFIXED_ARTIFICIAL_TYPE = "random_permutation"  # sus salidas no llevan sufijo
logger = logging.getLogger(TASK_NAME)


def suffix_for(artificial_type: str) -> str:
    """Sufijo que aísla las salidas, vacío con ``random_permutation`` y ``_<tipo>`` con otro tipo de variables artificiales."""
    return "" if artificial_type == UNSUFFIXED_ARTIFICIAL_TYPE else f"_{artificial_type}"


def run_suffix(cfg: dict[str, Any]) -> str:
    """Sufijo de las salidas según el ``artificial_type`` efectivo de la configuración."""
    return suffix_for(cfg["stabl"]["common_params"]["artificial_type"])


def check_run_signature(out_dir: Path, cfg: dict[str, Any]) -> None:
    """Fija o valida en ``run_config.json`` el tipo de variable artificial y el número de *bootstraps* de un directorio de *checkpoints*.

    Evita reanudar un torneo con una configuración distinta de la que generó los *checkpoints* ya guardados.

    Raises:
        ValueError: Si el directorio contiene resultados generados con otra configuración.
    """
    common = cfg["stabl"]["common_params"]
    signature = {"artificial_type": common["artificial_type"], "n_bootstraps": int(common["n_bootstraps"])}
    path = out_dir / "run_config.json"
    if not path.exists():
        write_json_atomic(signature, path)
        return
    stored = json.loads(path.read_text(encoding="utf-8"))
    if stored != signature:
        raise ValueError(f"{out_dir} se generó con {stored} y ahora se pide {signature}; usa otro directorio")


def build_context(root: Path, cfg_g: dict[str, Any], cfg: dict[str, Any], opts: argparse.Namespace) -> TournamentContext:
    """Congela las particiones, carga únicamente la cohorte de desarrollo y construye el contexto con las opciones de línea de comandos."""
    paths = resolve_paths(root, cfg_g)
    repro, target = cfg_g["reproducibility"], cfg_g["project"]["target_variable"]
    manifest = load_or_create_partitions(paths["tournament_partitions"], development_patients(paths, target), target,
                                         repro["master_seed"], repro["n_tournament_seeds"], repro["n_folds"])
    data = load_tournament_data(paths, cfg["rnaseq_tournament"]["input_counts"])
    cfg = copy.deepcopy(cfg)
    if opts.n_bootstraps is not None:
        cfg["stabl"]["common_params"]["n_bootstraps"] = opts.n_bootstraps
    if opts.artificial_type is not None:
        cfg["stabl"]["common_params"]["artificial_type"] = opts.artificial_type
    panels = {key: list(value["genes"]) for key, value in cfg["literature_subpanels"].items()}
    out_dir = paths["rnaseq_tournament_dir"]
    out_dir = out_dir.with_name(out_dir.name + run_suffix(cfg))
    return TournamentContext(data, manifest, list(cfg_g["project"]["classes"]), cfg, out_dir, panels, opts.stabl_jobs)


def analyze(ctx: TournamentContext, root: Path, cfg_g: dict[str, Any], nogueira_d: Optional[int] = None) -> dict[str, Any]:
    """Genera tablas, contrastes, estabilidad de Nogueira, figuras y registro de reproducibilidad con las 20 particiones completas."""
    paths = resolve_paths(root, cfg_g)
    return run_report(ctx.out_dir, ctx.cfg, cfg_g, paths["tables_dir"], paths["plots_dir"], paths["metrics_dir"], ctx.data.symbols,
                      ctx.panels, prefix=f"rnaseq_tournament{run_suffix(ctx.cfg)}", manifest=ctx.manifest, nogueira_d=nogueira_d)


def print_plan(ctx: TournamentContext, selected: list[int]) -> None:
    """Muestra el plan de ejecución, con el tamaño de cada partición, su estado y el presupuesto de remuestreo de Stabl."""
    common = ctx.cfg["stabl"]["common_params"]
    logger.info("PLAN | %d genes x %d pacientes de desarrollo | n_bootstraps=%d | ruido=%s | Stabl n_jobs=%s", *ctx.data.counts.shape,
                common["n_bootstraps"], common["artificial_type"], common.get("n_jobs"))
    for pid in selected:
        part = ctx.manifest["partitions"][pid]
        logger.info("  p%02d | repetición %d, partición %d, semilla %d | train %d, test %d | %s", pid, part["repeat"], part["fold"],
                    part["seed"], len(part["train_patients"]), len(part["test_patients"]),
                    "PENDIENTE" if _pending(ctx, pid) else "completa")
    logger.info("Con --run se ejecutan las particiones pendientes y con --analyze-only solo se agregan los resultados existentes.")


def build_arg_parser() -> argparse.ArgumentParser:
    """Argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="store_true", help="ejecuta las particiones pendientes y después el análisis")
    parser.add_argument("--analyze-only", action="store_true", help="solo análisis, tablas y figuras (requiere las 20 particiones)")
    parser.add_argument("--partitions", type=int, nargs="*", default=None, help="subconjunto de particiones 0-19 (por defecto todas)")
    parser.add_argument("--n-bootstraps", type=int, default=None, help="anula stabl.common_params.n_bootstraps (solo pruebas)")
    parser.add_argument("--stabl-jobs", type=int, default=None, help="anula stabl.common_params.n_jobs")
    parser.add_argument("--artificial-type", choices=ARTIFICIAL_TYPES, default=None,
                        help="tipo de variables artificiales de Stabl (por defecto, el de config_rnaseq.yaml); las salidas distintas de "
                             "random_permutation llevan el sufijo _<tipo> y no se tocan las de otros tipos")
    parser.add_argument("--nogueira-d", type=int, default=None,
                        help="universo génico d de la estabilidad de Nogueira (por defecto, mediana de genes tras filterByExpr)")
    add_output_root(parser, ROOT_DIR)
    return parser


def execute(opts: argparse.Namespace, cfg_g: dict[str, Any], cfg: dict[str, Any]) -> int:
    """Muestra el plan, ejecuta el torneo o solo el análisis, según las opciones."""
    ctx = build_context(opts.output_root, cfg_g, cfg, opts)
    selected = opts.partitions if opts.partitions is not None else list(range(len(ctx.manifest["partitions"])))
    if opts.analyze_only:
        analyze(ctx, opts.output_root, cfg_g, opts.nogueira_d)
        return 0
    if not opts.run:
        print_plan(ctx, selected)
        return 0
    if run_suffix(ctx.cfg):
        ctx.out_dir.mkdir(parents=True, exist_ok=True)
        check_run_signature(ctx.out_dir, ctx.cfg)
    for pid in selected:
        run_partition(ctx, pid)
    if opts.partitions is None:
        analyze(ctx, opts.output_root, cfg_g, opts.nogueira_d)
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    """Punto de entrada no interactivo. Devuelve 0 si es correcto, 1 si el torneo está incompleto y 2 si las entradas no son válidas."""
    cfg_g, cfg = load_config("global"), load_config("rnaseq")
    set_global_seed(cfg_g["reproducibility"]["master_seed"])
    opts = build_arg_parser().parse_args(argv)
    suffix = suffix_for(opts.artificial_type or cfg["stabl"]["common_params"]["artificial_type"])
    log_path = opts.output_root / cfg_g["paths"]["rnaseq_tournament_log"]
    setup_logging(log_path.with_name(f"{log_path.stem}{suffix}{log_path.suffix}"))
    task = f"{TASK_NAME}_analysis{suffix}" if opts.analyze_only else f"{TASK_NAME}{suffix}"
    with EfficiencyTracker(task, track_gpu=False):
        return run_guarded(lambda: execute(opts, cfg_g, cfg), logger, "Torneo incompleto o entradas ausentes")


if __name__ == "__main__":
    sys.exit(main())
