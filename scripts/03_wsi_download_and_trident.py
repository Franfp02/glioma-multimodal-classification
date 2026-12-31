"""Procesamiento de WSI por lotes de pacientes, desde la descarga hasta el borrado del ``.svs``, con Trident y H-optimus-0.

Cada lote (``tcga_download.wsi_download_batching.num_batches``, sin repartir nunca un paciente entre lotes) recorre las etapas
siguientes.

1. De ``PENDING`` a ``DOWNLOADED``, con ``glioma.data.gdc_download.GDCDownloader`` (MD5, reanudable y con comprobación de disco).
2. De ``DOWNLOADED`` a ``QC_DONE``, con un análisis exploratorio mediante OpenSlide (legibilidad, MPP, aumento, dimensiones y peso).
3. De ``QC_DONE`` a ``PROCESSED``, con Trident (``--segmenter hest``, 20x, parches de 224 px y ``hoptimus0``) y conversión de ``.h5``
   a ``.npy`` ``float16``, y registro de K_n (parches por lámina).
4. De ``PROCESSED`` a ``TRANSFERRED``. Solo con NAS se copia y verifica (SHA-256) en ``paths.nas_root``; sin NAS únicamente se
   certifica que existe el ``.h5`` local. Los ``.h5`` y ``.npy`` se conservan siempre en local.
5. De ``TRANSFERRED`` a ``CLEANED``, con borrado del ``.svs`` únicamente tras reverificar los ``.npy`` y ``.h5`` locales y, con NAS,
   los destinos.

El NAS es opcional y está desactivado por defecto (``pipeline.nas.enabled`` en ``config_wsi.yaml``). Sin él, los ``.svs`` se borran
sin copia y los *embeddings* locales son la única copia. La opción ``--nas`` (o ``--nas-root RUTA``) lo activa en una ejecución y
``--no-nas`` lo desactiva aunque la configuración lo active. Si se activa más tarde, ``--sync-nas`` vuelca al NAS lo ya procesado,
de forma idempotente y sin cambiar el estado ni borrar nada.

Una lámina fallida no detiene el lote. Se registra en ``results/tables/wsi_failed_slides.csv`` y el lote no llega a ``CLEANED``. El
estado (``data/processed/wsi/pipeline_state.json``) permite reanudar con la misma orden.

Sin argumentos se ejecuta ``--dry-run``, que genera el plan de lotes y muestra el estado sin descargar ni borrar nada.

Uso::

    PYTHONHASHSEED=42 python scripts/03_wsi_download_and_trident.py [--dry-run | --preflight | --run | --sync-nas]
        [--batches 1 2] [--until {DOWNLOADED,QC_DONE,PROCESSED,TRANSFERRED,CLEANED}] [--method {gdc-client,http}]
        [--nas | --no-nas] [--nas-root RUTA] [--output-root RUTA]

Códigos de salida: 0 si es correcto, 1 si hay láminas fallidas (véase el informe) y 2 si las entradas o el entorno son inválidos
(disco, NAS o bloqueo).
"""

from glioma.utils.reproducibility import set_global_seed  # noqa: I001  (primer import científico)

import argparse
import errno
import logging
import sys
from pathlib import Path
from typing import Any, Optional

from glioma.data.gdc_download import (GDCClientNotFoundError, GDCDownloader, InsufficientDiskSpaceError,
                                      TransferSettings)
from glioma.data.wsi_batches import WSIBatch, batching_settings, build_wsi_batch_plan
from glioma.data.wsi_state import (STAGES, PipelineLock, PipelineLockedError, PipelineState, StatePlanMismatchError)
from glioma.feature_extraction.nas_transfer import NASSettings, NASUnavailableError
from glioma.feature_extraction.trident_runner import Runner, TridentSettings
from glioma.feature_extraction.wsi_pipeline import PipelineContext, run_pipeline
from glioma.feature_extraction.wsi_publish import sync_existing_to_nas
from glioma.feature_extraction.wsi_preflight import Check, run_preflight
from glioma.feature_extraction.wsi_qc import QCSettings
from glioma.utils.config import load_config, resolve_paths
from glioma.utils.efficiency_tracker import track_efficiency
from glioma.utils.logging_utils import setup_logging

ROOT_DIR = Path(__file__).resolve().parents[1]
logger = logging.getLogger("03_wsi_download_and_trident")


def log_checks(checks: list[Check]) -> bool:
    """Registra las comprobaciones previas; devuelve ``True`` si ninguna es ``FAIL``."""
    levels = {"OK": logging.INFO, "WARN": logging.WARNING, "FAIL": logging.ERROR}
    for level, name, message in checks:
        logger.log(levels[level], "PREFLIGHT %-4s %-12s %s", level, name, message)
    return all(level != "FAIL" for level, _, _ in checks)


def log_plan(state: PipelineState, plan: list[WSIBatch], selected: list[int], until: str) -> None:
    """Resumen por lote: pacientes, láminas, GB, etapa actual y fallos vigentes."""
    for batch in plan:
        record = state.batches[batch.name]
        logger.info("PLAN %s%s | pacientes %d | láminas %d | %.1f GB | etapa %s | fallidas %d", batch.name,
                    "" if batch.index in selected else " (omitido)", len(batch.patient_ids), len(batch.manifest),
                    batch.total_bytes / 1e9, record.stage, len(record.failed))
    logger.info("Hasta la etapa: %s", until)


def nas_enabled(opts: argparse.Namespace) -> Optional[bool]:
    """``True`` si se pide el NAS (``--nas``, ``--nas-root`` o ``--sync-nas``), ``False`` con ``--no-nas``, ``None`` = config."""
    if opts.no_nas:
        return False
    return True if (opts.nas or opts.nas_root or opts.sync_nas) else None


def build_context(opts: argparse.Namespace, root: Path, state: PipelineState, downloader: Optional[GDCDownloader],
                  runner: Optional[Runner]) -> PipelineContext:
    """Rutas absolutas bajo ``root`` (``paths.nas_root`` es absoluta) y ajustes de descarga, Trident, NAS y QC."""
    cfg = load_config("global")
    paths = resolve_paths(root, cfg)
    downloader = downloader or GDCDownloader(paths["wsi_slides_dir"], TransferSettings.from_config(
        opts.method, opts.workers, modality="wsi"))
    return PipelineContext(paths=paths, columns=cfg["tcga_download"]["manifest_columns"], state=state,
                           downloader=downloader, trident=TridentSettings.from_config(),  # references/ no depende de root
                           nas=NASSettings.from_config(opts.nas_root, nas_enabled(opts)), qc=QCSettings.from_config(), runner=runner)


def execute(opts: argparse.Namespace, root: Path = ROOT_DIR, downloader: Optional[GDCDownloader] = None,
            runner: Optional[Runner] = None, hf_check: Any = None) -> int:
    """Ejecuta el modo pedido (``dry-run`` | ``preflight`` | ``run`` | ``sync-nas``) y devuelve el código de salida."""
    if opts.no_nas and (opts.nas_root or opts.sync_nas):
        logger.error("--no-nas es incompatible con --nas-root y --sync-nas")
        return 2
    try:
        plan = build_wsi_batch_plan(root)
        paths = resolve_paths(root)
        state = PipelineState.load(paths["wsi_pipeline_state"])
        state.sync_with_plan(plan)
    except (FileNotFoundError, ValueError) as exc:  # incluye StatePlanMismatchError
        logger.error("Entradas o estado inválidos: %s", exc)
        return 2
    selected = opts.batches or [b.index for b in plan]
    if set(selected) - {b.index for b in plan}:
        logger.error("--batches %s fuera de rango (lotes 1..%d)", selected, len(plan))
        return 2
    ctx = build_context(opts, root, state, downloader, runner)
    margin = ctx.downloader.settings.disk_safety_margin
    ok = log_checks(run_preflight(plan, ctx.trident, ctx.nas, ctx.paths["wsi_slides_dir"], ctx.downloader.settings.method,
                                  margin, root, hf_check))
    log_plan(state, plan, selected, opts.until)
    logger.info("NAS: %s", f"ACTIVADO ({ctx.nas.root})" if ctx.nas.enabled else "desactivado (los .svs se borran sin copia)")
    if opts.preflight:
        return 0 if ok else 2
    if not (opts.run or opts.sync_nas):
        logger.info("DRY-RUN: nada descargado ni borrado (usa --run para ejecutar; --preflight solo comprueba el entorno)")
        return 0
    if not ok:
        logger.error("Comprobaciones previas fallidas: corrige los FAIL y repite")
        return 2
    try:
        with PipelineLock(ctx.paths["wsi_pipeline_state"]):
            if opts.sync_nas:
                totals = sync_existing_to_nas(ctx, selected)
                logger.info("SYNC-NAS | %s", totals)
                return 1 if totals["slides_missing"] else 0
            state.save()
            summary = run_pipeline(ctx, selected, opts.until)
    except (InsufficientDiskSpaceError, GDCClientNotFoundError, NASUnavailableError, PipelineLockedError,
            StatePlanMismatchError) as exc:
        logger.error("Ejecución abortada (el estado queda guardado; repite la orden para reanudar): %s", exc)
        return 2
    except OSError as exc:
        if exc.errno != errno.ENOSPC:
            raise
        logger.error("Disco lleno durante la ejecución (el estado queda guardado; libera espacio y repite): %s", exc)
        return 2
    logger.info("RESUMEN | láminas por etapa: %s | fallidas: %d | pacientes sin embeddings: %d",
                summary["slides_by_stage"], summary["n_failed"], len(summary["patients_without_features"]))
    if summary["patients_without_features"]:
        logger.warning("Pacientes SIN ninguna lámina procesada: %s", summary["patients_without_features"])
    return 1 if summary["n_failed"] else 0


def build_arg_parser() -> argparse.ArgumentParser:
    """Argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="(por defecto) plan + estado + comprobaciones; sin efectos")
    mode.add_argument("--preflight", action="store_true", help="solo comprueba el entorno (gdc-client, NAS, HF, disco...)")
    mode.add_argument("--run", action="store_true", help="ejecuta el pipeline (descarga, procesa, [NAS] y limpia)")
    mode.add_argument("--sync-nas", action="store_true", help="vuelca al NAS lo ya procesado (implica --nas; sin borrar)")
    nas = parser.add_mutually_exclusive_group()
    nas.add_argument("--nas", action="store_true", help="activa el NAS en esta ejecución (por defecto: pipeline.nas.enabled)")
    nas.add_argument("--no-nas", action="store_true", help="desactiva el NAS aunque la config lo active")
    parser.add_argument("--batches", type=int, nargs="+", default=None, help="índices de lote (1..N); por defecto todos")
    parser.add_argument("--until", choices=STAGES[1:], default="CLEANED", help="última etapa a ejecutar")
    parser.add_argument("--method", choices=["gdc-client", "http"], default=None, help="método de descarga (config)")
    parser.add_argument("--workers", type=int, default=None, help="descargas simultáneas (config)")
    parser.add_argument("--nas-root", type=Path, default=None, help="raíz del NAS; implica --nas (por defecto GLIOMA_NAS_ROOT o config)")
    parser.add_argument("--output-root", type=Path, default=ROOT_DIR, help="raíz de datos/logs (pruebas bajo scratch/)")
    return parser


@track_efficiency("03_wsi_download_and_trident", track_gpu=False)  # el padre no abre CUDA; Trident es un subproceso
def main(argv: Optional[list[str]] = None) -> int:
    """Punto de entrada no interactivo (el tracker suma la RAM de los procesos hijos, p. ej. Trident)."""
    set_global_seed(load_config("global")["reproducibility"]["master_seed"])
    opts = build_arg_parser().parse_args(argv)
    log_path = opts.output_root / load_config("global")["paths"]["wsi_pipeline_log"]
    setup_logging(log_path)
    mode = "RUN" if opts.run else "SYNC-NAS" if opts.sync_nas else "PREFLIGHT" if opts.preflight else "DRY-RUN"
    logger.info("Modo: %s | lotes: %s | salida: %s | num_batches: %s", mode, opts.batches or "todos", opts.output_root,
                batching_settings()["num_batches"])
    return execute(opts, opts.output_root)


if __name__ == "__main__":
    sys.exit(main())
