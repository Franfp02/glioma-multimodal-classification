"""Selección de una muestra de RNA-Seq por paciente, metadatos transcriptómicos y descarga verificada (MD5) de los conteos.

Solo el último paso descarga datos, y únicamente con ``--download``. El flujo es el siguiente.

1. Lectura del manifiesto de GDC de RNA-Seq, del mapeo entre ``file_id``, ``patient_id`` y códigos de barras (muestra y alícuota),
   de ``patient_splits.csv`` y de la configuración.
2. Desempate determinista para conservar una muestra por paciente (tipo de muestra ``01`` antes que ``02``, después mayor
   ``size`` y por último ``file_id``), con escritura de ``rnaseq_manifest_1sample.txt`` (5 columnas).
3. Construcción de ``data/processed/metadatos_transcriptomica.csv`` con la partición, las variables de ``pvca.random_effects`` y las
   variables técnicas. El centro de secuenciación y la placa se obtienen del código de barras de alícuota de
   ``rnaseq_file_map.csv`` (local), de modo que el *script* no consulta a GDC.
4. Presentación del plan de descarga (archivos verificados, pendientes y tamaño en GB).
5. Con ``--download``, descarga exclusiva de ``counts_files/`` mediante ``gdc-client`` (disponible en el PATH del entorno activo) o,
   con ``--method http``, mediante la API HTTP con reintentos, y verificación del MD5 de cada archivo.

Uso: ``PYTHONHASHSEED=42 python scripts/01_download_rnaseq.py [--dry-run | --download]``. Sin argumentos equivale a ``--dry-run``, que
no descarga nada pero sí escribe el manifiesto filtrado y los metadatos, por ser locales.
"""

from glioma.utils.reproducibility import set_global_seed  # noqa: I001  (primer import científico)

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from glioma.data.gdc_download import (STATUS_OK, GDCDownloader, InsufficientDiskSpaceError, TransferSettings,
                                      expected_path)
from glioma.data.rnaseq_metadata import build_transcriptomic_metadata
from glioma.data.rnaseq_selection import (build_candidates, check_cohort_coverage, read_file_map, read_gdc_manifest,
                                          select_one_sample_per_patient, write_manifest_1sample)
from glioma.utils.config import load_config, resolve_paths
from glioma.utils.efficiency_tracker import track_efficiency
from glioma.utils.logging_utils import setup_logging

ROOT_DIR = Path(__file__).resolve().parents[1]
logger = logging.getLogger("01_download_rnaseq")


def select_and_write_manifest(paths: dict[str, Path], columns: list[str], priority: list[str],
                              splits: pd.DataFrame) -> pd.DataFrame:
    """Pasos 1-2: lee las entradas, aplica el desempate y escribe el manifiesto de 1 muestra por paciente."""
    manifest = read_gdc_manifest(paths["rnaseq_manifest"], columns)
    file_map = read_file_map(paths["rnaseq_file_map"])
    logger.info("Entradas: %d archivos | %d pacientes | %d pacientes en patient_splits.csv", len(manifest),
                file_map["patient_id"].nunique(), len(splits))
    selected = select_one_sample_per_patient(build_candidates(manifest, file_map), priority)
    selected = check_cohort_coverage(selected, splits["patient_id"])
    write_manifest_1sample(selected, columns, paths["rnaseq_manifest_1sample"])
    return selected


def write_metadata(selected: pd.DataFrame, splits: pd.DataFrame, paths: dict[str, Path], root: Path) -> pd.DataFrame:
    """Paso 3: ``metadatos_transcriptomica.csv`` (100 % local; la alícuota viene del mapeo del script 00)."""
    rna_cfg = load_config("rnaseq")
    metadata = build_transcriptomic_metadata(selected, splits, rna_cfg["quality_control_eda"]["pvca"]["random_effects"],
                                             rna_cfg["download"]["metadata"]["variable_aliases"])
    rel_dir = Path(load_config("global")["paths"]["rnaseq_counts_dir"])
    names = dict(zip(selected["id"], selected["filename"]))
    metadata["counts_relpath"] = [str(expected_path(rel_dir, f, names[f])) for f in metadata["file_id"]]
    paths["transcriptomics_metadata_csv"].parent.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(paths["transcriptomics_metadata_csv"], index=False)
    logger.info("Metadatos transcriptómicos: %d filas x %d columnas -> %s", *metadata.shape,
                paths["transcriptomics_metadata_csv"].relative_to(root))
    return metadata


def report_plan(status: pd.DataFrame, method: str) -> None:
    """Resumen del estado local frente al manifiesto (dry-run y cabecera de la descarga)."""
    counts = status["status"].value_counts().to_dict()
    pending = status[status["status"] != STATUS_OK]
    logger.info("PLAN DE DESCARGA | método: %s | archivos: %d (%.2f GB) | estados: %s | pendientes: %d (%.2f GB)",
                method, len(status), status["size"].sum() / 1e9, counts, len(pending), pending["size"].sum() / 1e9)


def run(opts: argparse.Namespace, root: Path = ROOT_DIR, downloader: Optional[GDCDownloader] = None) -> dict[str, Any]:
    """Ejecuta el flujo y devuelve ``{'selected', 'metadata', 'status', 'failed'}`` (``status`` es None en dry-run sin plan)."""
    cfg = load_config("global")
    paths = resolve_paths(root, cfg)
    columns = cfg["tcga_download"]["manifest_columns"]
    splits = pd.read_csv(paths["processed_splits"], dtype={"patient_id": str, "tss_code": str})
    priority = load_config("rnaseq")["download"]["selection"]["sample_type_priority"]

    selected = select_and_write_manifest(paths, columns, priority, splits)
    metadata = write_metadata(selected, splits, paths, root)

    manifest_1 = read_gdc_manifest(paths["rnaseq_manifest_1sample"], columns)  # la descarga solo recibe este manifiesto
    if manifest_1["id"].duplicated().any() or len(manifest_1) != metadata["patient_id"].nunique():
        raise ValueError("El manifiesto filtrado no tiene exactamente 1 archivo por paciente")
    downloader = downloader or GDCDownloader(paths["rnaseq_counts_dir"],
                                            TransferSettings.from_config(opts.method, opts.workers))
    try:
        method = downloader.resolve_method()
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return {"selected": selected, "metadata": metadata, "status": None, "failed": None, "error": True}
    status = downloader.local_status(manifest_1)
    report_plan(status, method)
    if not opts.download:
        logger.info("DRY-RUN: no se ha descargado nada (usa --download para ejecutar la descarga en %s)",
                    paths["rnaseq_counts_dir"].relative_to(root))
        return {"selected": selected, "metadata": metadata, "status": status, "failed": None, "error": False}
    status = downloader.download(paths["rnaseq_manifest_1sample"])
    failed = status[status["status"] != STATUS_OK]
    level = logging.ERROR if len(failed) else logging.INFO
    logger.log(level, "DESCARGA FINALIZADA | verificados MD5: %d/%d | con problemas: %d", len(status) - len(failed),
               len(status), len(failed))
    return {"selected": selected, "metadata": metadata, "status": status, "failed": failed, "error": False}


def build_arg_parser() -> argparse.ArgumentParser:
    """Argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="(por defecto) planifica sin descargar nada")
    mode.add_argument("--download", action="store_true", help="descarga y verifica MD5 en counts_files/")
    parser.add_argument("--method", choices=["gdc-client", "http"], default=None,
                        help="método de descarga (por defecto: download.transfer.method)")
    parser.add_argument("--workers", type=int, default=None, help="descargas simultáneas (por defecto: config)")
    parser.add_argument("--output-root", type=Path, default=ROOT_DIR, help="raíz de datos/logs (pruebas bajo scratch/)")
    return parser


@track_efficiency("01_download_rnaseq", track_gpu=False)  # solo CPU: no abrir CUDA
def main(argv: Optional[list[str]] = None) -> int:
    """Punto de entrada no interactivo. Códigos: 0 correcto, 1 descarga incompleta, 2 entradas o herramienta inválidas."""
    set_global_seed(load_config("global")["reproducibility"]["master_seed"])
    opts = build_arg_parser().parse_args(argv)
    log_path = opts.output_root / load_config("global")["paths"]["rnaseq_download_log"]
    setup_logging(log_path)
    logger.info("Modo: %s | salida: %s", "DESCARGA" if opts.download else "DRY-RUN", opts.output_root)
    try:
        result = run(opts, opts.output_root)
    except (FileNotFoundError, ValueError, InsufficientDiskSpaceError) as exc:
        logger.error("Entradas inválidas o entorno insuficiente: %s", exc)
        return 2
    if result["error"]:
        return 2
    return 1 if result["failed"] is not None and len(result["failed"]) else 0


if __name__ == "__main__":
    sys.exit(main())
