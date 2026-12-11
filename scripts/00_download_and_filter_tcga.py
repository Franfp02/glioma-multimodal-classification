"""Metadatos de TCGA-LGG y TCGA-GBM, selección de la cohorte multimodal, partición a nivel de paciente y manifiestos de GDC.

El script consulta únicamente los *endpoints* ligeros ``/cases`` y ``/files`` de GDC y no descarga datos pesados. Requiere la tabla
suplementaria molecular de Ceccarelli et al. (véase ``tcga_download.molecular_supplement`` en ``configs/config_global.yaml``),
porque GDC no expone el estado completo de IDH ni la codeleción 1p/19q.

Uso: ``PYTHONHASHSEED=42 python scripts/00_download_and_filter_tcga.py [--supplement RUTA]``
"""

from glioma.utils.reproducibility import set_global_seed  # noqa: I001  (primer import científico)

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import pandas as pd

from glioma.data.cohort import (compute_attrition, attrition_summary, filter_multimodal, output_columns,
                                split_train_test)
from glioma.data.tcga_parser import TARGET_COLUMN, TCGAParser
from glioma.evaluation.cohort_flowchart import plot_attrition_flowchart
from glioma.evaluation.cohort_table import export_table1, generate_clinical_table1, table1_to_markdown
from glioma.utils.config import load_config
from glioma.utils.efficiency_tracker import track_efficiency
from glioma.utils.integrity import file_sha256
from glioma.utils.logging_utils import setup_logging

ROOT_DIR = Path(__file__).resolve().parents[1]
logger = logging.getLogger("00_download_and_filter_tcga")


def _out(root: Path, key: str) -> Path:
    """Ruta de salida ``paths.<key>`` (relativa a ``root``), creando su carpeta."""
    path = root / load_config("global")["paths"][key]
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_manifest(manifest: pd.DataFrame, file_map: pd.DataFrame, manifest_path: Path, map_path: Path,
                   columns: list[str]) -> None:
    """Escribe el manifiesto GDC (TSV, EXACTAMENTE 5 columnas) y su mapeo ``file_id``-``patient_id``-``sample_barcode``."""
    if list(manifest.columns) != columns:
        raise ValueError(f"Manifiesto con columnas {list(manifest.columns)}; se esperaba {columns}")
    if not manifest["id"].equals(file_map["file_id"]):
        raise ValueError("Manifiesto y mapeo desalineados")
    manifest.to_csv(manifest_path, sep="\t", index=False)
    file_map.to_csv(map_path, index=False)
    logger.info("%s: %d archivos | %d pacientes | %.1f GB", manifest_path.name, len(manifest),
                file_map["patient_id"].nunique(), manifest["size"].astype("int64").sum() / 1e9)


def run(parser: TCGAParser, root: Path = ROOT_DIR) -> dict[str, pd.DataFrame]:
    """Ejecuta el flujo completo y devuelve ``{'metadata', 'splits', 'attrition'}``."""
    cfg = load_config("global")
    seed = cfg["reproducibility"]["master_seed"]

    # 1. Tabla de metadatos inicial (sin filtrar)
    metadata = parser.build_metadata_table()
    metadata.to_csv(_out(root, "clinical_metadata_csv"), index=False)
    logger.info("Metadatos sin filtrar: %d pacientes -> %s", len(metadata), cfg["paths"]["clinical_metadata_csv"])

    # 2. Criterios evaluados de forma independiente
    counts = compute_attrition(metadata)

    # 3. Filtrado estricto + split macro 80/20 estratificado por Clase_Molecular
    cohort = filter_multimodal(metadata)
    splits = split_train_test(cohort, cfg["splits"], seed)[output_columns()]
    split_counts = splits["split"].value_counts().to_dict()
    summary = attrition_summary(counts, split_counts)

    # 4. Salidas
    splits.to_csv(_out(root, "processed_splits"), index=False)
    ids = splits["patient_id"]
    cols = parser.manifest_columns
    write_manifest(*parser.get_rnaseq_manifest(ids), _out(root, "rnaseq_manifest"), _out(root, "rnaseq_file_map"), cols)
    write_manifest(*parser.get_wsi_candidate_manifest(ids), _out(root, "wsi_manifest"), _out(root, "wsi_file_map"), cols)
    summary.to_csv(_out(root, "attrition_table"), index=False)
    class_counts = {s: splits[splits["split"] == s][TARGET_COLUMN].value_counts().sort_index().to_dict()
                    for s in ("train", "test")}
    plot_attrition_flowchart(counts, metadata["cohort_project"].value_counts().sort_index().to_dict(),
                             class_counts, _out(root, "attrition_plot"))
    _write_provenance(parser, root, seed, counts)
    _print_report(metadata, counts, splits, summary)

    # 5. Tabla 1 (caracterización clínica y molecular de la cohorte final, por Clase_Molecular)
    table1, table1_latex = generate_clinical_table1(splits)
    export_table1(table1, table1_latex, table1_to_markdown(table1), _out(root, "table1_tex"),
                  _out(root, "table1_csv"), _out(root, "table1_md"))
    logger.info("Tabla 1 exportada (LaTeX, CSV y Markdown): %s | %s | %s", cfg["paths"]["table1_tex"],
                cfg["paths"]["table1_csv"], cfg["paths"]["table1_md"])
    return {"metadata": metadata, "splits": splits, "attrition": summary}


def _write_provenance(parser: TCGAParser, root: Path, seed: int, counts: dict[str, int]) -> None:
    """Registra Data Release de GDC, suma de verificación del suplemento y semilla para la trazabilidad."""
    status = parser.client.status()
    sha = file_sha256(parser.supplement_path)
    record = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "gdc_data_release": status["data_release"],
              "gdc_api_version": status.get("tag"), "projects": parser.projects, "master_seed": seed,
              "molecular_supplement": {"file": parser.supplement_path.name, "sha256": sha}, "counts": counts}
    _out(root, "gdc_provenance_json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")


def _print_report(metadata: pd.DataFrame, counts: dict[str, int], splits: pd.DataFrame,
                  summary: pd.DataFrame) -> None:
    """Resumen detallado por consola."""
    print("\n" + "=" * 78 + "\nRESUMEN DE LA COHORTE (TCGA-LGG + TCGA-GBM)\n" + "=" * 78)
    print(summary.drop(columns="n_base").to_string(index=False))
    print("\nClase_Molecular en la cohorte inicial (incluye 'sin_target'):")
    print(metadata[TARGET_COLUMN].fillna("sin_target").value_counts().to_string())
    print("\nDistribucion de Clase_Molecular por split (cohorte multimodal final):")
    table = pd.crosstab(splits[TARGET_COLUMN], splits["split"], margins=True, margins_name="TOTAL")
    print(table.to_string())
    print("\nProporcion por clase dentro de cada split (%):")
    print((100 * pd.crosstab(splits[TARGET_COLUMN], splits["split"], normalize="columns")).round(1).to_string())
    print(f"\nN_multimodal_final = {counts['n_multimodal_final']} | train = {(~splits['is_test']).sum()} | "
          f"test = {splits['is_test'].sum()}")


@track_efficiency("00_download_and_filter_tcga", track_gpu=False)  # solo CPU: no abrir CUDA
def main(argv: Optional[list[str]] = None) -> int:
    """Punto de entrada no interactivo."""
    set_global_seed(load_config("global")["reproducibility"]["master_seed"])
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--supplement", type=Path, default=None, help="Tabla suplementaria molecular (csv/tsv/xlsx)")
    args.add_argument("--output-root", type=Path, default=ROOT_DIR, help="Raíz de salida (dry-runs)")
    opts = args.parse_args(argv)

    setup_logging(opts.output_root / load_config("global")["paths"]["logs_dir"] / "00_download_and_filter_tcga.log")
    parser = TCGAParser(supplement_path=opts.supplement)
    if not parser.supplement_path.exists():
        logger.error("Falta la tabla suplementaria molecular: %s\nColócala ahí (Ceccarelli et al., Cell 2016) o "
                     "indica otra ruta con --supplement.", parser.supplement_path)
        return 2
    run(parser, opts.output_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
