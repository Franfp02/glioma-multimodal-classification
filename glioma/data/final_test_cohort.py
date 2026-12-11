"""Cohorte ciega de test independiente (20 %): carga aislada, integridad y comprobaciones de no fuga.

Único módulo que abre ``counts_test_raw.parquet``. La partición congelada (``patient_splits.csv``) es la fuente de verdad de qué
pacientes son de test; su SHA-256 se compara con el valor fijado en ``config_global.yaml`` antes de leer ninguna otra entrada. Todas las
comprobaciones lanzan ``ValueError`` (nunca se continúa con una cohorte dudosa):

* suma de verificación SHA-256 de la partición,
* ``patient_id`` idénticos en las fuentes transcriptómica y morfológica, y en la partición,
* intersección vacía entre test y los pacientes de desarrollo / de entrenamiento de cada modelo.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import pandas as pd
import pyarrow.parquet as pq

from glioma.data.development import read_patient_splits
from glioma.data.final_cohort import VALID_STAGES
from glioma.data.rnaseq_matrix import read_counts_parquet
from glioma.data.wsi_bags import build_slide_table
from glioma.utils.integrity import file_sha256

logger = logging.getLogger(__name__)
TEST_SPLIT: str = "test"
PRIMARY_SAMPLE_CODE: str = "01"


def verify_sha256(path: Path, expected: str) -> str:
    """Comprueba la suma de verificación SHA-256 de ``path`` y la devuelve.

    Raises:
        ValueError: Si ``expected`` está vacío o no coincide (la partición ya no es la congelada).
    """
    if not expected:
        raise ValueError(f"Falta la suma de verificación SHA-256 esperada de {Path(path).name} (config_global.yaml -> statistical_testing.external_test)")
    digest = file_sha256(Path(path))
    if digest != expected:
        raise ValueError(f"{Path(path).name}: SHA-256 {digest} distinto del congelado {expected}; la partición ha cambiado")
    return digest


def blind_test_patients(paths: Mapping[str, Path], target: str) -> pd.DataFrame:
    """Pacientes de ``split == 'test'`` (``patient_id`` y ``target``), ordenados, y coherencia con ``is_test``.

    Raises:
        ValueError: Si no hay pacientes de test o ``is_test`` no coincide con ``split``.
    """
    splits = read_patient_splits(paths)
    is_test = splits["split"] == TEST_SPLIT
    if not is_test.any() or (splits["is_test"].str.lower() == "true").ne(is_test).any():
        raise ValueError("patient_splits.csv: sin pacientes de test o 'is_test' incoherente con 'split'")
    return splits.loc[is_test, ["patient_id", target]].sort_values("patient_id").reset_index(drop=True)


def development_ids(paths: Mapping[str, Path]) -> list[str]:
    """Pacientes de desarrollo (``split == 'train'``) de la partición congelada."""
    splits = read_patient_splits(paths)
    return sorted(splits.loc[splits["split"] != TEST_SPLIT, "patient_id"])


def assert_no_leakage(test_patients: Iterable[str], training_sets: Mapping[str, Iterable[str]]) -> None:
    """Exige intersección vacía entre el test y cada conjunto de pacientes usado para ajustar algún modelo.

    Args:
        test_patients: Pacientes del conjunto de prueba independiente.
        training_sets: ``{nombre: pacientes}``, p. ej. desarrollo, entrenamiento de 06a y entrenamiento/validación de 06b.

    Raises:
        ValueError: Si algún paciente de test aparece en alguno de los conjuntos (con su nombre).
    """
    test = set(test_patients)
    for name, ids in training_sets.items():
        shared = test & set(ids)
        if shared:
            raise ValueError(f"Fuga: {len(shared)} pacientes de test figuran en '{name}', p. ej. {sorted(shared)[:3]}")


def assert_patient_alignment(test_patients: Sequence[str], rna_patients: Sequence[str], slide_patients: Sequence[str]) -> None:
    """Exige que las fuentes transcriptómica y morfológica contengan exactamente los pacientes de test (``patient_id`` idénticos).

    Raises:
        ValueError: Si los conjuntos difieren, con los pacientes que sobran o faltan en cada fuente.
    """
    test, rna, wsi = set(test_patients), set(rna_patients), set(slide_patients)
    if rna != test or wsi != test:
        raise ValueError(f"Los pacientes de test no coinciden entre fuentes: RNA falta {sorted(test - rna)[:3]} sobra {sorted(rna - test)[:3]}; "
                         f"WSI falta {sorted(test - wsi)[:3]} sobra {sorted(wsi - test)[:3]}")


def rna_sample_patients(paths: Mapping[str, Path]) -> pd.Series:
    """``patient_id`` de cada muestra (columna) de ``counts_test_raw.parquet``, SIN leer los conteos (solo el esquema del archivo).

    Raises:
        ValueError: Si hay muestras no primarias (``sample_type_code != '01'``) o más de una muestra por paciente.
    """
    barcodes = [c for c in pq.ParquetFile(paths["counts_test_raw"]).schema_arrow.names if c != "gene_id"]
    meta = pd.read_csv(paths["transcriptomics_metadata_csv"], dtype=str, keep_default_na=False).set_index("sample_barcode")
    info = meta.loc[barcodes]
    if (info["sample_type_code"] != PRIMARY_SAMPLE_CODE).any() or info["patient_id"].duplicated().any():
        raise ValueError("El test debe tener una única muestra primaria (01) por paciente")
    return info["patient_id"]


def load_test_counts(paths: Mapping[str, Path], patients: Sequence[str], gene_ids: pd.Index) -> pd.DataFrame:
    """Conteos crudos del conjunto de prueba independiente (genes x pacientes, columnas en el orden de ``patients``), con los genes del preprocesador.

    No se elimina ningún *outlier*: el EDA solo se aplica a desarrollo, y el test se evalúa tal como llega.

    Raises:
        ValueError: Si las muestras no son una por paciente primario, los pacientes difieren de ``patients`` o los genes de ``gene_ids``.
    """
    sample_to_patient = rna_sample_patients(paths)
    counts = read_counts_parquet(paths["counts_test_raw"])
    counts.columns = sample_to_patient.loc[list(counts.columns)].tolist()
    if set(counts.columns) != set(patients):
        raise ValueError("Las muestras de counts_test_raw no corresponden a los pacientes de test de la partición")
    if not counts.index.equals(pd.Index(gene_ids)):
        raise ValueError("Los genes de counts_test_raw no coinciden (contenido y orden) con los del preprocesador de 06a")
    return counts[list(patients)]


def load_test_slides(paths: Mapping[str, Path], labels: pd.Series, patients: Sequence[str], embedding_dim: int) -> pd.DataFrame:
    """Láminas válidas (embeddings ``.npy`` de H-optimus-0) de los pacientes de test, con ``label`` entera.

    Raises:
        ValueError: Si algún paciente no tiene ninguna lámina válida o algún ``.npy`` no coincide con el registro del pipeline.
    """
    table = build_slide_table(paths["wsi_patch_counts"], paths["wsi_features_cache"], labels, patients, embedding_dim, validate=True,
                              stages=VALID_STAGES)
    missing = sorted(set(patients) - set(table["patient_id"]))
    if missing:
        raise ValueError(f"{len(missing)} pacientes de test sin lámina válida, p. ej. {missing[:3]}")
    logger.info("Conjunto de prueba independiente: %d pacientes y %d láminas válidas", table["patient_id"].nunique(), len(table))
    return table
