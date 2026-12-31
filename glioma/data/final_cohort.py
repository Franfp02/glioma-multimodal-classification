"""Cohorte de desarrollo LIMPIA (532 pacientes) y reparto 85/15 del modelo histopatológico definitivo (06b).

La cohorte limpia es la intersección de tres condiciones, evaluadas siempre con las mismas funciones para que 06a y 06b
obtengan exactamente los mismos pacientes:

1. Pertenecer a la cohorte de desarrollo (``split == 'train'`` en ``patient_splits.csv``; el conjunto de prueba independiente no se abre nunca).
2. Disponer de RNA-Seq en la matriz sin *outliers* transcriptómicos (``counts_train_eda_clean``) y no figurar en la lista de
   exclusiones del EDA.
3. Disponer de al menos una lámina con *embeddings* válidos (etapa igual o posterior a ``PROCESSED`` y cabecera ``.npy``
   coherente con ``wsi_patch_counts.csv``), de modo que las láminas corruptas o sin procesar no cuentan.

Los modelos transcriptómicos (06a) se entrenan con TODA la cohorte limpia. Para el ABMIL (06b) se congela UN reparto de pacientes
(85 % de entrenamiento y 15 % de validación interna, estratificado por ``Clase_Molecular``; véase :mod:`glioma.data.final_validation`) y
se exporta la lista de ``patient_id`` con su conjunto. El conjunto de validación solo controla la parada temprana de 06b.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from glioma.data.development import development_patients
from glioma.data.final_validation import SCHEMA_VERSION, load_or_create_final_validation_split, split_slide_tables
from glioma.data.rnaseq_fold import TournamentData, load_tournament_data
from glioma.data.wsi_bags import build_slide_table
from glioma.data.wsi_cohort import read_excluded_patients
from glioma.data.wsi_state import STAGES
from glioma.utils.atomic_io import write_csv_atomic

logger = logging.getLogger(__name__)
VALID_STAGES: tuple[str, ...] = STAGES[STAGES.index("PROCESSED"):]      # etapas con embeddings generados
FIT, VAL = "fit", "val"


@dataclass
class FinalCohort:
    """Cohorte de desarrollo limpia (conteos RNA y láminas válidas de los mismos pacientes).

    Attributes:
        rna: Conteos crudos (genes por pacientes), clases y símbolos de los pacientes elegibles.
        slides: Láminas válidas de los pacientes elegibles (``patient_id``, ``slide_id``, ``n_patches``, ``path``, ``label``).
        classes: Orden de las clases (``label`` es la posición en esta lista).
        exclusions: Pacientes de desarrollo descartados, agrupados por motivo.
    """

    rna: TournamentData
    slides: pd.DataFrame
    classes: list[str]
    exclusions: dict[str, list[str]]

    @property
    def patients(self) -> list[str]:
        """Pacientes elegibles, ordenados."""
        return sorted(self.rna.counts.columns)

    @property
    def labels(self) -> dict[str, str]:
        """Clase molecular de cada paciente elegible."""
        return {p: str(self.rna.labels[p]) for p in self.patients}


def eligible_patients(development: Sequence[str], rna_patients: Sequence[str], slide_patients: Sequence[str],
                      excluded: Sequence[str]) -> tuple[list[str], dict[str, list[str]]]:
    """Pacientes de desarrollo con RNA limpio y alguna lámina válida, y los descartados por motivo.

    Args:
        development: Pacientes de ``split == 'train'``.
        rna_patients: Pacientes presentes en la matriz de conteos sin *outliers*.
        slide_patients: Pacientes con al menos una lámina con *embeddings* válidos.
        excluded: Pacientes excluidos por el EDA transcriptómico.

    Returns:
        ``(elegibles ordenados, {motivo: pacientes})``; los motivos son ``excluido_por_eda``, ``sin_rna_limpio`` y ``sin_lamina_valida``.
    """
    dev, rna, slides, excl = set(development), set(rna_patients), set(slide_patients), set(excluded)
    out = {"excluido_por_eda": sorted(dev & excl), "sin_rna_limpio": sorted((dev - excl) - rna),
           "sin_lamina_valida": sorted(((dev - excl) & rna) - slides)}
    return sorted((dev - excl) & rna & slides), out


def build_development_slides(counts_csv: Path, features_dir: Path, labels: pd.Series, patients: Sequence[str],
                             embedding_dim: int) -> pd.DataFrame:
    """Láminas de los ``patients`` con embeddings válidos (etapa >= ``PROCESSED`` y ``.npy`` float16 con la forma registrada)."""
    return build_slide_table(counts_csv, features_dir, labels, patients, embedding_dim, validate=True, stages=VALID_STAGES)


def restrict_rna(data: TournamentData, patients: Sequence[str]) -> TournamentData:
    """Subconjunto de pacientes (columnas de ``counts``) en el orden indicado."""
    patients = list(patients)
    return TournamentData(data.counts[patients], data.labels[patients], data.symbols)


def load_final_cohort(paths: Mapping[str, Path], cfg_g: dict[str, Any], cfg_w: dict[str, Any], counts_key: str) -> FinalCohort:
    """Lee la cohorte de desarrollo limpia (RNA sin *outliers* y láminas válidas) sin abrir el conjunto de prueba independiente.

    Args:
        paths: Rutas absolutas de ``config_global.paths``.
        cfg_g: ``config_global.yaml``.
        cfg_w: ``config_wsi.yaml`` (dimensión de los *embeddings*).
        counts_key: Clave del Parquet de desarrollo (``final_models.input_counts`` de ``config_rnaseq.yaml``).
    """
    classes, target = list(cfg_g["project"]["classes"]), cfg_g["project"]["target_variable"]
    dev = development_patients(paths, target)
    excluded = read_excluded_patients(paths["wsi_excluded_patients"])["patient_id"].tolist()
    rna = load_tournament_data(paths, counts_key)
    ids = dev["patient_id"].tolist()
    labels = dev.set_index("patient_id")[target].map({c: i for i, c in enumerate(classes)})
    slides = build_development_slides(paths["wsi_patch_counts"], paths["wsi_features_cache"], labels, ids,
                                      cfg_w["feature_extraction"]["embedding_dim"])
    keep, reasons = eligible_patients(ids, list(rna.counts.columns), slides["patient_id"].unique().tolist(), excluded)
    for reason, patients in reasons.items():
        if patients:
            logger.warning("%d pacientes de desarrollo descartados (%s), p. ej. %s", len(patients), reason, patients[:3])
    logger.info("Cohorte de desarrollo limpia: %d pacientes (de %d) con RNA sin outliers y %d láminas válidas", len(keep), len(ids),
                int(slides["patient_id"].isin(keep).sum()))
    return FinalCohort(restrict_rna(rna, keep), slides[slides["patient_id"].isin(keep)].reset_index(drop=True), classes, reasons)


def patients_table(split: dict[str, Any], labels: Mapping[str, str]) -> pd.DataFrame:
    """Tabla exportable ``patient_id, Clase_Molecular, set`` (``fit`` o ``val``) del reparto congelado."""
    rows = [(p, labels[p], name) for name, key in ((FIT, "fit_patients"), (VAL, "val_patients")) for p in split[key]]
    return pd.DataFrame(rows, columns=["patient_id", "Clase_Molecular", "set"]).sort_values("patient_id").reset_index(drop=True)


def shared_split(cohort: FinalCohort, json_path: Path, csv_path: Path, val_ratio: float, master_seed: int,
                 create: bool = True) -> dict[str, Any]:
    """Reparto 85/15 del ABMIL definitivo: carga el congelado o lo crea (solo si ``create``) y exporta los ``patient_id`` a CSV.

    El CSV se escribe junto al JSON la primera vez, o si falta. Nunca se regenera el reparto automáticamente (véase
    :func:`glioma.data.final_validation.load_or_create_final_validation_split`).

    Raises:
        ValueError: Si el reparto guardado no corresponde a la cohorte, la proporción o la semilla actuales.
    """
    split = load_or_create_final_validation_split(json_path, cohort.labels, val_ratio, master_seed, create=create)
    if create and not Path(csv_path).exists():
        write_csv_atomic(patients_table(split, cohort.labels), csv_path)
    return split


def fit_val_slides(cohort: FinalCohort, split: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tablas de láminas ``(fit, val)`` del reparto compartido."""
    return split_slide_tables(cohort.slides, split)


def split_summary(split: dict[str, Any], labels: Mapping[str, str], classes: Sequence[str]) -> dict[str, Any]:
    """Resumen del reparto (tamaños y pacientes por clase) para metadatos y registros."""
    counts = lambda ids: {c: sum(labels[p] == c for p in ids) for c in classes}  # noqa: E731
    return {"schema_version": SCHEMA_VERSION, "n_fit": len(split["fit_patients"]), "n_val": len(split["val_patients"]),
            "fit_per_class": counts(split["fit_patients"]), "val_per_class": counts(split["val_patients"])}

