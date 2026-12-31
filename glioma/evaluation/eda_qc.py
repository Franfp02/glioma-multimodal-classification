"""Control de calidad del EDA transcriptómico: profundidad de lectura y reporte de outliers.

El reporte ``outliers_transcriptomica_train.csv`` (``patient_id``, ``sample_id``, ``filter_failed``, ``value``) es el
contrato con el flujo de imágenes: ``glioma.data.wsi_cohort.read_excluded_patients`` lo usa para excluir de la descarga
WSI a los pacientes descartados.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

OUTLIER_COLUMNS = ["patient_id", "sample_id", "filter_failed", "value"]


def library_sizes(counts: pd.DataFrame) -> pd.Series:
    """Tamaño de librería ``N_i = sum_g counts_gi`` (suma sobre los genes de la matriz limpia) por muestra."""
    return counts.sum(axis=0).astype(np.int64).rename("library_size")


def depth_filter_label(min_reads: float) -> str:
    """Etiqueta ``filter_failed`` del filtro de profundidad (p. ej. ``<10M_reads``)."""
    return f"<{min_reads / 1e6:g}M_reads"


def robust_filter_label(mad_z: float, fwer: float) -> str:
    """Etiqueta ``filter_failed`` del consenso robusto (p. ej. ``Robust_outlier_MADz>3.5_&_MahalanobisP<0.05``)."""
    return f"Robust_outlier_MADz>{mad_z:g}_&_MahalanobisP<{fwer:g}"


def build_outlier_report(sample_to_patient: pd.Series, low_depth: pd.Series, snr_failures: dict[str, pd.Series],
                         min_reads: float) -> pd.DataFrame:
    """Tabla de muestras de entrenamiento descartadas y el valor numérico que incumple el criterio.

    Args:
        sample_to_patient: correspondencia de cada ``sample_id`` con su ``patient_id`` en la cohorte de entrenamiento.
        low_depth: Tamaño de librería de las muestras con ``N_i < min_reads``.
        snr_failures: ``{etiqueta filter_failed: DeltaSNR_i (dB) de las muestras descartadas}`` (consenso robusto).
        min_reads: Umbral de lecturas.

    Returns:
        DataFrame con columnas :data:`OUTLIER_COLUMNS` (vacío con cabecera si no hay outliers).
    """
    groups = [(depth_filter_label(min_reads), low_depth), *snr_failures.items()]
    seen: set[str] = set()
    for _, series in groups:
        if seen & set(series.index):
            raise ValueError("Una muestra no puede fallar dos filtros a la vez (el LOO excluye las ya descartadas)")
        seen |= set(series.index)
    rows = [(sample_to_patient[s], s, label, float(v)) for label, series in groups for s, v in series.items()]
    return pd.DataFrame(rows, columns=OUTLIER_COLUMNS).sort_values(["patient_id", "sample_id"]).reset_index(drop=True)
