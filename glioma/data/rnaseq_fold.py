"""Entradas del torneo transcriptómico y preprocesamiento sin fuga de información de cada partición.

El ajuste completo se restringe a la partición de entrenamiento de la partición y se proyecta después sobre la partición de validación, mediante
:class:`glioma.data.rna_preprocessor.RnaPreprocessor`. El protocolo es el siguiente.

1. ``edgeR::filterByExpr`` con diseño por ``Clase_Molecular`` sobre la partición de entrenamiento; la partición de validación se filtra con los
   mismos genes.
2. Normalización TMM sobre la partición de entrenamiento con una muestra de referencia registrada. Para normalizar la partición de validación se
   adjunta temporalmente esa referencia a cada muestra, se recalcula el factor de normalización y se reescala con la
   media geométrica de la partición de entrenamiento. Cada muestra de validación depende únicamente de la referencia y no del resto de la
   partición de validación.
3. Transformación ``log2(CPM_TMM + 1)`` en ambos subconjuntos.
4. Z-score por gen con la media y la desviación típica (``ddof=0``) de la partición de entrenamiento.

Únicamente se lee ``counts_train_eda_clean.parquet``. El conjunto de prueba independiente (``counts_test_raw.parquet``) no se abre en ningún caso.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from glioma.data.development import DEVELOPMENT_SPLIT, read_patient_splits
from glioma.data.rna_preprocessor import RnaPreprocessor
from glioma.data.rnaseq_matrix import read_counts_parquet

logger = logging.getLogger(__name__)


@dataclass
class TournamentData:
    """Cohorte de desarrollo con conteos crudos (genes por pacientes), etiquetas y símbolos HGNC.

    Attributes:
        counts: Conteos crudos con una columna por ``patient_id``.
        labels: Clase molecular indexada por ``patient_id``.
        symbols: Símbolo HGNC indexado por ``gene_id``.
    """

    counts: pd.DataFrame
    labels: pd.Series
    symbols: pd.Series


@dataclass
class FoldData:
    """Matrices estandarizadas de una partición y trazabilidad del ajuste realizado sobre la partición de entrenamiento.

    Attributes:
        x_train: Matriz de la partición de entrenamiento con Z-score, de dimensión pacientes por genes retenidos.
        x_test: Matriz de la partición de validación proyectada con los parámetros de la partición de entrenamiento.
        y_train: Códigos enteros de clase de la partición de entrenamiento según el orden de ``classes``.
        y_test: Códigos enteros de clase de la partición de validación.
        train_patients: Pacientes de la partición de entrenamiento.
        test_patients: Pacientes de la partición de validación.
        gene_ids: Genes retenidos por ``filterByExpr`` en la partición de entrenamiento (orden de las columnas).
        info: Muestra de referencia TMM, número de genes de entrada y retenidos, escala geométrica y rango de factores.
    """

    x_train: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    train_patients: list[str]
    test_patients: list[str]
    gene_ids: np.ndarray
    info: dict[str, Any]


def load_tournament_data(paths: dict[str, Path], counts_key: str = "counts_train_eda_clean") -> TournamentData:
    """Lee únicamente el Parquet de desarrollo, sin test, y lo indexa por ``patient_id``.

    Args:
        paths: Rutas absolutas de ``config_global.paths``.
        counts_key: Clave del Parquet. La clave del conjunto de prueba independiente (``counts_test_raw``) está prohibida.

    Returns:
        Conteos, etiquetas y símbolos de los pacientes de desarrollo.

    Raises:
        ValueError: Si se solicita el conjunto de prueba independiente o si algún paciente no pertenece a ``split == 'train'``.
    """
    if "test" in counts_key:
        raise ValueError("El torneo no puede leer el conjunto de prueba independiente (counts_test_raw)")
    meta = pd.read_csv(paths["transcriptomics_metadata_csv"], dtype=str, keep_default_na=False)
    counts = read_counts_parquet(paths[counts_key])
    to_patient = meta.set_index("sample_barcode")["patient_id"]
    counts.columns = [to_patient[c] for c in counts.columns]
    info = read_patient_splits(paths).set_index("patient_id").loc[counts.columns]
    if (info["split"] != DEVELOPMENT_SPLIT).any():
        raise ValueError("Hay pacientes fuera de split == 'train' en la matriz del torneo (posible fuga del conjunto de prueba independiente)")
    annotation = pd.read_csv(paths["gene_annotation_clean"]).set_index("gene_id")["gene_symbol"]
    logger.info("Torneo con %d genes y %d pacientes de desarrollo (%s)", *counts.shape, counts_key)
    return TournamentData(counts, info["Clase_Molecular"], annotation.reindex(counts.index))


def encode_labels(labels: Sequence[str], classes: Sequence[str]) -> np.ndarray:
    """Códigos enteros entre 0 y K-1 según el orden de ``classes``, fijo para las métricas y las probabilidades."""
    index = {name: i for i, name in enumerate(classes)}
    return np.array([index[label] for label in labels], dtype=int)


def prepare_fold(data: TournamentData, train_patients: Sequence[str], test_patients: Sequence[str],
                 classes: Sequence[str], pre_cfg: dict[str, Any]) -> FoldData:
    """Ajusta el preprocesamiento en la partición de entrenamiento y lo proyecta sobre la partición de validación sin fuga de información.

    Args:
        data: Cohorte completa de desarrollo; los pacientes se seleccionan por columna.
        train_patients: Pacientes de la partición de entrenamiento.
        test_patients: Pacientes de la partición de validación, que solo se proyectan y no influyen en ningún parámetro.
        classes: Orden de las clases.
        pre_cfg: Sección ``preprocessing`` de ``config_rnaseq.yaml``.

    Returns:
        Matrices estandarizadas, códigos de clase y trazabilidad del ajuste.
    """
    train_counts, test_counts = data.counts[list(train_patients)], data.counts[list(test_patients)]
    pre, x_train = RnaPreprocessor.fit(train_counts, data.labels[list(train_patients)].tolist(), pre_cfg)
    info = {**{k: v for k, v in pre.info.items() if k != "n_samples"}, "n_train": len(train_patients), "n_test": len(test_patients)}
    return FoldData(x_train, pre.transform(test_counts), encode_labels(data.labels[list(train_patients)], classes),
                    encode_labels(data.labels[list(test_patients)], classes), list(train_patients), list(test_patients),
                    pre.gene_ids, info)
