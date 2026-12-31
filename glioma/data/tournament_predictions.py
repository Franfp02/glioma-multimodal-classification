"""Lectura y verificación estricta de las predicciones sobre la partición de validación de los modelos ganadores de los dos torneos.

Cada partición del torneo guarda, por modalidad, los pacientes de la partición de validación, sus etiquetas y las probabilidades por clase. La
fusión tardía (``scripts/06c_train_final_multimodal.py``) solo es válida si ambas modalidades se refieren a exactamente las mismas
filas, por lo que :func:`align_predictions` comprueba, y detiene la ejecución con ``ValueError`` si algo falla, que

1. las tablas ordenadas por ``(partition_id, patient_id)`` coinciden fila a fila en ``partition_id``, ``patient_id`` y la etiqueta,
2. los pacientes de cada partición son los ``test_patients`` del manifiesto congelado de particiones,
3. dentro de cada repetición ningún paciente aparece dos veces y todos los de desarrollo aparecen una vez, y
4. los pacientes únicos son exactamente los de la cohorte de desarrollo y no intersecan con el conjunto de prueba independiente (20 %).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from glioma.models.multimodal_fusion import validate_probabilities
from glioma.utils.integrity import file_sha256, text_sha256

logger = logging.getLogger(__name__)


def partition_file(directory: Path, partition_id: int, name: str) -> Path:
    """Ruta ``<directorio>/p<NN>/<name>.json`` de un modelo en una partición del torneo."""
    return Path(directory) / f"p{partition_id:02d}" / f"{name}.json"


def read_winner_predictions(directory: Path, name: str, partition_ids: Sequence[int], classes: Sequence[str], modality: str
                            ) -> tuple[pd.DataFrame, list[Path]]:
    """Predicciones sobre la partición de validación de un modelo ganador en todas las particiones, ordenadas por ``(partition_id, patient_id)``.

    Args:
        directory: Directorio del torneo (un subdirectorio ``pXX`` por partición).
        name: Archivo del modelo sin extensión (``stabl_adaptive_lasso__logistic_regression`` o ``abmil``).
        partition_ids: Particiones esperadas.
        classes: Nombres de las clases (orden de las columnas de probabilidad).
        modality: Prefijo de las columnas de probabilidad (``rna`` o ``wsi``).

    Returns:
        ``(tabla con partition_id, patient_id, y_true y {modality}_<c>, rutas leídas)``.

    Raises:
        FileNotFoundError: Si falta alguna partición.
        ValueError: Si un archivo es inconsistente (partición distinta, longitudes o probabilidades fuera del símplex).
    """
    frames, files = [], []
    for pid in partition_ids:
        path = partition_file(directory, pid, name)
        if not path.exists():
            raise FileNotFoundError(f"Falta la predicción de la partición {pid} del modelo {name}: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        patients = data["patients"]
        if int(data["partition_id"]) != pid or not (len(patients) == len(data["y_true"]) == len(data["proba"])):
            raise ValueError(f"{path}: partición o longitudes inconsistentes")
        proba = validate_probabilities(np.asarray(data["proba"]), str(path), len(classes))
        frame = pd.DataFrame({"partition_id": pid, "patient_id": patients, "y_true": np.asarray(data["y_true"], dtype=int)})
        for k in range(len(classes)):
            frame[f"{modality}_{k}"] = proba[:, k]
        frames.append(frame)
        files.append(path)
    table = pd.concat(frames, ignore_index=True)
    return table.sort_values(["partition_id", "patient_id"], kind="mergesort").reset_index(drop=True), files


def development_and_test_patients(splits: pd.DataFrame) -> tuple[set[str], set[str]]:
    """Pacientes de desarrollo (``split == 'train'``) y del conjunto de prueba independiente (``split == 'test'``) de ``patient_splits.csv``."""
    return set(splits.loc[splits["split"] == "train", "patient_id"]), set(splits.loc[splits["split"] == "test", "patient_id"])


def align_predictions(rna: pd.DataFrame, wsi: pd.DataFrame, partitions: Sequence[Mapping[str, Any]], development: set[str],
                      test: set[str], n_classes: int, n_repeats: int) -> pd.DataFrame:
    """Une las predicciones de ambas modalidades tras verificar su alineación (véase el docstring del módulo).

    Args:
        rna: Salida de :func:`read_winner_predictions` para la modalidad ``rna``.
        wsi: Ídem para ``wsi``.
        partitions: Particiones del manifiesto congelado (``partition_id``, ``repeat``, ``fold``, ``test_patients``).
        development: Pacientes del 80 % de desarrollo.
        test: Pacientes del 20 % del conjunto de prueba independiente.
        n_classes: Número de clases.
        n_repeats: Repeticiones de la validación cruzada (4).

    Returns:
        Tabla con ``partition_id``, ``repeat``, ``fold``, ``patient_id``, ``y_true``, ``rna_<k>`` y ``wsi_<k>``.

    Raises:
        ValueError: Si cualquiera de las verificaciones falla.
    """
    keys = ["partition_id", "patient_id"]
    if len(rna) != len(wsi) or not (rna[keys].to_numpy() == wsi[keys].to_numpy()).all():
        raise ValueError("Desalineación de (partition_id, patient_id) entre las predicciones transcriptómicas e histopatológicas")
    if not np.array_equal(rna["y_true"].to_numpy(), wsi["y_true"].to_numpy()):
        raise ValueError("Las etiquetas verdaderas de ambas modalidades no coinciden fila a fila")
    by_partition = {int(p["partition_id"]): p for p in partitions}
    if set(rna["partition_id"]) != set(by_partition):
        raise ValueError("Las particiones de las predicciones no coinciden con las del manifiesto congelado")
    for pid, group in rna.groupby("partition_id"):
        expected = set(by_partition[int(pid)]["test_patients"])
        if group["patient_id"].duplicated().any() or set(group["patient_id"]) != expected:
            raise ValueError(f"La partición {pid} no contiene exactamente los test_patients del manifiesto")
    table = rna.merge(wsi.drop(columns=["y_true"]), on=keys, validate="one_to_one")
    table["repeat"] = table["partition_id"].map(lambda p: int(by_partition[int(p)]["repeat"]))
    table["fold"] = table["partition_id"].map(lambda p: int(by_partition[int(p)]["fold"]))
    for repeat, group in table.groupby("repeat"):
        if group["patient_id"].duplicated().any() or set(group["patient_id"]) != development:
            raise ValueError(f"La repetición {repeat} no contiene cada paciente de desarrollo exactamente una vez")
    if table["repeat"].nunique() != n_repeats:
        raise ValueError(f"Se esperaban {n_repeats} repeticiones y hay {table['repeat'].nunique()}")
    unique = set(table["patient_id"])
    if unique != development:
        raise ValueError(f"Los pacientes únicos ({len(unique)}) no coinciden con la cohorte de desarrollo ({len(development)})")
    if unique & test:
        raise ValueError(f"{len(unique & test)} pacientes de las particiones pertenecen al conjunto de prueba independiente")
    columns = ["partition_id", "repeat", "fold", "patient_id", "y_true", *[f"rna_{k}" for k in range(n_classes)],
               *[f"wsi_{k}" for k in range(n_classes)]]
    logger.info("Alineación verificada | %d filas, %d particiones, %d pacientes únicos (desarrollo), intersección con el conjunto de prueba independiente vacía",
                len(table), table["partition_id"].nunique(), len(unique))
    return table[columns].sort_values(["partition_id", "patient_id"], kind="mergesort").reset_index(drop=True)


def input_hashes(rna_files: Sequence[Path], wsi_files: Sequence[Path], root: Path) -> dict[str, Any]:
    """SHA-256 de cada archivo de predicciones de ambos torneos y SHA-256 conjunto por modalidad (rutas relativas a ``root``)."""
    out: dict[str, Any] = {}
    for modality, files in (("rna", rna_files), ("wsi", wsi_files)):
        per_file = {str(Path(f).relative_to(root)): file_sha256(f) for f in files}
        out[modality] = {"files": per_file, "combined_sha256": text_sha256([f"{k} {v}" for k, v in sorted(per_file.items())])}
    return out
