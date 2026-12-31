"""Sub-partición interna de validación (*early stopping*) de cada una de las 20 particiones del torneo.

Dentro de la partición de entrenamiento de cada partición se aísla el 15 % de los pacientes (estratificado por ``Clase_Molecular``,
estrictamente a nivel de ``patient_id``) como partición de validación interna; el resto (``fit_patients``) entrena. La asignación se congela en
``data/processed/splits/mil_validation_splits.json``. Igual que el manifest de particiones, nunca se regenera automáticamente: si no coincide con
las particiones o con la proporción configurada, se detiene la ejecución con ``ValueError``.

La partición de validación de la partición no participa nunca: solo se parte ``train_patients``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.model_selection import train_test_split

from glioma.utils.atomic_io import write_json_atomic

SCHEMA_VERSION = 1


def partition_seed(master_seed: int, partition_id: int) -> int:
    """Semilla de 31 bits determinista de una partición (``SeedSequence([master, partición])``)."""
    return int(np.random.SeedSequence([int(master_seed), int(partition_id)]).generate_state(1)[0] % 2**31)


def split_train_validation(train_patients: Sequence[str], labels: dict[str, str], val_ratio: float, seed: int
                           ) -> tuple[list[str], list[str]]:
    """``(fit_patients, val_patients)`` con ``val_ratio`` de pacientes en validación, estratificado por clase.

    Args:
        train_patients: Pacientes de la partición de entrenamiento (únicos).
        labels: Clase molecular por ``patient_id``.
        val_ratio: Fracción de pacientes para validación (0.15).
        seed: Semilla de la partición.
    """
    ids = sorted(train_patients)
    y = [labels[p] for p in ids]
    fit, val = train_test_split(ids, test_size=val_ratio, stratify=y, random_state=seed, shuffle=True)
    return sorted(fit), sorted(val)


def build_validation_splits(manifest: dict[str, Any], labels: dict[str, str], val_ratio: float, master_seed: int,
                            available: Sequence[str] | None = None) -> dict[str, Any]:
    """Sub-particiones de las particiones del manifest (solo pacientes con datos WSI si se indica ``available``)."""
    keep = None if available is None else set(available)
    splits = []
    for part in manifest["partitions"]:
        members = [p for p in part["train_patients"] if keep is None or p in keep]
        seed = partition_seed(master_seed, part["partition_id"])
        fit, val = split_train_validation(members, labels, val_ratio, seed)
        splits.append({"partition_id": part["partition_id"], "seed": seed, "fit_patients": fit, "val_patients": val})
    return {"schema_version": SCHEMA_VERSION, "val_ratio": float(val_ratio), "master_seed": int(master_seed),
            "partitions_cohort_sha256": manifest["cohort_sha256"], "n_partitions": len(splits), "splits": splits}


def load_or_create_validation_splits(path: Path, manifest: dict[str, Any], labels: dict[str, str], val_ratio: float,
                                     master_seed: int, available: Sequence[str] | None = None) -> dict[str, Any]:
    """Carga el manifest de validaciones congeladas o lo crea la primera vez (nunca lo sobrescribe).

    Raises:
        ValueError: Si el archivo existente no corresponde al manifest de particiones, a ``val_ratio`` o a la semilla, o
            si alguna sub-partición deja de coincidir con su partición de entrenamiento.
    """
    expected = build_validation_splits(manifest, labels, val_ratio, master_seed, available)
    path = Path(path)
    if not path.exists():
        write_json_atomic(expected, path)
        return expected
    stored = json.loads(path.read_text(encoding="utf-8"))
    head = ("schema_version", "val_ratio", "master_seed", "partitions_cohort_sha256", "n_partitions")
    if any(stored.get(k) != expected[k] for k in head):
        raise ValueError(f"{path} no corresponde al manifest de particiones/proporción actuales; no se regenera en silencio")
    if stored["splits"] != expected["splits"]:
        raise ValueError(f"{path}: las sub-particiones guardadas difieren de las derivadas de la cohorte actual")
    return stored
