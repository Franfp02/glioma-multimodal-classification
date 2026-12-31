"""Las 20 particiones pareadas del torneo (5 particiones estratificadas x 4 semillas hijas, a nivel de paciente).

Se generan una vez a partir de la cohorte de desarrollo interno (``split == 'train'`` de ``patient_splits.csv``), se
congelan en un manifest JSON y se reutilizan tal cual en el torneo transcriptómico y en el de WSI, de modo que todos los
modelos compiten sobre las mismas muestras exactas. El manifest nunca se sobrescribe: si existe y no coincide con la
cohorte o con las semillas derivadas, se detiene la ejecución (``ValueError``) en lugar de regenerarlo automáticamente.

Cada partición define ``train_patients`` (partición de entrenamiento: ajusta todo el preprocesamiento, la selección y los modelos) y
``test_patients`` (partición de validación: solo recibe la proyección y la inferencia).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from glioma.utils.atomic_io import write_json_atomic
from glioma.utils.integrity import text_sha256
from glioma.utils.reproducibility import derive_child_seeds

SCHEMA_VERSION = 1


def cohort_fingerprint(patients: pd.DataFrame, target: str) -> str:
    """SHA-256 del par ``(patient_id, clase)`` ordenado: identifica la cohorte y su estratificación."""
    lines = sorted(f"{p}|{c}" for p, c in zip(patients["patient_id"], patients[target]))
    return text_sha256(lines)


def build_partitions(patients: pd.DataFrame, target: str, master_seed: int, n_seeds: int, n_folds: int) -> dict[str, Any]:
    """Genera ``n_seeds x n_folds`` particiones ``StratifiedKFold`` a nivel de paciente (un paciente = una fila).

    Args:
        patients: Cohorte de desarrollo con ``patient_id`` único y la variable objetivo.
        target: Nombre de la variable objetivo multiclase (``Clase_Molecular``).
        master_seed: Semilla maestra (42); las semillas hijas salen de ``derive_child_seeds``.
        n_seeds: Número de repeticiones (4).
        n_folds: Número de particiones por repetición (5).

    Returns:
        Manifest serializable con ``partitions`` ordenadas por ``partition_id`` (repetición mayor, partición menor).
    """
    if patients["patient_id"].duplicated().any():
        raise ValueError("patient_id debe ser único: las particiones son a nivel de paciente")
    frame = patients.sort_values("patient_id").reset_index(drop=True)
    ids, labels = frame["patient_id"].to_numpy(), frame[target].to_numpy()
    seeds = derive_child_seeds(master_seed, n_seeds)
    parts = []
    for repeat, seed in enumerate(seeds):
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for fold, (train_idx, test_idx) in enumerate(splitter.split(ids, labels)):
            parts.append({"partition_id": repeat * n_folds + fold, "repeat": repeat, "seed": int(seed), "fold": fold,
                          "train_patients": ids[train_idx].tolist(), "test_patients": ids[test_idx].tolist()})
    return {"schema_version": SCHEMA_VERSION, "master_seed": int(master_seed), "child_seeds": [int(s) for s in seeds],
            "n_folds": int(n_folds), "target": target, "n_patients": len(frame),
            "cohort_sha256": cohort_fingerprint(frame, target), "partitions": parts}


def validate_manifest(manifest: dict[str, Any], patients: pd.DataFrame, target: str, master_seed: int, n_seeds: int,
                      n_folds: int) -> None:
    """Comprueba que un manifest congelado corresponde a la cohorte y a las semillas actuales.

    Raises:
        ValueError: Si cambia la cohorte, las semillas, el número de particiones o si hay solapamiento train/test.
    """
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"schema_version {manifest.get('schema_version')} != {SCHEMA_VERSION}")
    if manifest["cohort_sha256"] != cohort_fingerprint(patients, target):
        raise ValueError("La cohorte de desarrollo cambió respecto a la del manifest congelado de particiones")
    if manifest["child_seeds"] != derive_child_seeds(master_seed, n_seeds) or manifest["n_folds"] != n_folds:
        raise ValueError("Semillas o número de particiones distintas de los del manifest congelado")
    parts = manifest["partitions"]
    if len(parts) != n_seeds * n_folds or [p["partition_id"] for p in parts] != list(range(len(parts))):
        raise ValueError("El manifest no contiene las particiones esperadas")
    everyone = set(patients["patient_id"])
    for part in parts:
        train, test = set(part["train_patients"]), set(part["test_patients"])
        if train & test or (train | test) != everyone:
            raise ValueError(f"Partición {part['partition_id']} inválida (solapamiento o pacientes ausentes)")


def load_or_create_partitions(path: Path, patients: pd.DataFrame, target: str, master_seed: int, n_seeds: int,
                              n_folds: int) -> dict[str, Any]:
    """Lee el manifest si existe (validándolo) o lo genera y lo congela en ``path`` (escritura atómica)."""
    path = Path(path)
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        validate_manifest(manifest, patients, target, master_seed, n_seeds, n_folds)
        return manifest
    manifest = build_partitions(patients, target, master_seed, n_seeds, n_folds)
    validate_manifest(manifest, patients, target, master_seed, n_seeds, n_folds)
    write_json_atomic(manifest, path, indent=None)
    return manifest


def partition_members(manifest: dict[str, Any], partition_id: int, available: Sequence[str] | None = None
                      ) -> tuple[list[str], list[str]]:
    """``(train_patients, test_patients)`` de una partición, opcionalmente restringidos a los pacientes con datos.

    Args:
        manifest: Manifest de :func:`load_or_create_partitions`.
        partition_id: Índice 0-19.
        available: Pacientes con datos de la modalidad (p. ej. los que superan el EDA); ``None`` = todos.
    """
    part = manifest["partitions"][partition_id]
    if available is None:
        return list(part["train_patients"]), list(part["test_patients"])
    keep = set(available)
    return [p for p in part["train_patients"] if p in keep], [p for p in part["test_patients"] if p in keep]
