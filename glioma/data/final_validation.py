"""Reparto 85/15 de la cohorte de desarrollo limpia para el modelo histopatológico definitivo (``final_validation_split.json``).

Misma construcción que la de cada partición del torneo (:func:`glioma.data.mil_validation.split_train_validation`: 15 % de pacientes,
estratificado por ``Clase_Molecular``, estrictamente a nivel de ``patient_id``) pero con un único reparto (``fit_patients`` /
``val_patients``) sobre la cohorte limpia definida en :mod:`glioma.data.final_cohort` (pacientes de desarrollo con RNA sin
*outliers* y láminas válidas).

* ``fit_patients`` (85 %, 452 pacientes) entrenan el ABMIL definitivo (06b).
* ``val_patients`` (15 %, 80 pacientes) controlan su *early stopping* (AUROC por paciente, regla del torneo). Los modelos transcriptómicos (06a) se
  entrenan con el 100 % de la cohorte y la fusión tardía (06c) trabaja con probabilidades de los torneos, de modo que no usan este reparto.
* Nunca se regenera automáticamente: si la cohorte, la proporción o la semilla cambian, se detiene la ejecución con ``ValueError``.
* El conjunto de prueba independiente no interviene: solo se reciben pacientes de desarrollo.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from glioma.data.mil_validation import partition_seed, split_train_validation
from glioma.utils.atomic_io import write_json_atomic
from glioma.utils.integrity import text_sha256

SCHEMA_VERSION = 1
FINAL_SPLIT_ID = 1000          # "identificador de partición" propio: nunca coincide con las 20 del torneo (0-19)


def cohort_digest(labels: dict[str, str]) -> str:
    """SHA-256 de la cohorte de desarrollo (``patient_id:clase`` ordenado): detecta cambios de pacientes o de etiquetas."""
    return text_sha256([f"{p}:{labels[p]}" for p in sorted(labels)])


def build_final_validation_split(labels: dict[str, str], val_ratio: float, master_seed: int) -> dict[str, Any]:
    """Reparto ``fit`` / ``val`` de la cohorte de desarrollo (``labels`` asigna a cada ``patient_id`` su clase molecular)."""
    seed = partition_seed(master_seed, FINAL_SPLIT_ID)
    fit, val = split_train_validation(list(labels), labels, val_ratio, seed)
    return {"schema_version": SCHEMA_VERSION, "val_ratio": float(val_ratio), "master_seed": int(master_seed), "seed": seed,
            "cohort_sha256": cohort_digest(labels), "n_patients": len(labels), "fit_patients": fit, "val_patients": val,
            "purpose": "validación interna del ABMIL definitivo: early stopping por AUROC de validación, regla del torneo (06b)"}


def load_or_create_final_validation_split(path: Path, labels: dict[str, str], val_ratio: float, master_seed: int,
                                          create: bool = True) -> dict[str, Any]:
    """Carga el reparto congelado o lo crea la primera vez (``create=False`` solo valida; nunca sobrescribe).

    Raises:
        ValueError: Si el archivo existente no corresponde a la cohorte, la proporción o la semilla actuales (el texto descriptivo
            ``purpose`` no se compara: no afecta al reparto).
    """
    expected, path = build_final_validation_split(labels, val_ratio, master_seed), Path(path)
    if not path.exists():
        if create:
            write_json_atomic(expected, path)
        return expected
    stored = json.loads(path.read_text(encoding="utf-8"))
    if {k: v for k, v in stored.items() if k != "purpose"} != {k: v for k, v in expected.items() if k != "purpose"}:   # "purpose" es solo texto
        raise ValueError(f"{path} no corresponde a la cohorte, proporción o semilla actuales; no se regenera en silencio")
    return stored


def split_slide_tables(slides: pd.DataFrame, split: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tablas de láminas ``(fit, val)`` según el reparto; comprueba que son disjuntas y cubren todos los pacientes."""
    fit_ids, val_ids = set(split["fit_patients"]), set(split["val_patients"])
    if fit_ids & val_ids:
        raise ValueError("fit y val comparten pacientes")
    if fit_ids | val_ids != set(slides["patient_id"]):
        raise ValueError("fit + val no reproducen los pacientes con láminas de la cohorte de desarrollo")
    pick = lambda ids: slides[slides["patient_id"].isin(ids)].reset_index(drop=True)  # noqa: E731
    return pick(fit_ids), pick(val_ids)


def patient_labels(slides: pd.DataFrame, classes: Sequence[str]) -> dict[str, str]:
    """Nombre de la clase de cada ``patient_id``, a partir de la etiqueta entera de sus láminas."""
    first = slides.groupby("patient_id", sort=True)["label"].first()
    return {p: classes[int(i)] for p, i in first.items()}
