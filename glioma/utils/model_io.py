"""Guardado y carga de los modelos definitivos: formato, integridad (SHA-256) y trazabilidad del entorno.

Cada familia de modelos se guarda con el formato recomendado por su biblioteca, y NINGUNO exige ``pickle`` de clases propias
del proyecto para volver a cargarse:

* **scikit-learn** (regresión logística, SVM): ``joblib`` (``.joblib``; los estimadores son *pickles*, solo cargar archivos
  propios y con la misma versión de scikit-learn, que queda registrada en el manifiesto).
* **XGBoost**: formato JSON nativo del *booster* (``save_model`` / ``load_model``), portable entre versiones.
* **PyTorch (ABMIL)**: diccionario con ``state_dict`` y metadatos *solo con tipos primitivos*, guardado con ``torch.save`` y
  cargable con ``torch.load(weights_only=True)``. Se guardan los PESOS, no el objeto del modelo: la arquitectura se
  reconstruye con ``glioma.models.mil_factory.build_aggregator`` a partir de la configuración guardada junto a los pesos.
  (No existe un formato propio de Mahmood Lab: MIL-Lab define las clases del modelo pero se apoya en ``state_dict``.)

``manifest.json`` lista los archivos con su SHA-256, las versiones de las bibliotecas y la semilla para auditar la carga.
"""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import sklearn
import torch
import xgboost
from xgboost import XGBClassifier

from glioma.utils.atomic_io import atomic_path, write_json_atomic
from glioma.utils.integrity import file_sha256


def environment_versions() -> dict[str, str]:
    """Versiones de las bibliotecas que determinan la compatibilidad de los modelos guardados."""
    return {"python": platform.python_version(), "numpy": np.__version__, "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__, "torch": torch.__version__}


def save_classifier(estimator: Any, directory: Path, stem: str) -> Path:
    """Guarda un clasificador ajustado: JSON nativo si es ``XGBClassifier`` y ``joblib`` en otro caso.

    Returns:
        Ruta del archivo escrito (``<stem>.json`` o ``<stem>.joblib``).
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if isinstance(estimator, XGBClassifier):
        path = directory / f"{stem}.json"
        estimator.save_model(path)
    else:
        path = directory / f"{stem}.joblib"
        joblib.dump(estimator, path, compress=3)
    return path


def load_classifier(path: Path) -> Any:
    """Carga un clasificador guardado con :func:`save_classifier` (``.json`` para XGBoost y ``.joblib`` para scikit-learn)."""
    path = Path(path)
    if path.suffix == ".json":
        model = XGBClassifier()
        model.load_model(path)
        return model
    return joblib.load(path)


def save_torch_checkpoint(state_dict: dict[str, torch.Tensor], meta: dict[str, Any], path: Path) -> Path:
    """Guarda pesos y metadatos primitivos (cargable con ``weights_only=True``) de forma atómica."""
    cpu_state = {key: value.detach().cpu().clone() for key, value in state_dict.items()}
    with atomic_path(path) as tmp:
        torch.save({"state_dict": cpu_state, "meta": meta}, tmp)
    return Path(path)


def load_torch_checkpoint(path: Path) -> dict[str, Any]:
    """Carga un punto de control con ``weights_only=True`` (rechaza objetos arbitrarios)."""
    return torch.load(Path(path), map_location="cpu", weights_only=True)


def write_manifest(directory: Path, files: list[Path], extra: Optional[dict[str, Any]] = None, name: str = "manifest.json") -> Path:
    """Escribe ``manifest.json`` con tamaño y SHA-256 de ``files`` (rutas relativas a ``directory``) y las versiones del entorno."""
    directory = Path(directory)
    entries = {str(Path(f).relative_to(directory)): {"sha256": file_sha256(f), "bytes": Path(f).stat().st_size} for f in files}
    return write_json_atomic({"files": entries, "environment": environment_versions(), **(extra or {})}, directory / name)


def verify_manifest(directory: Path, name: str = "manifest.json") -> dict[str, str]:
    """Comprueba el SHA-256 de cada archivo listado en el manifiesto de ``directory`` y devuelve ``{archivo: sha256}``.

    Raises:
        FileNotFoundError: Si falta el manifiesto o algún archivo listado.
        ValueError: Si algún archivo ha cambiado desde que se guardó el manifiesto.
    """
    directory = Path(directory)
    manifest = json.loads((directory / name).read_text(encoding="utf-8"))
    digests: dict[str, str] = {}
    for rel, entry in manifest["files"].items():
        digests[rel] = file_sha256(directory / rel)
        if digests[rel] != entry["sha256"]:
            raise ValueError(f"{directory / rel}: SHA-256 distinto del manifiesto {name}; el artefacto ha cambiado tras guardarse")
    return digests
