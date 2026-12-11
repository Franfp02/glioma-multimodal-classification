"""Conversión de embeddings de Trident (HDF5) a NumPy ``.npy`` ``float16`` con ``mmap``.

Decisión de diseño (documentada en README.md, .cursorrules y config_wsi.yaml):

* Trident solo exporta ``.h5`` o ``.pt`` (``saveas``): ``data/wsi_cache/trident_patches/.../
  features_hoptimus0/<slide_id>.h5`` con los datasets ``features`` ``[N, 1536]`` y ``coords``
  ``[N, 2]``.
* Con ``DataLoader(num_workers > 0)``, abrir HDF5 desde varios procesos provoca bloqueos y
  corrupción de *file handles* heredados por ``fork``. ``.npy`` + ``np.load(mmap_mode="r")``
  permite lecturas concurrentes sin estado compartido y paginación diferida desde disco.
* Se guarda ``float16`` (mitad de espacio; los embeddings de H-optimus-0 ya se calculan en
  fp16) y se verifica que la conversión no genere ``inf``/``NaN``.

Salida por slide en ``data/wsi_cache/h_optimus_0_features/``:
``<slide_id>.npy`` (``float16 [N, D]``) y ``<slide_id>_coords.npy`` (``int64 [N, 2]``).
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
from tqdm import tqdm

from glioma.utils.atomic_io import atomic_path
from glioma.utils.config import load_config, resolve_path

# Los YAML se leen una sola vez, al importar el módulo (nunca dentro de funciones que se llaman
# por cada slide/batch, p. ej. desde Dataset.__getitem__ en los workers del DataLoader).
_FEATURE_CFG: dict = load_config("wsi")["feature_extraction"]
COORDS_SUFFIX: str = _FEATURE_CFG["storage"]["coords_suffix"]
MANIFEST_NAME: str = _FEATURE_CFG["storage"]["manifest_file"]
EMBEDDING_DIM: int = _FEATURE_CFG["embedding_dim"]
PRECISION: str = _FEATURE_CFG["precision"]
MMAP_MODE: str = _FEATURE_CFG["mmap_mode"]
FEATURES_DIR: Path = resolve_path(load_config("global")["paths"]["wsi_features_cache"])


def _atomic_save(path: Path, array: np.ndarray) -> None:
    """Guarda ``array`` en ``path`` de forma atómica (sin ficheros ``.npy`` truncados)."""
    with atomic_path(path) as tmp_path, open(tmp_path, "wb") as fh:
        np.save(fh, array)


def convert_h5_to_npy(
    h5_path: Path,
    out_dir: Path,
    embedding_dim: int = EMBEDDING_DIM,
    dtype: str = PRECISION,
    overwrite: bool = False,
) -> dict[str, object]:
    """Convierte el H5 de features de un slide a ``.npy`` (+ coordenadas).

    Args:
        h5_path: Fichero ``<slide_id>.h5`` generado por Trident.
        out_dir: Carpeta destino (``paths.wsi_features_cache``).
        embedding_dim: Dimensión esperada del embedding (1536 para H-optimus-0).
        dtype: Tipo de almacenamiento (``float16``).
        overwrite: Reescribe si el ``.npy`` ya existe.

    Returns:
        Fila de manifiesto: ``slide_id``, ``status``, ``n_patches``, ``embedding_dim``.

    Raises:
        ValueError: Si la forma no es ``[N, embedding_dim]`` o la conversión genera valores no finitos.
    """
    slide_id = h5_path.stem
    npy_path = out_dir / f"{slide_id}.npy"
    row: dict[str, object] = {"slide_id": slide_id, "status": "", "n_patches": 0, "embedding_dim": embedding_dim}
    if npy_path.exists() and not overwrite:
        row["status"] = "skipped_exists"
        row["n_patches"] = int(np.load(npy_path, mmap_mode="r").shape[0])
        return row

    with h5py.File(h5_path, "r") as fh:
        features = fh["features"][:]
        coords = fh["coords"][:] if "coords" in fh else None

    if features.ndim != 2 or features.shape[0] == 0:
        row["status"] = "skipped_empty"  # slide sin parches de tejido
        return row
    if features.shape[1] != embedding_dim:
        raise ValueError(f"{slide_id}: dimensión {features.shape[1]} != esperada {embedding_dim}")

    converted = features.astype(dtype)
    if not np.isfinite(converted).all():
        raise ValueError(f"{slide_id}: la conversión a {dtype} produjo valores no finitos")

    out_dir.mkdir(parents=True, exist_ok=True)
    if coords is not None:
        _atomic_save(out_dir / f"{slide_id}{COORDS_SUFFIX}.npy", coords.astype(np.int64))
    _atomic_save(npy_path, np.ascontiguousarray(converted))  # .npy el último: marca slide completo
    row.update(status="converted", n_patches=int(converted.shape[0]))
    return row


def convert_directory(
    h5_dir: Path,
    out_dir: Optional[Path] = None,
    overwrite: bool = False,
) -> list[dict[str, object]]:
    """Convierte todos los ``*.h5`` de ``h5_dir`` y escribe ``conversion_manifest.csv``.

    Args:
        h5_dir: Carpeta ``features_hoptimus0`` de Trident.
        out_dir: Destino; por defecto ``paths.wsi_features_cache`` de ``config_global.yaml``.
        overwrite: Reescribe ``.npy`` existentes.

    Returns:
        Filas del manifiesto (una por slide).
    """
    out_dir = out_dir or FEATURES_DIR
    rows = [
        convert_h5_to_npy(p, out_dir, overwrite=overwrite)
        for p in tqdm(sorted(Path(h5_dir).glob("*.h5")), desc="H5 -> NPY")
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / MANIFEST_NAME, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["slide_id", "status", "n_patches", "embedding_dim"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def load_features_mmap(slide_id: str, features_dir: Optional[Path] = None) -> np.ndarray:
    """Abre ``<slide_id>.npy`` con ``mmap_mode`` de ``config_wsi.yaml`` (``"r"``, solo lectura).

    Seguro para ``DataLoader(num_workers > 0)``: cada worker abre su propio mapeo.
    """
    return np.load((features_dir or FEATURES_DIR) / f"{slide_id}.npy", mmap_mode=MMAP_MODE)
