"""Bolsas WSI (*bags*) para el torneo MIL: tabla de láminas, ``Dataset`` sobre ``.npy`` y balanceo de clases.

* **Unidad de entrenamiento = lámina (WSI).** Cada ``<slide_id>.npy`` (``float16``, ``[K_n, 1536]``, salida de
  ``glioma.feature_extraction.h5_to_npy``) es una bolsa independiente que hereda la etiqueta molecular de su paciente.
  La unidad de evaluación (paciente) se resuelve fuera, promediando las probabilidades de sus láminas.
* **E/S:** el ``Dataset`` abre solo ``.npy`` con ``np.load(..., mmap_mode="r")`` (nunca ``h5py``: con ``num_workers > 0``
  HDF5 hereda *handles* por ``fork``). Se devuelve ``float16``; la conversión a ``float32`` se hace en la GPU.
* **Balanceo de clases (estrategia de CLAM, Lu et al., Nat Biomed Eng 2021):** si en la partición de entrenamiento la razón entre la
  clase más y menos frecuente (a nivel de lámina) supera ``imbalance_ratio_threshold``, se usa un
  ``torch.utils.data.WeightedRandomSampler`` con peso por lámina ``N / n_clase`` (inversamente proporcional a la frecuencia
  de su clase), ``replacement=True`` y ``N`` extracciones por época. Es un muestreo multinomial ponderado: las láminas de
  clases raras se repiten y las frecuentes se submuestrean, de modo que cada clase aporta en media la misma fracción de
  pasos por época. No se combina con pesos en la pérdida. Nota: al entrenar por lámina, los pacientes con varias láminas
  pesan más que los de una sola (limitación aceptada del diseño slide-level).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from glioma.utils.reproducibility import make_generator, seed_worker


def build_slide_table(counts_csv: Path, features_dir: Path, labels: pd.Series, patients: Sequence[str],
                      embedding_dim: int = 1536, validate: bool = True, stages: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Tabla de láminas de los ``patients`` con ruta al ``.npy``, nº de parches y etiqueta entera.

    Args:
        counts_csv: ``wsi_patch_counts.csv`` del pipeline (``patient_id, slide_id, n_patches, stage``).
        features_dir: Carpeta con ``<slide_id>.npy``.
        labels: Etiqueta entera por ``patient_id`` (índice = ``patient_id``).
        patients: Pacientes de interés (p. ej. solo ``split == 'train'``).
        embedding_dim: Dimensión esperada (1536 con H-optimus-0).
        validate: Comprueba que cada ``.npy`` existe, es ``float16``, tiene ``embedding_dim`` columnas y ``n_patches`` filas.
        stages: Si se indica, solo se conservan las láminas cuya etapa del pipeline (``stage``) esté en esta lista
            (excluye las láminas fallidas o sin embeddings antes de validar).

    Raises:
        ValueError: Si falta algún ``.npy`` o su cabecera no coincide con el registro del pipeline.
    """
    counts = pd.read_csv(counts_csv, dtype={"patient_id": str, "slide_id": str})
    if stages is not None:
        counts = counts[counts["stage"].isin(set(stages))]
    table = counts[counts["patient_id"].isin(set(patients))][["patient_id", "slide_id", "n_patches"]].copy()
    table["path"] = [str(Path(features_dir) / f"{s}.npy") for s in table["slide_id"]]
    table["label"] = table["patient_id"].map(labels).astype(int)
    table = table.sort_values(["patient_id", "slide_id"]).reset_index(drop=True)
    if validate:
        problems = []
        for row in table.itertuples():
            path = Path(row.path)
            if not path.exists():
                problems.append(f"{path.name}: falta el .npy")
                continue
            header = np.load(path, mmap_mode="r")
            if header.dtype != np.float16 or header.ndim != 2 or header.shape[1] != embedding_dim or header.shape[0] != row.n_patches:
                problems.append(f"{path.name}: {header.dtype}{header.shape} != float16({row.n_patches}, {embedding_dim})")
        if problems:
            raise ValueError(f"{len(problems)} embeddings inválidos, p. ej. {problems[:3]}")
    return table


class SlideBagDataset(Dataset):
    """Una lámina por elemento: ``(features float16 [K_n, D], etiqueta int64, posición en la tabla)``."""

    def __init__(self, table: pd.DataFrame) -> None:
        self.paths = table["path"].tolist()
        self.labels = table["label"].to_numpy(dtype=np.int64)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        features = np.load(self.paths[index], mmap_mode="r")             # memoria mapeada, solo lectura
        return torch.from_numpy(np.array(features)), torch.tensor(self.labels[index]), index


def balance_report(labels: Sequence[int], n_classes: int, threshold: float) -> dict[str, Any]:
    """Distribución de clases de la partición de entrenamiento (láminas) y decisión de activar el muestreo ponderado.

    Returns:
        ``counts``, ``frequencies``, ``imbalance_ratio`` (máx./mín. frecuencia) y ``weighted_sampling`` (``ratio > threshold``).
    """
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=n_classes)
    ratio = float(counts.max() / counts.min()) if counts.min() > 0 else float("inf")
    return {"counts": counts.tolist(), "frequencies": (counts / counts.sum()).round(4).tolist(),
            "imbalance_ratio": ratio, "threshold": float(threshold), "weighted_sampling": bool(ratio > threshold)}


def weighted_sampler(labels: Sequence[int], n_classes: int, seed: int) -> WeightedRandomSampler:
    """``WeightedRandomSampler`` al estilo CLAM: peso de cada lámina = ``N / n_clase`` (inverso de la frecuencia de su clase)."""
    labels = np.asarray(labels, dtype=int)
    counts = np.bincount(labels, minlength=n_classes).astype(float)
    weights = torch.as_tensor(len(labels) / counts[labels], dtype=torch.double)
    return WeightedRandomSampler(weights, num_samples=len(labels), replacement=True, generator=make_generator(seed))


def make_loader(dataset: Dataset, loader_cfg: dict[str, Any], sampler: Optional[Any] = None, seed: int = 42,
                persistent: Optional[bool] = None) -> DataLoader:
    """``DataLoader`` con 1 WSI por paso, ``pin_memory`` e inicialización determinista de workers (sección ``dataloader`` de ``config_wsi.yaml``).

    Args:
        dataset: Dataset de bolsas.
        loader_cfg: Sección ``dataloader`` (``batch_size``, ``num_workers``, ``pin_memory``, ``persistent_workers``).
        sampler: Sampler de entrenamiento; ``None`` recorre el dataset en orden (validación/test).
        seed: Semilla del generador del dataLoader.
        persistent: Sobrescribe ``persistent_workers`` (``False`` en dataLoaders de un solo uso).
    """
    workers = int(loader_cfg["num_workers"])
    keep = bool(loader_cfg.get("persistent_workers", False)) if persistent is None else persistent
    return DataLoader(dataset, batch_size=int(loader_cfg["batch_size"]), sampler=sampler, shuffle=False, num_workers=workers,
                      pin_memory=bool(loader_cfg.get("pin_memory", False)) and torch.cuda.is_available(),
                      persistent_workers=keep and workers > 0, worker_init_fn=seed_worker, generator=make_generator(seed))
