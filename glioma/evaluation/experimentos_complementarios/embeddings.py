"""Vectores promedio (*mean pooling*) de los embeddings de parche de H-optimus-0 por lámina y por paciente, con caché en ``scratch/``.

Solo se abren los ``.npy`` (``float16``, ``[K_n, 1536]``) con ``np.load(..., mmap_mode="r")`` y se acumula la suma en ``float64`` por bloques
de filas (sin cargar la lámina entera). El promedio de un paciente es la media NO ponderada de los promedios de sus láminas, de modo que
cada lámina pesa igual, como en la agregación de probabilidades por paciente del ABMIL.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from glioma.data.final_cohort import VALID_STAGES
from glioma.data.wsi_bags import build_slide_table
from glioma.evaluation.experimentos_complementarios.common import ExperimentContext

logger = logging.getLogger(__name__)
CHUNK_ROWS = 8192
CACHE_NAME = "slide_mean_embeddings.npz"


def mean_of_slide(path: str) -> tuple[np.ndarray, int]:
    """Media por columna (``float64``) de un ``.npy`` de embeddings leído por bloques y su número de parches."""
    features = np.load(path, mmap_mode="r")
    total = np.zeros(features.shape[1], dtype=np.float64)
    for start in range(0, features.shape[0], CHUNK_ROWS):
        total += features[start:start + CHUNK_ROWS].astype(np.float32).sum(axis=0, dtype=np.float64)
    return total / features.shape[0], int(features.shape[0])


def load_slide_means(ctx: ExperimentContext, n_threads: int = 16) -> tuple[pd.DataFrame, np.ndarray]:
    """Tabla de láminas válidas (``slide_id, patient_id, n_patches``) y matriz de medias ``n_láminas x 1536`` (``float32``), con caché en disco."""
    cache = ctx.scratch / CACHE_NAME
    table = build_slide_table(ctx.paths["wsi_patch_counts"], ctx.paths["wsi_features_cache"], ctx.patients["y"], list(ctx.patients.index), 1536,
                              validate=True, stages=VALID_STAGES)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if list(data["slide_ids"]) == table["slide_id"].tolist() and list(data["n_patches"]) == table["n_patches"].tolist():
                logger.info("Medias por lámina leídas de la caché %s", cache)
                return table, data["means"]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        results = list(pool.map(mean_of_slide, table["path"].tolist()))
    means = np.vstack([r[0] for r in results]).astype(np.float32)
    if [r[1] for r in results] != table["n_patches"].tolist():
        raise ValueError("El número de parches leído no coincide con wsi_patch_counts.csv")
    np.savez(cache, slide_ids=table["slide_id"].to_numpy(dtype=str), n_patches=table["n_patches"].to_numpy(), means=means)
    logger.info("Medias de %d láminas calculadas en %.0f s", len(table), time.perf_counter() - t0)
    return table, means


def patient_means(ctx: ExperimentContext) -> tuple[pd.DataFrame, np.ndarray]:
    """Vector promedio por paciente (media de los promedios de sus láminas) y tabla de pacientes alineada; verifica que todos tienen láminas."""
    table, means = load_slide_means(ctx)
    frame = pd.DataFrame(means, index=table["patient_id"].to_numpy())
    pooled = frame.groupby(level=0).mean()
    missing = sorted(set(ctx.patients.index) - set(pooled.index))
    if missing:
        raise ValueError(f"{len(missing)} pacientes sin láminas válidas, p. ej. {missing[:3]}")
    counts = table.groupby("patient_id").size()
    info = ctx.patients.join(counts.rename("n_slides"))
    return info.loc[pooled.index], pooled.to_numpy(dtype=np.float64)


def cache_path(ctx: ExperimentContext) -> Path:
    """Ruta de la caché de medias por lámina."""
    return ctx.scratch / CACHE_NAME
