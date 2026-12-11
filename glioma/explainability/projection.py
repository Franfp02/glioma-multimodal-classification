"""Proyecciones PCA y UMAP de los embeddings de lámina (descriptivas, sin etiquetas; 2 componentes)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ``umap``/``numba`` necesitan un directorio de caché escribible (falla en entornos con site-packages de solo lectura).
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "numba_cache_glioma"))


def standardize(x: np.ndarray) -> np.ndarray:
    """Z-score por dimensión (las dimensiones constantes quedan en 0)."""
    return StandardScaler().fit_transform(x)


def run_pca(x: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``(scores [N, 2], fracción de varianza explicada [2])`` de PC1 y PC2."""
    pca = PCA(n_components=2, svd_solver="full", random_state=seed)
    return pca.fit_transform(x), pca.explained_variance_ratio_


def umap_neighbors(n_samples: int, cfg: dict[str, Any]) -> int:
    """``n_neighbors = clip(round(sqrt(N)), min, max)``, siempre ``<= N - 1``."""
    value = int(np.clip(round(float(np.sqrt(n_samples))), int(cfg["n_neighbors_min"]), int(cfg["n_neighbors_max"])))
    return max(2, min(value, n_samples - 1))


def run_umap(x: np.ndarray, seed: int, cfg: dict[str, Any]) -> tuple[np.ndarray, int]:
    """``(coordenadas [N, 2], n_neighbors usado)`` con ``random_state = seed`` (un solo hilo: resultado determinista).

    Raises:
        ValueError: Si hay menos de 4 muestras.
    """
    if x.shape[0] < 4:
        raise ValueError(f"UMAP necesita >= 4 muestras, no {x.shape[0]}")
    import umap  # importación diferida: arranca numba y es lenta

    neighbors = umap_neighbors(x.shape[0], cfg)
    reducer = umap.UMAP(n_components=2, n_neighbors=neighbors, min_dist=float(cfg["min_dist"]), metric=cfg["metric"], random_state=seed, n_jobs=1)
    return np.asarray(reducer.fit_transform(x)), neighbors
