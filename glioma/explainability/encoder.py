"""Codificador H-optimus-0 (timm) y extracción de embeddings por lotes desde recortes de OpenSlide (sin Trident).

Cada parche se lee del NIVEL 0 (``P0`` px). En láminas de 40x (``P0 = 448``) el lote se reduce a 224 px con interpolación bicúbica
``antialias=True``; en 20x no se remuestrea. Normalización exacta de H-optimus-0; inferencia con ``torch.inference_mode`` y
``torch.autocast(cuda, float16)``.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from glioma.explainability.slide_io import PatchGeometry, SlideReader
from glioma.utils.reproducibility import make_generator, seed_worker

logger = logging.getLogger(__name__)
LOG_EVERY_SECONDS: float = 30.0


def load_hoptimus(encoder_cfg: dict[str, Any], device: torch.device) -> nn.Module:
    """``timm.create_model(hub_id, pretrained=True, init_values=..., dynamic_img_size=False)`` en ``eval()`` (requiere token HF o caché)."""
    import timm

    model = timm.create_model(encoder_cfg["hub_id"], pretrained=True, init_values=float(encoder_cfg["init_values"]), dynamic_img_size=False)
    return model.eval().to(device)


class PatchDataset(Dataset):
    """Recortes RGB ``uint8 [3, P0, P0]`` del nivel 0; el *handle* de la lámina se abre perezosamente en cada proceso/worker."""

    def __init__(self, reader_factory: Callable[[], SlideReader], coords: np.ndarray, patch_level0: int) -> None:
        self._factory, self._coords, self._p0 = reader_factory, np.asarray(coords, dtype=np.int64), int(patch_level0)
        self._reader: Optional[SlideReader] = None

    def __len__(self) -> int:
        return len(self._coords)

    def __getitem__(self, index: int) -> torch.Tensor:
        if self._reader is None:
            self._reader = self._factory()
        x, y = (int(v) for v in self._coords[index])
        tile = self._reader.read_region(x, y, self._p0, self._p0)
        return torch.from_numpy(np.ascontiguousarray(tile)).permute(2, 0, 1)


def preprocess(batch: torch.Tensor, geometry: PatchGeometry, mean: tuple[float, ...], std: tuple[float, ...]) -> torch.Tensor:
    """``uint8 [B, 3, P0, P0]`` -> ``float32 [B, 3, 224, 224]`` normalizado (reducción bicúbica con antialias si ``P0 != 224``)."""
    x = batch.float().div_(255.0)
    if geometry.needs_resize:
        x = F.interpolate(x, size=(geometry.input_px, geometry.input_px), mode="bicubic", antialias=True, align_corners=False).clamp_(0.0, 1.0)
    mean_t = torch.tensor(mean, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    return (x - mean_t) / std_t


def extract_embeddings(encoder: nn.Module, reader_factory: Callable[[], SlideReader], coords: np.ndarray, geometry: PatchGeometry,
                       encoder_cfg: dict[str, Any], extraction_cfg: dict[str, Any], device: torch.device, seed: int) -> np.ndarray:
    """Embeddings ``float16 [M, D]`` de los parches ``coords`` (orden conservado).

    Raises:
        ValueError: Si no hay parches o el codificador devuelve una dimensión distinta de ``embedding_dim`` o valores no finitos.
    """
    n, dim = len(coords), int(encoder_cfg["embedding_dim"])
    if n == 0:
        raise ValueError("No hay parches que codificar")
    mean, std = tuple(encoder_cfg["mean"]), tuple(encoder_cfg["std"])
    workers = int(extraction_cfg["num_workers"])
    loader = DataLoader(PatchDataset(reader_factory, coords, geometry.patch_level0), batch_size=int(extraction_cfg["batch_size"]), shuffle=False,
                        num_workers=workers, pin_memory=device.type == "cuda", worker_init_fn=seed_worker if workers else None,
                        generator=make_generator(seed), prefetch_factor=4 if workers else None)
    out = np.zeros((n, dim), dtype=np.float16)
    done, started, last_log = 0, time.perf_counter(), time.perf_counter()
    min_rate, warned = float(extraction_cfg.get("min_expected_patches_per_s", 0.0)), False
    logger.info("Codificando %d parches (P0=%d px -> %d px, lote %d, %d workers, %s)", n, geometry.patch_level0, geometry.input_px,
                loader.batch_size, workers, device)
    with torch.inference_mode():
        for batch in loader:
            x = preprocess(batch.to(device, non_blocking=True), geometry, mean, std)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                z = encoder(x)
            if z.ndim != 2 or z.shape[1] != dim:
                raise ValueError(f"El codificador devolvió {tuple(z.shape)}; se esperaba [B, {dim}]")
            z = z.float().cpu().numpy()
            if not np.isfinite(z).all():
                raise ValueError(f"Embeddings no finitos en el lote que termina en el parche {done + len(z)}")
            out[done:done + len(z)] = z.astype(np.float16)
            done += len(z)
            if time.perf_counter() - last_log >= LOG_EVERY_SECONDS:
                rate = done / (time.perf_counter() - started)
                logger.info("  %d / %d parches (%.1f %%) | %.1f parches/s | ETA %.1f min", done, n, 100 * done / n, rate, (n - done) / rate / 60)
                last_log = time.perf_counter()
                if not warned and rate < min_rate:
                    warned = True
                    logger.warning("Rendimiento muy bajo (%.1f < %.1f parches/s): el cuello de botella NO es la lectura de parches (>500 parches/s) sino la GPU. "
                                   "Revisa 'nvidia-smi -q -d CLOCK,PERFORMANCE' (¿'System is not in ready state'?) y que no haya otros procesos en la GPU", rate, min_rate)
    if done != n:
        raise RuntimeError(f"Se codificaron {done} parches y se esperaban {n}")
    logger.info("Codificación terminada: %d parches en %.1f s", done, time.perf_counter() - started)
    return out
