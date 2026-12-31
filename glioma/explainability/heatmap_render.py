"""Coloreado y superposición directa de los mapas de calor sobre el H&E (sin texto; solo el recuadro opcional del ROI): atención y Grad-CAM multiclase.

Los valores guardados en los ``.npz`` NO cambian; aquí solo se decide cómo se pintan:

* **Superposición directa:** todos los píxeles con parches (``patch_count > 0``) se mezclan con opacidad UNIFORME ``alpha`` (0.50) sobre el H&E, sin suavizado:
  la rejilla de parches queda nítida y se ve la textura nuclear a través del mapa, también donde ``p`` ronda ``1/C``.
* **Máscara tisular HEST (opcional, solo ``--mode wsi``):** con ``heatmap.clip_to_geojson`` el mapa se recorta al contorno del ``.geojson`` (``tissue_mask.canvas_tissue_mask``: exterior 1,
  huecos y fisuras 0); fuera de él queda el fondo de cristal.
* **Atención** (``q`` en ``[0, 1]``): ``viridis``. **Grad-CAM**: ``cobalt_gold`` (azul cobalto / blanco / ámbar) con ``TwoSlopeNorm(vmin, 1/C, vmax)``, escala adaptativa simétrica por lámina
  (:func:`resolve_gradcam_scale`: ``1/C -+ delta_global``) salvo que se sobrescriba manualmente. Nunca se aplican percentiles ni Min-Max sobre ``p``.
* **Recuadro del ROI** (mapas WSI): última capa, doble borde concéntrico ``#0F172A`` (3 px) + ``#FFFFFF`` (1.5 px) con bordes suavizados.
El coloreado y la mezcla se hacen por bloques de filas para no multiplicar la memoria en lienzos grandes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # noqa: E402  (servidor SSH sin pantalla)
import numpy as np
from matplotlib.colors import TwoSlopeNorm, to_rgb

from glioma.explainability.palettes import attention_rgb, gradcam_rgb

ROW_BLOCK: int = 1024


def overlay_mask(tissue: np.ndarray, geo_mask: np.ndarray, heatmap_cfg: dict[str, Any]) -> np.ndarray:
    """Píxeles que se pintan: ``patch_count > 0`` (y dentro del contorno HEST si ``heatmap.clip_to_geojson``).

    Raises:
        ValueError: Si ``tissue`` y ``geo_mask`` no tienen la misma forma.
    """
    if tissue.shape != geo_mask.shape:
        raise ValueError(f"tissue {tissue.shape} y geo_mask {geo_mask.shape} deben coincidir")
    return tissue & geo_mask if bool(heatmap_cfg.get("clip_to_geojson", True)) else tissue


def compose(base_rgb: np.ndarray, color_fn: Callable[[slice], np.ndarray], paint: np.ndarray, alpha: float) -> np.ndarray:
    """H&E ``uint8 [H, W, 3]`` con la capa de color mezclada con opacidad uniforme ``alpha`` donde ``paint``.

    ``color_fn(rows)`` devuelve el color RGB ``float32 [r, W, 3]`` (0-255) del bloque de filas ``rows``.

    Raises:
        ValueError: Si las formas no coinciden o ``alpha`` no está en ``[0, 1]``.
    """
    if base_rgb.shape[:2] != paint.shape or not 0.0 <= alpha <= 1.0:
        raise ValueError(f"H&E {base_rgb.shape[:2]}, máscara {paint.shape} o alpha={alpha} inválidos")
    out = np.empty_like(base_rgb)
    for start in range(0, paint.shape[0], ROW_BLOCK):
        rows = slice(start, start + ROW_BLOCK)
        weight = (alpha * paint[rows]).astype(np.float32)[..., None]
        out[rows] = np.clip(np.rint(base_rgb[rows].astype(np.float32) * (1.0 - weight) + color_fn(rows) * weight), 0, 255).astype(np.uint8)
    return out


def render_attention(base_rgb: np.ndarray, quantile_map: np.ndarray, tissue: np.ndarray, geo_mask: np.ndarray, heatmap_cfg: dict[str, Any]) -> np.ndarray:
    """Mapa de calor de atención (``attention_cmap``, ``viridis``) con ``alpha`` uniforme; ``tissue`` = ``patch_count > 0`` y ``geo_mask`` = contorno HEST en el lienzo."""
    return compose(base_rgb, lambda rows: attention_rgb(quantile_map[rows], heatmap_cfg["attention_cmap"]), overlay_mask(tissue, geo_mask, heatmap_cfg),
                   float(heatmap_cfg["alpha"]))


@dataclass(frozen=True)
class GradcamScale:
    """Escala del Grad-CAM: ``TwoSlopeNorm(vmin, vcenter, vmax)`` y umbral informativo ``tau`` (``delta_global`` de la bolsa de referencia; no altera el color, solo la estadística de señal apreciable)."""

    vmin: float
    vcenter: float
    vmax: float
    tau: float
    delta_global: float
    adaptive: bool

    def norm(self) -> TwoSlopeNorm:
        """Normalización con el valor neutro exactamente en el centro del colormap."""
        return TwoSlopeNorm(vcenter=self.vcenter, vmin=self.vmin, vmax=self.vmax)


def resolve_gradcam_scale(gradcam_cfg: dict[str, Any], delta_global: float, n_classes: int) -> GradcamScale:
    """Escala de ``heatmap.gradcam``: adaptativa (``1/C -+ delta_global``) si ``vmin``/``vmax`` son ``null``; ``tau = tau_fraction * delta`` si es ``null``.

    Raises:
        ValueError: Si solo uno de ``vmin``/``vmax`` está fijado, no se cumple ``vmin < 1/C < vmax`` o ``delta_global``/``tau`` no son positivos.
    """
    neutral = 1.0 / n_classes
    vmin, vmax, tau = (gradcam_cfg.get(k) for k in ("vmin", "vmax", "tau"))
    if (vmin is None) != (vmax is None):
        raise ValueError("vmin y vmax deben fijarse a la vez (o ambos null para la escala adaptativa)")
    adaptive = vmin is None
    if delta_global <= 0.0 and (adaptive or tau is None):
        raise ValueError(f"delta_global={delta_global} debe ser positivo")
    lo, hi = (neutral - delta_global, neutral + delta_global) if adaptive else (float(vmin), float(vmax))
    if not lo < neutral < hi:
        raise ValueError(f"Se exige vmin < 1/C < vmax; recibido {lo}, {neutral:.4f}, {hi}")
    used_tau: Optional[float] = float(tau) if tau is not None else float(gradcam_cfg["tau_fraction"]) * delta_global
    if used_tau < 0.0:
        raise ValueError(f"tau={used_tau} no puede ser negativo")
    return GradcamScale(lo, neutral, hi, used_tau, float(delta_global), adaptive)


def render_gradcam(base_rgb: np.ndarray, maps: np.ndarray, class_index: int, tissue: np.ndarray, geo_mask: np.ndarray, scale: GradcamScale,
                   heatmap_cfg: dict[str, Any]) -> tuple[np.ndarray, float]:
    """Mapa de calor Grad-CAM (``gradcam.cmap``, ``cobalt_gold`` centrada en ``1/C``) de la clase ``class_index`` con ``alpha`` uniforme.

    Devuelve la imagen y la fracción de píxeles pintados con señal apreciable, ``|p - 1/C| >= tau`` (estadística del ``summary.json``).

    Raises:
        ValueError: Si ``class_index`` está fuera de rango o ``scale`` no es coherente con ``C``.
    """
    n_classes = maps.shape[0]
    if not 0 <= class_index < n_classes:
        raise ValueError(f"class_index={class_index} fuera de 0..{n_classes - 1}")
    if not np.isclose(scale.vcenter, 1.0 / n_classes) or not scale.vmin < scale.vcenter < scale.vmax:
        raise ValueError(f"Escala incoherente con C={n_classes}: {scale}")
    norm, values, paint = scale.norm(), maps[class_index], overlay_mask(tissue, geo_mask, heatmap_cfg)
    image = compose(base_rgb, lambda rows: gradcam_rgb(np.ma.filled(norm(values[rows]), 0.5), heatmap_cfg["gradcam"]["cmap"]), paint, float(heatmap_cfg["alpha"]))
    return image, float((paint & (np.abs(values - scale.vcenter) >= scale.tau)).sum() / max(int(paint.sum()), 1))


def _band(shape: tuple[int, int], box: Sequence[float], width: float) -> np.ndarray:
    """Cobertura ``[0, 1]`` (``float32``) de un trazo de ``width`` px centrado en el contorno del rectángulo ``box``, con bordes suavizados de 1 px."""
    x1, y1, x2, y2 = (float(v) for v in box)
    ys, xs = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    dist = np.maximum(np.abs(xs + 0.5 - (x1 + x2) / 2) - (x2 - x1) / 2, np.abs(ys + 0.5 - (y1 + y2) / 2) - (y2 - y1) / 2)    # distancia con esquinas rectas
    return np.clip(width / 2 + 0.5 - np.abs(dist), 0.0, 1.0).astype(np.float32)


def draw_roi_box(image: np.ndarray, box: Sequence[float], box_cfg: dict[str, Any]) -> np.ndarray:
    """Copia de ``image`` con el recuadro del ROI como ÚLTIMA capa: trazo exterior oscuro (3 px) y trazo interior blanco (1.5 px), concéntricos y suavizados.

    Args:
        image: ``uint8 [H, W, 3]`` ya renderizada.
        box: ``[x1, y1, x2, y2]`` en píxeles del LIENZO (el ROI de nivel 0 dividido por las escalas del lienzo).
        box_cfg: ``outer_color``, ``inner_color``, ``outer_px`` e ``inner_px`` (``heatmap.roi_box``).
    """
    out = image.astype(np.float32)
    for color, width in ((box_cfg["outer_color"], float(box_cfg["outer_px"])), (box_cfg["inner_color"], float(box_cfg["inner_px"]))):
        cover = _band(image.shape[:2], box, width)[..., None]
        out = out * (1.0 - cover) + np.array(to_rgb(color), dtype=np.float32) * 255.0 * cover
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
