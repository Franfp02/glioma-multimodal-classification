"""Acceso a la configuración YAML, a la raíz del proyecto y a las rutas declaradas en ``config_global.yaml``."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml

ROOT_DIR: Path = Path(__file__).resolve().parents[2]
CONFIG_DIR: Path = ROOT_DIR / "configs"

CONFIG_NAMES: tuple[str, ...] = ("global", "rnaseq", "wsi", "multimodal")


def load_config(name: str) -> dict[str, Any]:
    """Carga ``configs/config_<name>.yaml`` como diccionario.

    Args:
        name: Uno de ``global``, ``rnaseq``, ``wsi`` o ``multimodal``.

    Returns:
        Contenido del YAML.

    Raises:
        ValueError: Si ``name`` no es una configuración conocida.
    """
    if name not in CONFIG_NAMES:
        raise ValueError(f"Configuración desconocida '{name}'. Opciones: {CONFIG_NAMES}")
    with open(CONFIG_DIR / f"config_{name}.yaml", "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve_path(relative_path: str | Path) -> Path:
    """Resuelve una ruta relativa de ``config_global.yaml`` frente a ``ROOT_DIR``."""
    path = Path(relative_path)
    return path if path.is_absolute() else ROOT_DIR / path


def resolve_paths(root: Path, cfg_global: Optional[dict[str, Any]] = None) -> dict[str, Path]:
    """Convierte la sección ``paths`` de ``config_global.yaml`` en rutas absolutas bajo ``root``.

    Las rutas ya absolutas (por ejemplo ``paths.nas_root``) se conservan sin modificar.

    Args:
        root: Raíz de datos, resultados y registros (``ROOT_DIR`` o un directorio bajo ``scratch/`` en pruebas).
        cfg_global: Configuración global ya cargada; si se omite se lee ``config_global.yaml``.

    Returns:
        Diccionario ``{clave: ruta absoluta}``.
    """
    cfg_global = cfg_global if cfg_global is not None else load_config("global")
    return {key: Path(root) / value for key, value in cfg_global["paths"].items()}
