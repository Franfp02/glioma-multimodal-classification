"""Registro de reproducibilidad y trazabilidad de un análisis de torneo (transcriptómico o histopatológico).

El documento ``<prefix>_provenance.json`` reúne la información necesaria para auditar los resultados.

* Semillas y suma de verificación de las particiones congeladas, junto con la suma de verificación de la cohorte de desarrollo.
* Parámetros de la configuración con los que se generaron los *checkpoints* (secciones indicadas por quien llama).
* Suma de verificación SHA-256 de otros ficheros de entrada congelados (por ejemplo, las particiones de validación interna).
* Versiones de las bibliotecas del entorno.
* Suma de verificación SHA-256 de cada *checkpoint* y de cada tabla, figura y resumen producidos por el análisis.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from glioma.utils.atomic_io import write_json_atomic
from glioma.utils.integrity import file_sha256, text_sha256
from glioma.utils.model_io import environment_versions

CONFIG_SECTIONS: tuple[str, ...] = ("preprocessing", "stabl", "literature_subpanels", "classifiers", "rnaseq_tournament")


def _library_version(name: str) -> Optional[str]:
    """Versión instalada de una biblioteca, o ``None`` si no está disponible."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def checkpoint_digest(ckpt_dir: Path, base: Path) -> dict[str, Any]:
    """Número de *checkpoints* JSON y suma de verificación global calculada sobre el SHA-256 de cada archivo ordenado por ruta.

    El directorio se expresa respecto a ``base`` para que el registro no contenga rutas absolutas del usuario.
    """
    files = sorted(Path(ckpt_dir).glob("p*/*.json"))
    lines = [f"{f.relative_to(ckpt_dir).as_posix()}|{file_sha256(f)}" for f in files]
    try:
        directory = Path(ckpt_dir).relative_to(base).as_posix()
    except ValueError:
        directory = Path(ckpt_dir).name
    return {"directory": directory, "n_files": len(files), "sha256": text_sha256(lines)}


def file_entries(files: Iterable[Path], base: Path) -> dict[str, dict[str, Any]]:
    """Tamaño y SHA-256 de cada archivo, con la clave expresada como ruta relativa a ``base``."""
    return {Path(f).relative_to(base).as_posix(): {"sha256": file_sha256(f), "bytes": Path(f).stat().st_size}
            for f in sorted(Path(f) for f in files)}


def write_provenance(path: Path, prefix: str, cfg: Mapping[str, Any], global_cfg: Mapping[str, Any], ckpt_dir: Path,
                     outputs: Iterable[Path], base: Path, manifest: Optional[Mapping[str, Any]] = None,
                     sections: Sequence[str] = CONFIG_SECTIONS, inputs: Optional[Mapping[str, Path]] = None) -> Path:
    """Escribe el registro de reproducibilidad del análisis.

    Args:
        path: Ruta del JSON de salida.
        prefix: Prefijo de las salidas del análisis (distingue el tipo de ruido).
        cfg: Configuración de la modalidad analizada (``config_rnaseq.yaml`` o ``config_wsi.yaml``).
        global_cfg: Configuración de ``config_global.yaml``.
        ckpt_dir: Directorio de *checkpoints* del torneo analizado.
        outputs: Archivos producidos por el análisis.
        base: Directorio respecto al cual se expresan las rutas relativas de ``outputs``.
        manifest: Manifiesto de particiones congeladas, si está disponible.
        sections: Secciones de ``cfg`` que se copian al registro.
        inputs: Ficheros de entrada congelados cuya suma de verificación SHA-256 se registra (se omiten los inexistentes).

    Returns:
        Ruta del documento escrito.
    """
    run_config = Path(ckpt_dir) / "run_config.json"
    record: dict[str, Any] = {
        "prefix": prefix,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {**environment_versions(), "stabl": _library_version("stabl"), "statsmodels": _library_version("statsmodels"),
                        "scipy": _library_version("scipy")},
        "seeds": {"master_seed": global_cfg["reproducibility"]["master_seed"],
                  "n_tournament_partitions": global_cfg["reproducibility"]["n_tournament_partitions"],
                  "child_seeds": manifest["child_seeds"] if manifest else None},
        "partitions": ({"cohort_sha256": manifest["cohort_sha256"], "n_patients": manifest["n_patients"],
                        "sha256": text_sha256([json.dumps(p, sort_keys=True) for p in manifest["partitions"]])}
                       if manifest else None),
        "configuration": {section: cfg[section] for section in sections if section in cfg},
        "inputs": {name: {"sha256": file_sha256(Path(f))} for name, f in (inputs or {}).items() if Path(f).exists()},
        "statistical_testing": global_cfg["statistical_testing"],
        "run_signature": json.loads(run_config.read_text(encoding="utf-8")) if run_config.exists() else None,
        "checkpoints": checkpoint_digest(ckpt_dir, base),
        "outputs": file_entries(outputs, base),
    }
    return write_json_atomic(record, path)
