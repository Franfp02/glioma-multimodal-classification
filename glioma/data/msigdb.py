"""Conjuntos de genes de MSigDB (Hallmark y GO BP) leídos de archivos ``.gmt`` locales con versión y SHA-256 fijados en la configuración.

Los ``.gmt`` (símbolos HGNC, release ``msigdb_release``) se descargan una sola vez del sitio abierto del Broad y se guardan en
``paths.msigdb_dir``; así el análisis no depende de la red ni de un paquete de R que descargue otra versión. Una discrepancia de SHA-256
detiene la ejecución.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from glioma.utils.integrity import file_sha256


def read_gmt(path: Path) -> pd.DataFrame:
    """Lee un ``.gmt`` y devuelve una fila ``term``/``gene`` por pertenencia (sin duplicados)."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        fields = line.rstrip("\n").split("\t")
        if len(fields) > 2 and fields[0]:
            rows += [(fields[0], gene) for gene in fields[2:] if gene]
    return pd.DataFrame(rows, columns=["term", "gene"]).drop_duplicates().reset_index(drop=True)


def load_collections(directory: Path, gsea_cfg: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """Colecciones de ``gsea.msigdb_collections`` verificadas por SHA-256.

    Raises:
        FileNotFoundError: Si falta algún ``.gmt``.
        ValueError: Si el SHA-256 de un archivo no coincide con el de la configuración.
    """
    out = {}
    for name, spec in gsea_cfg["msigdb_collections"].items():
        path = Path(directory) / spec["file"]
        if not path.exists():
            raise FileNotFoundError(f"{path}: descarga {spec['file']} de MSigDB {gsea_cfg['msigdb_release']} (data.broadinstitute.org/gsea-msigdb)")
        digest = file_sha256(path)
        if digest != spec["sha256"]:
            raise ValueError(f"{path}: SHA-256 {digest} distinto del fijado en la configuración ({spec['sha256']})")
        out[name] = read_gmt(path)
    return out
