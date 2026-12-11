"""Sumas de verificación SHA-256 de archivos y de texto, compartidas por la trazabilidad de datos, particiones y modelos."""

from __future__ import annotations

import hashlib
from pathlib import Path

CHUNK_BYTES: int = 1 << 20


def file_sha256(path: Path, chunk: int = CHUNK_BYTES) -> str:
    """Calcula el SHA-256 de un archivo mediante lectura por bloques.

    Args:
        path: Archivo a resumir.
        chunk: Tamaño del bloque de lectura en bytes.

    Returns:
        Resumen hexadecimal de 64 caracteres.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def text_sha256(lines: list[str]) -> str:
    """Calcula el SHA-256 de una lista de líneas unidas por saltos de línea (codificación UTF-8).

    Args:
        lines: Líneas ya ordenadas por el llamador, de modo que la suma de verificación no dependa del orden de entrada.

    Returns:
        Resumen hexadecimal de 64 caracteres.
    """
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
