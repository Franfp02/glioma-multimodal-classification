"""Ensamblado de la matriz de conteos crudos (STAR-Counts de GDC) y E/S Parquet con protección del conjunto de prueba independiente.

Orientación en disco: **genes x muestras** (columna ``gene_id`` + una columna ``int32`` por ``sample_id``), comprimida
con ZSTD. Es la orientación nativa de los archivos de GDC, con una muestra = una columna y permite leer solo un 
subconjunto de muestras sin cargar el resto.
"""

from __future__ import annotations

import logging
import os
import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from glioma.utils.integrity import file_sha256

logger = logging.getLogger(__name__)

ANNOTATION_COLUMNS = ("gene_id", "gene_name", "gene_type")
SUMMARY_ROW_PREFIX = "N_"            # N_unmapped, N_multimapping, N_noFeature, N_ambiguous (no son genes)


class BlindTestOverwriteError(RuntimeError):
    """Se intentó reescribir ``counts_test_raw.parquet`` con contenido distinto al ya congelado."""


def _count_comment_lines(path: Path) -> int:
    """Número de líneas iniciales de comentario (``# gene-model: GENCODE v36``)."""
    n_comments = 0
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith("#"):
                break
            n_comments += 1
    return n_comments


def read_star_counts(path: Path, counts_column: str = "unstranded") -> pd.DataFrame:
    """Lee un TSV ``augmented_star_gene_counts`` y descarta las filas resumen ``N_*``.

    Returns:
        DataFrame con ``gene_id``, ``gene_name``, ``gene_type`` y ``counts`` (int64).
    """
    frame = pd.read_csv(path, sep="\t", skiprows=_count_comment_lines(path),
                        usecols=[*ANNOTATION_COLUMNS, counts_column])
    frame = frame[~frame["gene_id"].str.startswith(SUMMARY_ROW_PREFIX)]
    frame = frame.rename(columns={counts_column: "counts"}).reset_index(drop=True)
    frame["counts"] = frame["counts"].astype(np.int64)
    return frame


def assemble_counts_matrix(files: Sequence[Path], sample_ids: Sequence[str], counts_column: str = "unstranded",
                           n_workers: int = 8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Une los conteos de todas las muestras en una matriz genes x muestras (``int32``).

    La anotación (``gene_name``, ``gene_type``) se toma del primer archivo; el orden de ``gene_id`` se verifica en
    todos los archivos (si difiere en alguno se detiene la ejecución: nunca se reordena automáticamente).

    Returns:
        (matriz indexada por ``gene_id`` con una columna por ``sample_id``, anotación indexada por ``gene_id``).
    """
    if len(files) != len(sample_ids) or len(set(sample_ids)) != len(sample_ids):
        raise ValueError("files y sample_ids deben tener la misma longitud y sample_ids debe ser único")
    with ThreadPoolExecutor(max_workers=max(1, n_workers)) as pool:
        frames = list(pool.map(lambda p: read_star_counts(p, counts_column), files))
    reference = frames[0]
    for sample_id, frame in zip(sample_ids, frames):
        if not np.array_equal(frame["gene_id"].to_numpy(), reference["gene_id"].to_numpy()):
            raise ValueError(f"El orden/conjunto de genes de {sample_id} difiere del primer archivo")
    values = np.column_stack([f["counts"].to_numpy() for f in frames]).astype(np.int32)
    matrix = pd.DataFrame(values, index=pd.Index(reference["gene_id"], name="gene_id"), columns=list(sample_ids))
    annotation = reference[list(ANNOTATION_COLUMNS)].set_index("gene_id")
    logger.info("Matriz ensamblada: %d genes x %d muestras (columna '%s')", *matrix.shape, counts_column)
    return matrix, annotation


def write_counts_parquet(matrix: pd.DataFrame, path: Path, compression: str = "zstd",
                         compression_level: int = 9) -> None:
    """Escribe una matriz genes x muestras en Parquet (columna ``gene_id`` + muestras)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = matrix.copy()
    out.index.name = "gene_id"
    out.reset_index().to_parquet(path, engine="pyarrow", compression=compression,
                                 compression_level=compression_level, index=False)


def read_counts_parquet(path: Path, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Lee una matriz genes x muestras escrita por :func:`write_counts_parquet` (indexada por ``gene_id``)."""
    cols = None if columns is None else ["gene_id", *columns]
    return pd.read_parquet(path, engine="pyarrow", columns=cols).set_index("gene_id")


def write_blind_test_parquet(matrix: pd.DataFrame, path: Path, compression: str = "zstd",
                             compression_level: int = 9, read_only: bool = True) -> str:
    """Congela ``counts_test_raw.parquet``: se escribe una vez, queda de solo lectura y nunca se sobrescribe.

    Si el archivo ya existe y el nuevo contenido es idéntico (mismo SHA-256) se deja intacto; si difiere se detiene la ejecución con
    :class:`BlindTestOverwriteError` (el conjunto de prueba independiente no se regenera con otros datos sin una decisión explícita).

    Returns:
        SHA-256 del archivo congelado.
    """
    tmp = path.with_name(path.name + ".tmp")
    write_counts_parquet(matrix, tmp, compression, compression_level)
    new_hash = file_sha256(tmp)
    if path.exists():
        existing = file_sha256(path)
        tmp.unlink()
        if existing != new_hash:
            raise BlindTestOverwriteError(f"{path} ya existe con contenido distinto (sha256 {existing[:12]} vs "
                                          f"{new_hash[:12]}). Bórralo manualmente solo si el cambio es deliberado.")
        logger.info("Conjunto de prueba independiente ya congelado e idéntico (sha256 %s): no se toca", existing[:16])
        return existing
    os.replace(tmp, path)
    if read_only:
        path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    logger.info("Conjunto de prueba independiente congelado (%d genes x %d muestras, sha256 %s) -> %s", *matrix.shape, new_hash[:16], path)
    return new_hash
