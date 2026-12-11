"""Escrituras atómicas de artefactos mediante un archivo temporal y ``os.replace``.

El destino final aparece completo o no aparece, de modo que una interrupción del proceso nunca deja un CSV, un JSON o un
punto de control truncado. Todos los módulos del paquete que persisten resultados reutilizan este mecanismo.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pandas as pd


@contextmanager
def atomic_path(path: Path) -> Iterator[Path]:
    """Entrega una ruta temporal contigua a ``path`` que sustituye al destino solo si el bloque termina sin error.

    Se crean las carpetas intermedias necesarias. Si el bloque falla, el archivo temporal se elimina y el destino
    original, si existía, permanece intacto.

    Args:
        path: Ruta final del artefacto.

    Yields:
        Ruta temporal (``<nombre>.tmp``) en la que debe escribirse el contenido.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        yield tmp
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_json_atomic(payload: Any, path: Path, indent: int | None = 2, ensure_ascii: bool = True) -> Path:
    """Escribe ``payload`` como JSON de forma atómica; admite escalares y *arrays* de NumPy.

    Args:
        payload: Objeto serializable (los objetos con ``tolist`` se convierten a listas y el resto a texto).
        path: Ruta del archivo final.
        indent: Sangría del JSON (``None`` genera una sola línea).
        ensure_ascii: Si es ``False`` conserva los caracteres no ASCII.

    Returns:
        Ruta del archivo escrito.
    """
    text = json.dumps(payload, indent=indent, ensure_ascii=ensure_ascii,
                      default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    with atomic_path(path) as tmp:
        tmp.write_text(text, encoding="utf-8")
    return Path(path)


def write_csv_atomic(frame: pd.DataFrame, path: Path, index: bool = False) -> Path:
    """Escribe ``frame`` en ``path`` creando las carpetas necesarias; el archivo final aparece completo o no aparece."""
    with atomic_path(path) as tmp:
        frame.to_csv(tmp, index=index)
    return Path(path)
