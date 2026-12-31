"""Utilidades de línea de comandos compartidas por los *scripts*: códigos de salida homogéneos y argumentos comunes."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Callable

EXIT_OK: int = 0
EXIT_INCOMPLETE: int = 1
EXIT_INVALID: int = 2


def add_output_root(parser: argparse.ArgumentParser, root: Path, help_text: str = "raíz de datos, resultados y registros") -> None:
    """Añade ``--output-root`` (por defecto la raíz del proyecto) para redirigir las salidas en pruebas bajo ``scratch/``."""
    parser.add_argument("--output-root", type=Path, default=root, help=help_text)


def run_guarded(task: Callable[[], int], logger: logging.Logger, missing_message: str = "Entradas ausentes",
                invalid_message: str = "Entradas inválidas",
                invalid_errors: tuple[type[BaseException], ...] = (ValueError,)) -> int:
    """Ejecuta ``task`` y traduce las excepciones esperadas a los códigos de salida del proyecto.

    Los códigos son ``0`` (correcto), ``1`` (entradas o resultados previos ausentes o incompletos) y ``2`` (entradas
    inválidas). Cualquier otra excepción se propaga para no ocultar errores de programación.

    Args:
        task: Función sin argumentos que devuelve su propio código de salida.
        logger: Registrador en el que se escribe el motivo del fallo.
        missing_message: Prefijo del mensaje cuando falta un archivo (``FileNotFoundError``).
        invalid_message: Prefijo del mensaje cuando la entrada es inválida.
        invalid_errors: Excepciones que se consideran entradas inválidas.

    Returns:
        Código de salida del proceso.
    """
    try:
        return task()
    except FileNotFoundError as exc:
        logger.error("%s: %s", missing_message, exc)
        return EXIT_INCOMPLETE
    except invalid_errors as exc:
        logger.error("%s: %s", invalid_message, exc)
        return EXIT_INVALID
