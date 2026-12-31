"""Configuración común del registro de ejecución de los *scripts* (consola y archivo)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

LOG_FORMAT: str = "%(asctime)s %(levelname)s %(name)s: %(message)s"
NOISY_LIBRARIES: tuple[str, ...] = ("fontTools", "matplotlib", "PIL", "numexpr")


class ConsoleHandler(logging.StreamHandler):
    """Manejador de consola que resuelve ``sys.stderr`` en cada emisión.

    Evita escribir en un flujo ya cerrado cuando el proceso redirige o sustituye la salida de error (por ejemplo, durante las
    pruebas con captura de salida) después de configurar el registro.
    """

    def __init__(self) -> None:
        super().__init__(sys.stderr)

    @property
    def stream(self):  # type: ignore[override]
        """Flujo de error estándar vigente."""
        return sys.stderr

    @stream.setter
    def stream(self, value) -> None:
        """Ignora la asignación del constructor, porque el flujo se obtiene siempre de ``sys.stderr``."""


def setup_logging(log_path: Path, quiet_libraries: tuple[str, ...] = NOISY_LIBRARIES) -> None:
    """Dirige el registro a la consola y a ``log_path`` y limita las bibliotecas con salida de depuración abundante.

    Args:
        log_path: Archivo de registro; se crean las carpetas intermedias si no existen.
        quiet_libraries: Registradores que se limitan al nivel ``WARNING``.
    """
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, force=True, handlers=[ConsoleHandler(), logging.FileHandler(log_path)])
    for name in quiet_libraries:
        logging.getLogger(name).setLevel(logging.WARNING)
