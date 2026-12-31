"""Muestreo de la VRAM que usa un proceso EXTERNO (p. ej. el subproceso de Trident) y de sus descendientes.

``torch.cuda.max_memory_*`` solo ve el propio proceso. Para registrar el pico real de un hijo se consulta NVML
(``pynvml``) o, si no está disponible, ``nvidia-smi``. La cifra es la memoria que NVML atribuye al proceso:
incluye el contexto CUDA y la caché del allocator, es decir, un máximo comparable a ``max_memory_reserved``.

Limitaciones: sin GPU/driver (o con PID de otro espacio de nombres, p. ej. contenedores) el pico queda en ``None``
y se registra un único aviso; nunca lanza excepciones al proceso coordinador.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import warnings
from types import TracebackType
from typing import Callable, Optional

import psutil

logger = logging.getLogger(__name__)

_MB: float = 1024.0**2
ReadFn = Callable[[set[int]], Optional[float]]


def descendant_pids(pid: int) -> set[int]:
    """``pid`` y todos sus procesos descendientes vivos."""
    try:
        proc = psutil.Process(pid)
        return {pid, *(child.pid for child in proc.children(recursive=True))}
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return {pid}


def parse_nvidia_smi(text: str, pids: set[int]) -> float:
    """Suma (MB) la memoria de los ``pids`` en la salida ``--query-compute-apps=pid,used_memory`` (csv, sin unidades)."""
    total = 0.0
    for line in text.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) in pids:
            try:
                total += float(parts[1])
            except ValueError:
                continue
    return total


def read_vram_nvml(pids: set[int]) -> Optional[float]:
    """VRAM (MB) de ``pids`` según NVML en todas las GPU; ``None`` si NVML no está disponible."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)  # pynvml está deprecado a favor de nvidia-ml-py
            import pynvml
        pynvml.nvmlInit()
    except Exception:  # ImportError, NVMLError_DriverNotLoaded, ...
        return None
    try:
        total = 0.0
        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            for proc in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
                if proc.pid in pids and proc.usedGpuMemory:
                    total += proc.usedGpuMemory / _MB
        return total
    except Exception:
        return None
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def read_vram_nvidia_smi(pids: set[int]) -> Optional[float]:
    """VRAM (MB) de ``pids`` vía ``nvidia-smi``; ``None`` si no está instalado o falla."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return parse_nvidia_smi(out.stdout, pids) if out.returncode == 0 else None


def read_vram(pids: set[int]) -> Optional[float]:
    """NVML primero y ``nvidia-smi`` como respaldo."""
    value = read_vram_nvml(pids)
    return value if value is not None else read_vram_nvidia_smi(pids)


class GpuMemorySampler:
    """Gestor de contexto que muestrea en un hilo la VRAM de ``pid`` (y descendientes) y guarda el pico.

    Args:
        pid: Proceso a vigilar (el árbol completo se recalcula en cada muestra).
        interval: Periodo de muestreo en segundos.
        read_fn: Lector de VRAM que recibe los ``pids`` y devuelve MB o ``None`` (inyectable en pruebas); por defecto :func:`read_vram`.

    Attributes:
        peak_mb: Pico observado en MB, o ``None`` si no se pudo leer nunca la VRAM.
    """

    def __init__(self, pid: int, interval: float = 2.0, read_fn: Optional[ReadFn] = None) -> None:
        self.pid, self.interval = pid, interval
        self.read_fn: ReadFn = read_fn or read_vram
        self.peak_mb: Optional[float] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _sample(self) -> None:
        value = self.read_fn(descendant_pids(self.pid))
        if value is not None:
            self.peak_mb = value if self.peak_mb is None else max(self.peak_mb, value)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval)

    def __enter__(self) -> "GpuMemorySampler":
        self._thread = threading.Thread(target=self._loop, daemon=True, name="gpu-memory-sampler")
        self._thread.start()
        return self

    def __exit__(self, exc_type: Optional[type[BaseException]], exc: Optional[BaseException],
                 tb: Optional[TracebackType]) -> bool:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval + 15)
        if self.peak_mb is None:
            logger.info("VRAM de pid=%s no disponible (sin NVML/nvidia-smi o PID no visible); no se registra", self.pid)
        return False
