"""Registro transparente de eficiencia computacional (tiempo, RAM pico y VRAM pico).

Uso como decorador o como gestor de contexto::

    @track_efficiency("04_tournament_rnaseq")
    def main() -> None: ...

    with EfficiencyTracker("stabl_fit") as tracker:
        ...
    print(tracker.metrics)

Definiciones de las métricas:
    * ``elapsed_seconds``: tiempo de pared (``time.perf_counter``).
    * ``ram_peak_mb``: pico REAL de RSS del proceso **más sus hijos** (p. ej. workers de
      ``DataLoader``), muestreado en un hilo secundario cada ``sample_interval`` segundos.
    * ``vram_peak_mb``: ``torch.cuda.max_memory_allocated()`` (tensores vivos) tras
      ``reset_peak_memory_stats()`` al entrar.
    * ``vram_peak_reserved_mb``: ``torch.cuda.max_memory_reserved()`` (incluye caché del allocator).
    * ``gpu_name``: nombre de la GPU; ``cpu`` (sin CUDA), ``not_tracked`` (``track_gpu=False``) o ``external``
      (VRAM de procesos hijos vía :func:`report_external_vram`).

El esquema del CSV (``CSV_COLUMNS``) no cambia con ``track_gpu``: las filas antiguas siguen siendo válidas y solo
varía el valor de ``gpu_name``. Si el esquema cambiara, el CSV previo se renombra a ``*.legacy_<ts>.csv``.

Scripts sin cómputo GPU propio (p. ej. el coordinador del script 03, que lanza Trident como subproceso): usar
``track_gpu=False``. Así el proceso no inicializa CUDA (``synchronize`` crearía un contexto de cientos de MB en la
GPU 0 durante toda la ejecución) y la VRAM de procesos hijos se registra con :func:`report_external_vram`
(pico NVML por proceso, que incluye contexto y caché; se escribe como cota en ambas columnas de VRAM).
"""

from __future__ import annotations

import csv
import fcntl
import threading
import time
from functools import wraps
from pathlib import Path
from types import TracebackType
from typing import Any, Callable, Optional, TypeVar

import psutil
import torch

from glioma.utils.config import load_config, resolve_path

F = TypeVar("F", bound=Callable[..., Any])

_ACTIVE: list["EfficiencyTracker"] = []  # trackers dentro de su ``with`` (para report_external_vram)
_ACTIVE_LOCK = threading.Lock()

METRICS_FILENAME: str = "metrics_summary.csv"
CSV_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "task_name",
    "status",
    "elapsed_seconds",
    "ram_peak_mb",
    "vram_peak_mb",
    "vram_peak_reserved_mb",
    "gpu_name",
)
_MB: float = 1024.0**2

OUTPUT_DIR: Path = resolve_path(load_config("global")["paths"]["efficiency_dir"])


def _rss_mb(process: psutil.Process, include_children: bool) -> float:
    """RSS (MB) del proceso y, opcionalmente, de todos sus descendientes."""
    try:
        total = process.memory_info().rss
        if include_children:
            for child in process.children(recursive=True):
                try:
                    total += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        return total / _MB
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return 0.0


class EfficiencyTracker:
    """Gestor de contexto que mide tiempo, RAM pico y VRAM pico y los guarda en CSV.

    Args:
        task_name: Identificador de la tarea (columna ``task_name``).
        output_dir: Carpeta del CSV. Por defecto ``paths.efficiency_dir`` de la config global.
        sample_interval: Periodo (s) del muestreo de RAM.
        include_children: Si ``True``, suma el RSS de los procesos hijos.
        write_csv: Si ``False``, solo calcula ``metrics`` sin escribir a disco (pruebas).
        track_gpu: Si ``False``, no se toca CUDA en este proceso (sin contexto, sin ``synchronize``); la VRAM
            solo procede de :func:`report_external_vram` (``gpu_name`` = ``"external"``/``"not_tracked"``).
    """

    def __init__(
        self,
        task_name: str,
        output_dir: Optional[Path] = None,
        sample_interval: float = 0.05,
        include_children: bool = True,
        write_csv: bool = True,
        track_gpu: bool = True,
    ) -> None:
        self.task_name = task_name
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.sample_interval = sample_interval
        self.include_children = include_children
        self.write_csv = write_csv
        self.track_gpu = track_gpu
        self.external_vram_mb = 0.0
        self.metrics: dict[str, Any] = {}
        self._process = psutil.Process()
        self._stop = threading.Event()
        self._sampler: Optional[threading.Thread] = None
        self._ram_peak_mb = 0.0
        self._t0 = 0.0

    def _cuda(self) -> bool:
        """``True`` si hay que medir CUDA en este proceso."""
        return self.track_gpu and torch.cuda.is_available()

    def _sample_loop(self) -> None:
        while not self._stop.is_set():
            self._ram_peak_mb = max(self._ram_peak_mb, _rss_mb(self._process, self.include_children))
            self._stop.wait(self.sample_interval)

    def __enter__(self) -> "EfficiencyTracker":
        with _ACTIVE_LOCK:
            _ACTIVE.append(self)
        if self._cuda():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self._ram_peak_mb = _rss_mb(self._process, self.include_children)
        self._stop.clear()
        self._sampler = threading.Thread(target=self._sample_loop, daemon=True)
        self._sampler.start()
        self._t0 = time.perf_counter()
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> bool:
        with _ACTIVE_LOCK:
            if self in _ACTIVE:
                _ACTIVE.remove(self)
        if self._cuda():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - self._t0
        self._stop.set()
        if self._sampler is not None:
            self._sampler.join()
        self._ram_peak_mb = max(self._ram_peak_mb, _rss_mb(self._process, self.include_children))

        vram_alloc = vram_reserved = 0.0
        gpu_name = "cpu" if self.track_gpu else "not_tracked"
        if self._cuda():
            vram_alloc = torch.cuda.max_memory_allocated() / _MB
            vram_reserved = torch.cuda.max_memory_reserved() / _MB
            gpu_name = torch.cuda.get_device_name(torch.cuda.current_device())
        if self.external_vram_mb > 0:  # pico NVML de procesos hijos (incluye contexto y caché): cota superior
            vram_alloc = max(vram_alloc, self.external_vram_mb)
            vram_reserved = max(vram_reserved, self.external_vram_mb)
            gpu_name = gpu_name if gpu_name not in ("cpu", "not_tracked") else "external"

        self.metrics = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "task_name": self.task_name,
            "status": "ok" if exc_type is None else f"error:{exc_type.__name__}",
            "elapsed_seconds": round(elapsed, 2),
            "ram_peak_mb": round(self._ram_peak_mb, 2),
            "vram_peak_mb": round(vram_alloc, 2),
            "vram_peak_reserved_mb": round(vram_reserved, 2),
            "gpu_name": gpu_name,
        }
        if self.write_csv:
            self._append_csv()
        print(
            f"[EFICIENCIA] '{self.task_name}' ({self.metrics['status']}) | "
            f"{elapsed:.2f}s | RAM pico: {self._ram_peak_mb:.1f} MB | "
            f"VRAM pico (allocated): {vram_alloc:.1f} MB | VRAM reservada: {vram_reserved:.1f} MB"
        )
        return False  # nunca suprime excepciones

    def _append_csv(self) -> None:
        """Añade una fila al CSV con bloqueo de fichero (seguro con varios procesos)."""
        out_dir = self.output_dir or OUTPUT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / METRICS_FILENAME
        if path.exists() and path.stat().st_size > 0:
            with open(path, "r", encoding="utf-8") as fh:
                if tuple(fh.readline().strip().split(",")) != CSV_COLUMNS:  # esquema antiguo
                    path.rename(path.with_suffix(f".legacy_{int(time.time())}.csv"))
        with open(path, "a+", newline="", encoding="utf-8") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                fh.seek(0, 2)
                size = fh.tell()
                if size > 0:  # un CSV sin salto de línea final (edición manual) pegaría la fila nueva a la última
                    fh.seek(size - 1)
                    if fh.read(1) not in ("\n", "\r"):
                        fh.write("\n")
                    fh.seek(0, 2)
                writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
                if size == 0:
                    writer.writeheader()
                writer.writerow(self.metrics)
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)


def report_external_vram(peak_mb: Optional[float]) -> None:
    """Registra el pico de VRAM (MB) de un proceso externo en los trackers activos (se conserva el máximo).

    Args:
        peak_mb: Pico medido por :class:`glioma.utils.gpu_monitor.GpuMemorySampler`; ``None``/``<= 0`` se ignora.
    """
    if peak_mb is None or peak_mb <= 0:
        return
    with _ACTIVE_LOCK:
        for tracker in _ACTIVE:
            tracker.external_vram_mb = max(tracker.external_vram_mb, float(peak_mb))


def track_efficiency(task_name: str, **tracker_kwargs: Any) -> Callable[[F], F]:
    """Decorador que envuelve una función en un :class:`EfficiencyTracker`."""

    def decorator(func: F) -> F:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with EfficiencyTracker(task_name, **tracker_kwargs):
                return func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator
