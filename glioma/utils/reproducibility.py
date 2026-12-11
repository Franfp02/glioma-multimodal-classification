"""Reproducibilidad estricta: semillas, determinismo y variables de entorno.

IMPORTANTE: las variables de entorno se fijan **al importar este módulo y antes de importar
torch/numpy**. Por eso, todo script debe importar ``glioma.utils.reproducibility`` como su
primer import científico. ``OMP_NUM_THREADS`` y ``MKL_NUM_THREADS`` solo surten efecto si se
definen antes de que se inicialice OpenMP/MKL, y ``CUBLAS_WORKSPACE_CONFIG`` antes de crear
el contexto CUDA.
"""

from __future__ import annotations

import os
import warnings

# --- 1. Variables de entorno (antes de importar torch / numpy) ------------------------
GLOBAL_SEED: int = 42
# Valor con el que arrancó el intérprete (None si no estaba exportado): el hash de str/bytes
# se decide en el arranque, así que fijar la variable aquí solo afecta a procesos hijos.
_HASHSEED_AT_STARTUP: str | None = os.environ.get("PYTHONHASHSEED")
os.environ.setdefault("PYTHONHASHSEED", str(GLOBAL_SEED))
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import random  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402


def set_global_seed(seed: int = GLOBAL_SEED, verbose: bool = True) -> None:
    """Fija semillas y activa el modo determinista en Python, NumPy, PyTorch y CUDA.

    Args:
        seed: Semilla maestra (por defecto 42, ``reproducibility.master_seed``).
        verbose: Si es ``True``, imprime un resumen del estado determinista.
    """
    # Se avisa si el intérprete no arrancó con PYTHONHASHSEED=seed (solo se propagará a hijos).
    os.environ["PYTHONHASHSEED"] = str(seed)
    if _HASHSEED_AT_STARTUP != str(seed):
        warnings.warn(
            f"PYTHONHASHSEED no estaba exportado a {seed} al iniciar Python (valor: "
            f"{_HASHSEED_AT_STARTUP!r}); solo se propagará a procesos hijos. Lanza el script "
            f"con `PYTHONHASHSEED={seed} python ...` para determinismo total del hash.",
            stacklevel=2,
        )

    # Control de hilos en tiempo de ejecución (complementa a OMP_NUM_THREADS)
    torch.set_num_threads(1)
    try:  # OpenCV es opcional (lo aporta trident/MIL-Lab)
        import cv2

        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
    except ImportError:
        pass

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    if verbose:
        print(
            f"[REPRODUCIBILIDAD] seed={seed} | cudnn.deterministic=True | "
            f"cudnn.benchmark=False | CUBLAS_WORKSPACE_CONFIG={os.environ['CUBLAS_WORKSPACE_CONFIG']} | "
            f"OMP_NUM_THREADS={os.environ['OMP_NUM_THREADS']}"
        )


def derive_child_seeds(master_seed: int = GLOBAL_SEED, n: int = 4) -> list[int]:
    """Deriva ``n`` semillas hijas deterministas desde la semilla maestra.

    Usa ``numpy.random.SeedSequence`` (independiente de plataforma y de versión de Python).
    Se emplea para las ``n_tournament_seeds`` de las 20 particiones (5 particiones x 4 semillas).

    Args:
        master_seed: Semilla maestra.
        n: Número de semillas hijas.

    Returns:
        Lista de ``n`` enteros de 32 bits.
    """
    return [int(s) for s in np.random.SeedSequence(master_seed).generate_state(n)]


def seed_worker(worker_id: int) -> None:
    """``worker_init_fn`` de ``DataLoader``: semilla NumPy/random distinta y reproducible por worker."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int = GLOBAL_SEED) -> torch.Generator:
    """``torch.Generator`` sembrado para el argumento ``generator=`` de ``DataLoader``."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator
