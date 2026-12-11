"""Paquete `glioma`: clasificación multimodal de gliomas (RNA-Seq + WSI)."""

import ctypes
import sys
from pathlib import Path


def _preload_env_libstdcxx() -> None:
    """Carga el ``libstdc++`` del entorno conda antes que cualquier otra librería nativa.

    ``pandas`` importa ``pyarrow`` (rueda de pip) si está instalado y éste enlaza con el ``libstdc++`` del sistema
    (más antiguo). Una vez cargado, el R del entorno (``libicui18n`` exige ``CXXABI_1.3.15``) ya no puede arrancar vía
    ``rpy2``. Precargar el del entorno con ``RTLD_GLOBAL`` hace el orden de imports irrelevante.
    """
    lib = Path(sys.prefix) / "lib" / "libstdc++.so.6"
    if lib.exists():
        try:
            ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
        except OSError:  # entorno atípico: se conserva el comportamiento por defecto
            pass


_preload_env_libstdcxx()
