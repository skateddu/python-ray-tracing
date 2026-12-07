"""Numba JIT acceleration module.

Numba is a core dependency. JIT compilation is activated when the
environment variable ``RAYTRACER_USE_NUMBA=1`` is set.
"""

from collections.abc import Callable
import os
from typing import TypeVar

NUMBA_ACTIVE: bool = os.environ.get("RAYTRACER_USE_NUMBA", "0") == "1"

F = TypeVar("F", bound=Callable)


def select(kernel_name: str, fallback: F) -> F:
    """Return the Numba JIT kernel if active, otherwise the Python fallback.

    Parameters
    ----------
    kernel_name : str
        Name of the function in ``raytracer.jit.kernels``.
    fallback : F
        Pure-Python implementation used when Numba is not active.

    Returns
    -------
    F
        The JIT-compiled or pure-Python function.
    """
    if not NUMBA_ACTIVE:
        return fallback
    from raytracer.jit import kernels

    return getattr(kernels, kernel_name, fallback)
