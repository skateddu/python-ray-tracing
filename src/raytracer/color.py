"""Color utilities: gamma correction, sRGB conversion, and quantization."""

from collections.abc import Callable

import numpy as np

from raytracer.config import SRGB_SETTINGS
from raytracer.jit import select
from raytracer.vec3 import Vec3


def clamp(value: float, lower_bound: float, upper_bound: float) -> float:
    """Clamp a value to [lower_bound, upper_bound].

    Parameters
    ----------
    value : float
        Input value.
    lower_bound : float
        Minimum allowed value.
    upper_bound : float
        Maximum allowed value.

    Returns
    -------
    float
        Clamped value.
    """
    return max(lower_bound, min(value, upper_bound))


def gamma_correct(linear_color: Vec3, gamma: float = 2.2) -> Vec3:
    """Apply gamma correction to a linear color.

    Parameters
    ----------
    linear_color : Vec3
        Linear RGB color with components in [0, 1].
    gamma : float
        Gamma exponent (default 2.2).

    Returns
    -------
    Vec3
        Gamma-corrected color.
    """
    inverse_gamma = 1.0 / gamma
    return np.array(
        [
            clamp(value=linear_color[0], lower_bound=0.0, upper_bound=1.0) ** inverse_gamma,
            clamp(value=linear_color[1], lower_bound=0.0, upper_bound=1.0) ** inverse_gamma,
            clamp(value=linear_color[2], lower_bound=0.0, upper_bound=1.0) ** inverse_gamma,
        ]
    )


def _linear_to_srgb_python(linear_value: float) -> float:
    """Pure-Python linear-to-sRGB conversion."""
    clamped_value = clamp(value=linear_value, lower_bound=0.0, upper_bound=1.0)
    if clamped_value <= SRGB_SETTINGS.linear_threshold:
        return SRGB_SETTINGS.linear_scale * clamped_value
    return (
        SRGB_SETTINGS.gamma_scale * (clamped_value**SRGB_SETTINGS.gamma_exponent)
        - SRGB_SETTINGS.gamma_offset
    )


linear_to_srgb: Callable[[float], float] = select("linear_to_srgb_value", _linear_to_srgb_python)
"""Convert a single linear component to sRGB using the official transfer function."""


def srgb_to_linear(srgb_values: np.ndarray) -> np.ndarray:
    """Convert sRGB-encoded values to linear light (inverse of ``linear_to_srgb``).

    Parameters
    ----------
    srgb_values : np.ndarray
        sRGB-encoded values in [0, 1], any shape.

    Returns
    -------
    np.ndarray
        Linear values in [0, 1], same shape as the input.
    """
    srgb_threshold = SRGB_SETTINGS.linear_scale * SRGB_SETTINGS.linear_threshold
    return np.where(
        srgb_values <= srgb_threshold,
        srgb_values / SRGB_SETTINGS.linear_scale,
        ((srgb_values + SRGB_SETTINGS.gamma_offset) / SRGB_SETTINGS.gamma_scale)
        ** (1.0 / SRGB_SETTINGS.gamma_exponent),
    )


def to_srgb(linear_color: Vec3) -> Vec3:
    """Convert a linear RGB color to sRGB.

    Parameters
    ----------
    linear_color : Vec3
        Linear RGB color with components in [0, 1].

    Returns
    -------
    Vec3
        sRGB-encoded color.
    """
    return np.array(
        [
            linear_to_srgb(linear_value=linear_color[0]),
            linear_to_srgb(linear_value=linear_color[1]),
            linear_to_srgb(linear_value=linear_color[2]),
        ]
    )


def to_rgb8(color: Vec3) -> tuple[int, int, int]:
    """Quantize a [0,1] color to 8-bit (0-255) integer tuple.

    Parameters
    ----------
    color : Vec3
        Color with components in [0, 1] (typically already gamma-corrected or sRGB).

    Returns
    -------
    tuple[int, int, int]
        RGB values as integers in [0, 255].
    """
    return (
        int(clamp(value=color[0], lower_bound=0.0, upper_bound=1.0) * 255.999),
        int(clamp(value=color[1], lower_bound=0.0, upper_bound=1.0) * 255.999),
        int(clamp(value=color[2], lower_bound=0.0, upper_bound=1.0) * 255.999),
    )
