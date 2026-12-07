"""Texture types: SolidColor, CheckerTexture, ImageTexture."""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
from pathlib import Path

import numpy as np
from PIL import Image

from raytracer.color import clamp, srgb_to_linear
from raytracer.vec3 import Vec3, vec3


class Texture(ABC):
    """Abstract base for textures that provide color at a surface point."""

    @abstractmethod
    def value(self, u: float, v: float, point: Vec3) -> Vec3:
        """Return the color at the given texture coordinates.

        Parameters
        ----------
        u : float
            Horizontal texture coordinate in [0, 1].
        v : float
            Vertical texture coordinate in [0, 1].
        point : Vec3
            World-space position of the hit.

        Returns
        -------
        Vec3
            RGB color in [0, 1].
        """


class SolidColor(Texture):
    """Constant-color texture.

    Attributes
    ----------
    color : Vec3
        RGB color in [0, 1].
    """

    def __init__(self, color: Vec3) -> None:
        """Initialize with a constant RGB color."""
        self.color = color

    def value(self, u: float, v: float, point: Vec3) -> Vec3:
        """Return the constant color regardless of coordinates.

        Parameters
        ----------
        u : float
            Unused.
        v : float
            Unused.
        point : Vec3
            Unused.

        Returns
        -------
        Vec3
            The constant color.
        """
        return self.color


class CheckerTexture(Texture):
    """3D checker pattern alternating between two textures.

    Uses sine-based spatial frequency for smooth tiling without UV coordinates.

    Attributes
    ----------
    even : Texture
        Texture for even squares.
    odd : Texture
        Texture for odd squares.
    scale : float
        Frequency of the checker pattern.
    """

    def __init__(
        self, even: Texture | Vec3, odd: Texture | Vec3, scale: float = 10.0
    ) -> None:
        """Initialize checker texture with even/odd sub-textures and a spatial scale."""
        self.even = wrap_texture(value=even)
        self.odd = wrap_texture(value=odd)
        self.scale = scale

    def value(self, u: float, v: float, point: Vec3) -> Vec3:
        """Return the checker color based on the world-space position.

        Parameters
        ----------
        u : float
            Texture coordinate (passed to sub-textures).
        v : float
            Texture coordinate (passed to sub-textures).
        point : Vec3
            World-space position determining checker cell.

        Returns
        -------
        Vec3
            Color from the even or odd texture.
        """
        sines = (
            math.sin(self.scale * point[0])
            * math.sin(self.scale * point[1])
            * math.sin(self.scale * point[2])
        )
        if sines < 0:
            return self.odd.value(u, v, point)
        return self.even.value(u, v, point)


class ImageTexture(Texture):
    """Image-based texture mapped via UV coordinates.

    Loads an sRGB image file, converts it to linear light, and samples it
    using nearest-neighbor lookup.

    Attributes
    ----------
    image_data : np.ndarray
        Linear RGB pixel data with shape (height, width, 3) and values in [0, 1].
    width : int
        Image width in pixels.
    height : int
        Image height in pixels.
    """

    def __init__(self, path: str | Path) -> None:
        """Load an image file and prepare it for UV sampling."""
        img = Image.open(fp=path).convert(mode="RGB")
        self.image_data = srgb_to_linear(np.asarray(img, dtype=np.float32) / 255.0)
        self.height, self.width = self.image_data.shape[:2]

    def value(self, u: float, v: float, point: Vec3) -> Vec3:
        """Sample the image at the given UV coordinates.

        Parameters
        ----------
        u : float
            Horizontal texture coordinate, clamped to [0, 1].
        v : float
            Vertical texture coordinate, clamped to [0, 1].
        point : Vec3
            Unused (image textures use UV only).

        Returns
        -------
        Vec3
            Linear RGB color sampled from the image.
        """
        u = clamp(value=u, lower_bound=0.0, upper_bound=1.0)
        v = 1.0 - clamp(value=v, lower_bound=0.0, upper_bound=1.0)

        # Each pixel covers an equal share of [0, 1]; the upper bound belongs to the last one
        col = min(int(u * self.width), self.width - 1)
        row = min(int(v * self.height), self.height - 1)

        pixel = self.image_data[row, col]
        return vec3(x=float(pixel[0]), y=float(pixel[1]), z=float(pixel[2]))


def wrap_texture(value: Texture | Vec3) -> Texture:
    """Wrap a Vec3 in SolidColor if it is not already a Texture.

    Parameters
    ----------
    value : Texture | Vec3
        A texture or a raw color vector.

    Returns
    -------
    Texture
        The original texture, or a SolidColor wrapping the vector.

    Raises
    ------
    TypeError
        If value is neither a Texture nor a Vec3 (np.ndarray).
    """
    if isinstance(value, Texture):
        return value
    if isinstance(value, np.ndarray):
        return SolidColor(color=value)
    raise TypeError(f"Expected Texture or Vec3, got {type(value).__name__!r}")
