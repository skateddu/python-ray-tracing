"""Utility functions for image output and file I/O."""

from pathlib import Path

import numpy as np
from PIL import Image


def save_png(image_array: np.ndarray, path: str | Path) -> None:
    """Save an RGB uint8 image array as a PNG file.

    Parameters
    ----------
    image_array : np.ndarray
        Image data with shape (height, width, 3) and dtype uint8.
    path : str | Path
        Output file path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(obj=image_array, mode="RGB")
    img.save(fp=path, format="PNG")


def save_ppm(image_array: np.ndarray, path: str | Path) -> None:
    """Save an RGB uint8 image array as a PPM (P3) file.

    Parameters
    ----------
    image_array : np.ndarray
        Image data with shape (height, width, 3) and dtype uint8.
    path : str | Path
        Output file path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width, _ = image_array.shape

    with open(file=path, mode="w") as file:
        file.write(s=f"P3\n{width} {height}\n255\n")
        for row in image_array:
            for r, g, b in row:
                file.write(s=f"{r} {g} {b}\n")
