"""Tests for the demo scenes."""

import numpy as np

from raytracer.renderer import render
from scenes import SCENE_REGISTRY


def test_cornell_box_is_well_exposed() -> None:
    camera, world = SCENE_REGISTRY["cornell_box"]()
    image = render(
        camera=camera,
        world=world,
        image_width=48,
        image_height=48,
        samples_per_pixel=400,
        max_depth=15,
        rng=np.random.default_rng(0),
        backend="compiled",
    )
    # Only the light panel itself should be pure white
    white_fraction = np.all(image == 255, axis=2).mean()
    assert 0.0 < white_fraction < 0.1
    assert 80.0 < image.mean() < 180.0
