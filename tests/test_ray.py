"""Tests for the Ray dataclass."""

import numpy as np

from raytracer.ray import Ray
from raytracer.vec3 import vec3


class TestRayCreation:
    def test_ray_stores_origin_and_direction(self) -> None:
        origin = vec3(0, 0, 0)
        direction = vec3(1, 0, 0)
        ray = Ray(origin=origin, direction=direction)
        np.testing.assert_array_equal(ray.origin, origin)
        np.testing.assert_array_equal(ray.direction, direction)


class TestRayAt:
    def test_at_zero_returns_origin(self) -> None:
        ray = Ray(origin=vec3(1, 2, 3), direction=vec3(4, 5, 6))
        np.testing.assert_array_almost_equal(ray.at(0.0), [1, 2, 3])

    def test_at_one_returns_origin_plus_direction(self) -> None:
        ray = Ray(origin=vec3(1, 2, 3), direction=vec3(4, 5, 6))
        np.testing.assert_array_almost_equal(ray.at(1.0), [5, 7, 9])

    def test_at_negative_goes_backward(self) -> None:
        ray = Ray(origin=vec3(0, 0, 0), direction=vec3(1, 0, 0))
        np.testing.assert_array_almost_equal(ray.at(-2.0), [-2, 0, 0])

    def test_at_fractional(self) -> None:
        ray = Ray(origin=vec3(0, 0, 0), direction=vec3(10, 0, 0))
        np.testing.assert_array_almost_equal(ray.at(0.5), [5, 0, 0])
