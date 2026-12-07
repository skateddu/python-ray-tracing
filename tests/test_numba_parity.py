"""Parity tests: pure-Python fallbacks must match their Numba kernel counterparts.

The `select()` dispatcher in `raytracer.jit` only ever binds ONE of the two
implementations into a module's public name, so a single run of the suite only
exercises one of them through the public API. These tests import both implementations
directly and compare them on identical inputs in a single process, so any
numerical drift introduced by editing only one side is caught by a normal
`pytest` run regardless of the environment variable.
"""

import numpy as np
import pytest

from raytracer.aabb import _aabb_hit_python
from raytracer.color import _linear_to_srgb_python
from raytracer.jit.kernels import (
    aabb_hit_check,
    cross,
    cube_intersect,
    cylinder_intersect,
    dot,
    length,
    length_squared,
    linear_to_srgb_value,
    normalize,
    plane_intersect_t,
    reflect,
    refract,
    schlick_reflectance,
    sphere_intersect_t,
    triangle_intersect,
)
from raytracer.materials import _schlick_reflectance_python
from raytracer.shapes.cube import _cube_intersect_python
from raytracer.shapes.cylinder import _cylinder_intersect_python
from raytracer.shapes.plane import _plane_intersect_t_python
from raytracer.shapes.sphere import _sphere_intersect_t_python
from raytracer.shapes.triangle import _triangle_intersect_python
from raytracer.vec3 import (
    _cross_python,
    _dot_python,
    _length_python,
    _length_squared_python,
    _normalize_python,
    _reflect_python,
    _refract_python,
    vec3,
)

RNG = np.random.default_rng(seed=12345)
N_SAMPLES = 50


def _random_vec3() -> np.ndarray:
    return vec3(*RNG.uniform(-10.0, 10.0, size=3))


def _random_unit_vec3() -> np.ndarray:
    v = _random_vec3()
    return v / np.sqrt(np.dot(v, v))


class TestVec3Parity:
    def test_dot(self):
        for _ in range(N_SAMPLES):
            a, b = _random_vec3(), _random_vec3()
            assert _dot_python(a, b) == pytest.approx(dot(a, b))

    def test_cross(self):
        for _ in range(N_SAMPLES):
            a, b = _random_vec3(), _random_vec3()
            np.testing.assert_allclose(_cross_python(a, b), cross(a, b), atol=1e-9)

    def test_length_and_length_squared(self):
        for _ in range(N_SAMPLES):
            v = _random_vec3()
            assert _length_python(v) == pytest.approx(length(v))
            assert _length_squared_python(v) == pytest.approx(length_squared(v))

    def test_normalize(self):
        for _ in range(N_SAMPLES):
            v = _random_vec3()
            np.testing.assert_allclose(_normalize_python(v), normalize(v), atol=1e-9)

    def test_reflect(self):
        for _ in range(N_SAMPLES):
            v, n = _random_vec3(), _random_unit_vec3()
            np.testing.assert_allclose(_reflect_python(v, n), reflect(v, n), atol=1e-9)

    def test_refract(self):
        for _ in range(N_SAMPLES):
            uv, n = _random_unit_vec3(), _random_unit_vec3()
            ratio = RNG.uniform(0.5, 2.0)
            np.testing.assert_allclose(
                _refract_python(uv, n, ratio), refract(uv, n, ratio), atol=1e-9
            )


class TestIntersectionKernelParity:
    def test_sphere_intersect_t(self):
        for _ in range(N_SAMPLES):
            origin = _random_vec3()
            direction = _random_vec3()
            center = _random_vec3()
            radius = RNG.uniform(0.1, 5.0)
            expected = _sphere_intersect_t_python(origin, direction, center, radius, 0.001, 1e30)
            actual = sphere_intersect_t(origin, direction, center, radius, 0.001, 1e30)
            assert expected == pytest.approx(actual)

    def test_aabb_hit_check(self):
        for _ in range(N_SAMPLES):
            box_min = _random_vec3()
            box_max = box_min + np.abs(_random_vec3()) + 0.1
            origin = _random_vec3()
            direction = _random_vec3()
            expected = _aabb_hit_python(box_min, box_max, origin, direction, 0.001, 1e30)
            actual = aabb_hit_check(box_min, box_max, origin, direction, 0.001, 1e30)
            assert expected == actual

    def test_triangle_intersect(self):
        for _ in range(N_SAMPLES):
            origin = _random_vec3()
            direction = _random_vec3()
            v0, v1, v2 = _random_vec3(), _random_vec3(), _random_vec3()
            expected = _triangle_intersect_python(origin, direction, v0, v1, v2, 0.001, 1e30)
            actual = triangle_intersect(origin, direction, v0, v1, v2, 0.001, 1e30)
            for e, a in zip(expected, actual):
                assert e == pytest.approx(a)

    def test_plane_intersect_t(self):
        for _ in range(N_SAMPLES):
            point = _random_vec3()
            normal = _random_unit_vec3()
            origin = _random_vec3()
            direction = _random_vec3()
            expected = _plane_intersect_t_python(origin, direction, point, normal, 0.001, 1e30)
            actual = plane_intersect_t(origin, direction, point, normal, 0.001, 1e30)
            assert expected == pytest.approx(actual)

    def test_cube_intersect(self):
        for _ in range(N_SAMPLES):
            box_min = _random_vec3()
            box_max = box_min + np.abs(_random_vec3()) + 0.1
            origin = _random_vec3()
            direction = _random_vec3()
            expected = _cube_intersect_python(origin, direction, box_min, box_max, 0.001, 1e30)
            actual = cube_intersect(origin, direction, box_min, box_max, 0.001, 1e30)
            assert expected[0] == pytest.approx(actual[0])
            assert expected[1] == actual[1]

    def test_cylinder_intersect(self):
        for _ in range(N_SAMPLES):
            center = _random_vec3()
            axis = _random_unit_vec3()
            # Orthonormal frame perpendicular to axis, mirroring
            # Cylinder._build_local_frame().
            arbitrary = vec3(0.0, 1.0, 0.0) if abs(axis[1]) < 0.9 else vec3(1.0, 0.0, 0.0)
            u_axis = _normalize_python(_cross_python(axis, arbitrary))
            v_axis = _cross_python(axis, u_axis)
            radius = RNG.uniform(0.1, 5.0)
            half_height = RNG.uniform(0.1, 5.0)
            height = half_height * 2.0
            origin = _random_vec3()
            direction = _random_vec3()

            expected = _cylinder_intersect_python(
                origin,
                direction,
                center,
                axis,
                u_axis,
                v_axis,
                radius,
                half_height,
                height,
                0.001,
                1e30,
            )
            actual = cylinder_intersect(
                origin,
                direction,
                center,
                axis,
                u_axis,
                v_axis,
                radius,
                half_height,
                height,
                0.001,
                1e30,
            )
            for e, a in zip(expected, actual):
                assert e == pytest.approx(a, abs=1e-9)


class TestColorMaterialKernelParity:
    def test_linear_to_srgb(self):
        for _ in range(N_SAMPLES):
            value = RNG.uniform(-0.5, 1.5)
            assert _linear_to_srgb_python(value) == pytest.approx(linear_to_srgb_value(value))

    def test_schlick_reflectance(self):
        for _ in range(N_SAMPLES):
            cosine = RNG.uniform(0.0, 1.0)
            ratio = RNG.uniform(0.5, 2.0)
            assert _schlick_reflectance_python(cosine, ratio) == pytest.approx(
                schlick_reflectance(cosine, ratio)
            )
