"""Tests for Numba JIT kernels — verifies math correctness against pure-Python implementations."""

import numpy as np
import pytest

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
from raytracer.vec3 import vec3

# ---------------------------------------------------------------------------
# Vec3 operations
# ---------------------------------------------------------------------------


class TestDot:
    def test_perpendicular_vectors(self):
        assert dot(vec3(1, 0, 0), vec3(0, 1, 0)) == pytest.approx(0.0)

    def test_parallel_vectors(self):
        assert dot(vec3(1, 0, 0), vec3(3, 0, 0)) == pytest.approx(3.0)

    def test_arbitrary_vectors(self):
        assert dot(vec3(1, 2, 3), vec3(4, 5, 6)) == pytest.approx(32.0)


class TestCross:
    def test_x_cross_y(self):
        result = cross(vec3(1, 0, 0), vec3(0, 1, 0))
        np.testing.assert_allclose(result, [0, 0, 1])

    def test_parallel_vectors(self):
        result = cross(vec3(1, 0, 0), vec3(2, 0, 0))
        np.testing.assert_allclose(result, [0, 0, 0])


class TestLength:
    def test_unit_vector(self):
        assert length(vec3(1, 0, 0)) == pytest.approx(1.0)

    def test_arbitrary_vector(self):
        assert length(vec3(3, 4, 0)) == pytest.approx(5.0)

    def test_length_squared(self):
        assert length_squared(vec3(3, 4, 0)) == pytest.approx(25.0)


class TestNormalize:
    def test_unit_result(self):
        result = normalize(vec3(3, 4, 0))
        assert length(result) == pytest.approx(1.0)
        np.testing.assert_allclose(result, [0.6, 0.8, 0.0])

    def test_already_unit(self):
        result = normalize(vec3(0, 1, 0))
        np.testing.assert_allclose(result, [0, 1, 0])


class TestReflect:
    def test_45_degree_reflection(self):
        v = normalize(vec3(1, -1, 0))
        n = vec3(0, 1, 0)
        result = reflect(v, n)
        expected = normalize(vec3(1, 1, 0))
        np.testing.assert_allclose(result, expected, atol=1e-12)

    def test_head_on_reflection(self):
        result = reflect(vec3(0, -1, 0), vec3(0, 1, 0))
        np.testing.assert_allclose(result, [0, 1, 0])


class TestRefract:
    def test_no_refraction_same_medium(self):
        uv = normalize(vec3(1, -1, 0))
        n = vec3(0, 1, 0)
        result = refract(uv, n, 1.0)
        np.testing.assert_allclose(result, uv, atol=1e-12)

    def test_normal_incidence(self):
        uv = vec3(0, -1, 0)
        n = vec3(0, 1, 0)
        result = refract(uv, n, 1.5)
        np.testing.assert_allclose(result, [0, -1, 0], atol=1e-12)


# ---------------------------------------------------------------------------
# Intersection kernels
# ---------------------------------------------------------------------------


class TestSphereIntersect:
    def test_hit(self):
        origin = vec3(0, 0, -5)
        direction = vec3(0, 0, 1)
        center = vec3(0, 0, 0)
        t = sphere_intersect_t(origin, direction, center, 1.0, 0.001, 1e30)
        assert t == pytest.approx(4.0)

    def test_miss(self):
        origin = vec3(0, 5, -5)
        direction = vec3(0, 0, 1)
        center = vec3(0, 0, 0)
        t = sphere_intersect_t(origin, direction, center, 1.0, 0.001, 1e30)
        assert t == pytest.approx(-1.0)

    def test_behind_ray(self):
        origin = vec3(0, 0, 5)
        direction = vec3(0, 0, 1)
        center = vec3(0, 0, 0)
        t = sphere_intersect_t(origin, direction, center, 1.0, 0.001, 1e30)
        assert t == pytest.approx(-1.0)

    def test_ray_inside_sphere(self):
        origin = vec3(0, 0, 0)
        direction = vec3(0, 0, 1)
        center = vec3(0, 0, 0)
        t = sphere_intersect_t(origin, direction, center, 1.0, 0.001, 1e30)
        assert t == pytest.approx(1.0)


class TestAABBHitCheck:
    def test_hit_through_center(self):
        box_min = vec3(-1, -1, -1)
        box_max = vec3(1, 1, 1)
        origin = vec3(0, 0, -5)
        direction = vec3(0, 0, 1)
        assert aabb_hit_check(box_min, box_max, origin, direction, 0.001, 1e30) is True

    def test_miss(self):
        box_min = vec3(-1, -1, -1)
        box_max = vec3(1, 1, 1)
        origin = vec3(0, 5, -5)
        direction = vec3(0, 0, 1)
        assert aabb_hit_check(box_min, box_max, origin, direction, 0.001, 1e30) is False

    def test_ray_inside_box(self):
        box_min = vec3(-1, -1, -1)
        box_max = vec3(1, 1, 1)
        origin = vec3(0, 0, 0)
        direction = vec3(1, 0, 0)
        assert aabb_hit_check(box_min, box_max, origin, direction, 0.001, 1e30) is True

    def test_parallel_to_slab(self):
        box_min = vec3(-1, -1, -1)
        box_max = vec3(1, 1, 1)
        origin = vec3(0, 0, -5)
        direction = vec3(0, 1, 0)
        # Ray parallel to Z-axis slabs, but inside X and Y slabs
        # Origin z=-5 is outside the box, so it misses
        assert aabb_hit_check(box_min, box_max, origin, direction, 0.001, 1e30) is False


class TestTriangleIntersect:
    def test_hit(self):
        v0 = vec3(-1, 0, 0)
        v1 = vec3(1, 0, 0)
        v2 = vec3(0, 1, 0)
        origin = vec3(0, 0.3, -1)
        direction = vec3(0, 0, 1)
        t, u, v = triangle_intersect(origin, direction, v0, v1, v2, 0.001, 1e30)
        assert t == pytest.approx(1.0)
        assert u >= 0.0
        assert v >= 0.0
        assert u + v <= 1.0

    def test_miss_outside_triangle(self):
        v0 = vec3(-1, 0, 0)
        v1 = vec3(1, 0, 0)
        v2 = vec3(0, 1, 0)
        origin = vec3(5, 5, -1)
        direction = vec3(0, 0, 1)
        t, u, v = triangle_intersect(origin, direction, v0, v1, v2, 0.001, 1e30)
        assert t == pytest.approx(-1.0)

    def test_parallel_ray(self):
        v0 = vec3(-1, 0, 0)
        v1 = vec3(1, 0, 0)
        v2 = vec3(0, 1, 0)
        origin = vec3(0, 0, 0)
        direction = vec3(1, 0, 0)
        t, u, v = triangle_intersect(origin, direction, v0, v1, v2, 0.001, 1e30)
        assert t == pytest.approx(-1.0)


class TestPlaneIntersectT:
    def test_hit(self):
        point = vec3(0, 0, 0)
        normal = vec3(0, 1, 0)
        origin = vec3(0, 5, 0)
        direction = vec3(0, -1, 0)
        t = plane_intersect_t(origin, direction, point, normal, 0.001, 1e30)
        assert t == pytest.approx(5.0)

    def test_parallel_ray_misses(self):
        point = vec3(0, 0, 0)
        normal = vec3(0, 1, 0)
        origin = vec3(0, 5, 0)
        direction = vec3(1, 0, 0)
        t = plane_intersect_t(origin, direction, point, normal, 0.001, 1e30)
        assert t == pytest.approx(-1.0)

    def test_outside_t_range(self):
        point = vec3(0, 0, 0)
        normal = vec3(0, 1, 0)
        origin = vec3(0, 5, 0)
        direction = vec3(0, -1, 0)
        t = plane_intersect_t(origin, direction, point, normal, 0.001, 2.0)
        assert t == pytest.approx(-1.0)


class TestCubeIntersect:
    def test_hit_front_face(self):
        box_min = vec3(-1, -1, -1)
        box_max = vec3(1, 1, 1)
        origin = vec3(0, 0, 5)
        direction = vec3(0, 0, -1)
        t, axis = cube_intersect(origin, direction, box_min, box_max, 0.001, 1e30)
        assert t == pytest.approx(4.0)
        assert axis == 2

    def test_miss(self):
        box_min = vec3(-1, -1, -1)
        box_max = vec3(1, 1, 1)
        origin = vec3(0, 5, 0)
        direction = vec3(1, 0, 0)
        t, axis = cube_intersect(origin, direction, box_min, box_max, 0.001, 1e30)
        assert t == pytest.approx(-1.0)
        assert axis == -1

    def test_ray_inside_box_hits_exit_face(self):
        box_min = vec3(-1, -1, -1)
        box_max = vec3(1, 1, 1)
        origin = vec3(0, 0, 0)
        direction = vec3(0, 0, -1)
        t, axis = cube_intersect(origin, direction, box_min, box_max, 0.001, 1e30)
        assert t == pytest.approx(1.0)
        assert axis == 2


class TestCylinderIntersect:
    def test_hit_lateral_surface(self):
        center = vec3(0, 0, 0)
        axis = vec3(0, 1, 0)
        u_axis = vec3(1, 0, 0)
        v_axis = vec3(0, 0, 1)
        origin = vec3(5, 0, 0)
        direction = vec3(-1, 0, 0)
        t, nx, ny, nz, u, v = cylinder_intersect(
            origin, direction, center, axis, u_axis, v_axis, 1.0, 1.0, 2.0, 0.001, 1e30
        )
        assert t == pytest.approx(4.0)
        np.testing.assert_allclose([nx, ny, nz], [1.0, 0.0, 0.0], atol=1e-12)

    def test_hit_cap(self):
        center = vec3(0, 0, 0)
        axis = vec3(0, 1, 0)
        u_axis = vec3(1, 0, 0)
        v_axis = vec3(0, 0, 1)
        origin = vec3(0, 5, 0)
        direction = vec3(0, -1, 0)
        t, nx, ny, nz, u, v = cylinder_intersect(
            origin, direction, center, axis, u_axis, v_axis, 1.0, 1.0, 2.0, 0.001, 1e30
        )
        assert t == pytest.approx(4.0)
        np.testing.assert_allclose([nx, ny, nz], [0.0, 1.0, 0.0], atol=1e-12)

    def test_miss(self):
        center = vec3(0, 0, 0)
        axis = vec3(0, 1, 0)
        u_axis = vec3(1, 0, 0)
        v_axis = vec3(0, 0, 1)
        origin = vec3(5, 3, 0)
        direction = vec3(-1, 0, 0)
        t, nx, ny, nz, u, v = cylinder_intersect(
            origin, direction, center, axis, u_axis, v_axis, 1.0, 1.0, 2.0, 0.001, 1e30
        )
        assert t == pytest.approx(-1.0)


# ---------------------------------------------------------------------------
# Color / material helpers
# ---------------------------------------------------------------------------


class TestLinearToSrgb:
    def test_zero(self):
        assert linear_to_srgb_value(0.0) == pytest.approx(0.0)

    def test_one(self):
        assert linear_to_srgb_value(1.0) == pytest.approx(1.0)

    def test_linear_region(self):
        val = 0.001
        assert linear_to_srgb_value(val) == pytest.approx(12.92 * val)

    def test_gamma_region(self):
        val = 0.5
        expected = 1.055 * (val ** (1.0 / 2.4)) - 0.055
        assert linear_to_srgb_value(val) == pytest.approx(expected)

    def test_clamps_negative(self):
        assert linear_to_srgb_value(-0.5) == pytest.approx(0.0)

    def test_clamps_above_one(self):
        assert linear_to_srgb_value(1.5) == pytest.approx(1.0)


class TestSchlickReflectance:
    def test_perpendicular_incidence(self):
        # At cosine=1 (head-on), reflectance = R0
        r = schlick_reflectance(1.0, 1.5)
        r0 = ((1.0 - 1.5) / (1.0 + 1.5)) ** 2
        assert r == pytest.approx(r0)

    def test_grazing_angle(self):
        # At cosine~0 (grazing), reflectance approaches 1
        r = schlick_reflectance(0.001, 1.5)
        assert r > 0.9

    def test_same_medium_head_on(self):
        # Same medium (ratio=1) means R0=0; at cosine=1 reflectance = R0 = 0
        assert schlick_reflectance(1.0, 1.0) == pytest.approx(0.0)

    def test_same_medium_oblique(self):
        # R0=0 but Schlick's (1-cos)^5 term is non-zero at oblique angles
        expected = (1.0 - 0.5) ** 5  # 0.03125
        assert schlick_reflectance(0.5, 1.0) == pytest.approx(expected)
