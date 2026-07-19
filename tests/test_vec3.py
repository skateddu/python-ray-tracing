"""Tests for vec3 module operations."""

import numpy as np
import pytest

from raytracer.vec3 import (
    cross,
    dot,
    is_near_zero,
    length,
    length_squared,
    normalize,
    random_in_unit_disk,
    random_in_unit_sphere,
    random_unit_vector,
    reflect,
    refract,
    vec3,
)


class TestVec3Creation:
    def test_vec3_creates_float64_array(self) -> None:
        v = vec3(1.0, 2.0, 3.0)
        assert v.dtype == np.float64
        assert v.shape == (3,)

    def test_vec3_stores_correct_values(self) -> None:
        v = vec3(1.0, -2.5, 3.7)
        np.testing.assert_array_almost_equal(v, [1.0, -2.5, 3.7])

    def test_vec3_from_integers(self) -> None:
        v = vec3(1, 2, 3)
        assert v.dtype == np.float64


class TestLengthOperations:
    def test_length_squared_unit_x(self) -> None:
        assert length_squared(vec3(1, 0, 0)) == pytest.approx(1.0)

    def test_length_squared_arbitrary(self) -> None:
        assert length_squared(vec3(1, 2, 3)) == pytest.approx(14.0)

    def test_length_unit_x(self) -> None:
        assert length(vec3(1, 0, 0)) == pytest.approx(1.0)

    def test_length_arbitrary(self) -> None:
        assert length(vec3(3, 4, 0)) == pytest.approx(5.0)

    def test_length_zero_vector(self) -> None:
        assert length(vec3(0, 0, 0)) == pytest.approx(0.0)


class TestNormalize:
    def test_normalize_unit_vector_unchanged(self) -> None:
        v = normalize(vec3(1, 0, 0))
        np.testing.assert_array_almost_equal(v, [1, 0, 0])

    def test_normalize_produces_unit_length(self) -> None:
        v = normalize(vec3(3, 4, 0))
        assert length(v) == pytest.approx(1.0)

    def test_normalize_preserves_direction(self) -> None:
        v = normalize(vec3(2, 0, 0))
        np.testing.assert_array_almost_equal(v, [1, 0, 0])


class TestDotProduct:
    def test_dot_orthogonal_vectors(self) -> None:
        assert dot(vec3(1, 0, 0), vec3(0, 1, 0)) == pytest.approx(0.0)

    def test_dot_parallel_vectors(self) -> None:
        assert dot(vec3(1, 0, 0), vec3(3, 0, 0)) == pytest.approx(3.0)

    def test_dot_antiparallel_vectors(self) -> None:
        assert dot(vec3(1, 0, 0), vec3(-1, 0, 0)) == pytest.approx(-1.0)

    def test_dot_arbitrary(self) -> None:
        assert dot(vec3(1, 2, 3), vec3(4, 5, 6)) == pytest.approx(32.0)


class TestCrossProduct:
    def test_cross_x_cross_y_equals_z(self) -> None:
        result = cross(vec3(1, 0, 0), vec3(0, 1, 0))
        np.testing.assert_array_almost_equal(result, [0, 0, 1])

    def test_cross_y_cross_x_equals_neg_z(self) -> None:
        result = cross(vec3(0, 1, 0), vec3(1, 0, 0))
        np.testing.assert_array_almost_equal(result, [0, 0, -1])

    def test_cross_parallel_is_zero(self) -> None:
        result = cross(vec3(1, 0, 0), vec3(2, 0, 0))
        np.testing.assert_array_almost_equal(result, [0, 0, 0])


class TestReflect:
    def test_reflect_perpendicular_incidence(self) -> None:
        v = vec3(0, -1, 0)
        n = vec3(0, 1, 0)
        reflected = reflect(v, n)
        np.testing.assert_array_almost_equal(reflected, [0, 1, 0])

    def test_reflect_45_degree_incidence(self) -> None:
        v = normalize(vec3(1, -1, 0))
        n = vec3(0, 1, 0)
        reflected = reflect(v, n)
        expected = normalize(vec3(1, 1, 0))
        np.testing.assert_array_almost_equal(reflected, expected)


class TestRefract:
    def test_refract_perpendicular_no_bending(self) -> None:
        uv = vec3(0, -1, 0)
        n = vec3(0, 1, 0)
        refracted = refract(uv, n, 1.0)
        np.testing.assert_array_almost_equal(refracted, [0, -1, 0])

    def test_refract_air_to_glass(self) -> None:
        uv = normalize(vec3(1, -1, 0))
        n = vec3(0, 1, 0)
        refracted = refract(uv, n, 1.0 / 1.5)
        # Refracted ray should bend toward normal (smaller angle)
        assert length(refracted) == pytest.approx(1.0, abs=1e-6)
        assert refracted[1] < 0  # still going downward


class TestRandomVectors:
    def test_random_in_unit_sphere_inside_bounds(self) -> None:
        rng = np.random.default_rng(42)
        for _ in range(100):
            point = random_in_unit_sphere(rng)
            assert length(point) < 1.0

    def test_random_unit_vector_has_unit_length(self) -> None:
        rng = np.random.default_rng(42)
        for _ in range(100):
            v = random_unit_vector(rng)
            assert length(v) == pytest.approx(1.0, abs=1e-6)

    def test_random_in_unit_disk_inside_bounds_and_z_zero(self) -> None:
        rng = np.random.default_rng(42)
        for _ in range(100):
            point = random_in_unit_disk(rng)
            assert point[0] ** 2 + point[1] ** 2 < 1.0
            assert point[2] == 0.0


class TestIsNearZero:
    def test_zero_vector_is_near_zero(self) -> None:
        assert is_near_zero(vec3(0, 0, 0)) is True

    def test_tiny_vector_is_near_zero(self) -> None:
        assert is_near_zero(vec3(1e-9, -1e-9, 1e-10)) is True

    def test_non_zero_vector_is_not_near_zero(self) -> None:
        assert is_near_zero(vec3(1, 0, 0)) is False
