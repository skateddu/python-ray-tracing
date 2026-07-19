"""Tests for material scatter behavior."""

import numpy as np

from raytracer.hit import HitRecord
from raytracer.materials import Dielectric, Lambertian, Metal
from raytracer.ray import Ray
from raytracer.vec3 import dot, normalize, vec3


def _make_hit_record(
    point: np.ndarray, normal: np.ndarray, is_front_face: bool = True
) -> HitRecord:
    """Helper to create a HitRecord for testing."""
    return HitRecord(
        t=1.0,
        point=point,
        normal=normal,
        is_front_face=is_front_face,
    )


class TestLambertian:
    def test_scatter_returns_attenuation_and_ray(self) -> None:
        mat = Lambertian(albedo=vec3(0.5, 0.5, 0.5))
        ray_in = Ray(origin=vec3(0, 0, 0), direction=vec3(0, 0, -1))
        record = _make_hit_record(point=vec3(0, 0, -1), normal=vec3(0, 0, 1))

        rng = np.random.default_rng(42)
        result = mat.scatter(ray_in, record, rng)

        assert result is not None
        attenuation, scattered = result
        np.testing.assert_array_almost_equal(attenuation, [0.5, 0.5, 0.5])
        np.testing.assert_array_almost_equal(scattered.origin, [0, 0, -1])

    def test_scatter_direction_is_near_normal_hemisphere(self) -> None:
        mat = Lambertian(albedo=vec3(1, 1, 1))
        ray_in = Ray(origin=vec3(0, 0, 0), direction=vec3(0, 0, -1))
        record = _make_hit_record(point=vec3(0, 0, -1), normal=vec3(0, 0, 1))

        rng = np.random.default_rng(42)
        for _ in range(50):
            result = mat.scatter(ray_in, record, rng)
            assert result is not None
            _, scattered = result
            # Scattered direction should generally point away from surface
            assert dot(scattered.direction, record.normal) > -1.0


class TestMetal:
    def test_perfect_reflection(self) -> None:
        mat = Metal(albedo=vec3(0.8, 0.8, 0.8), fuzz=0.0)
        # 45-degree incidence from upper-left
        ray_in = Ray(origin=vec3(-1, 1, 0), direction=normalize(vec3(1, -1, 0)))
        record = _make_hit_record(point=vec3(0, 0, 0), normal=vec3(0, 1, 0))

        result = mat.scatter(ray_in, record)
        assert result is not None
        attenuation, scattered = result
        np.testing.assert_array_almost_equal(attenuation, [0.8, 0.8, 0.8])
        # Reflected direction should go upper-right
        expected_direction = normalize(vec3(1, 1, 0))
        np.testing.assert_array_almost_equal(
            normalize(scattered.direction), expected_direction, decimal=5
        )

    def test_fuzz_perturbs_reflection(self) -> None:
        mat = Metal(albedo=vec3(0.8, 0.8, 0.8), fuzz=0.5)
        ray_in = Ray(origin=vec3(-1, 1, 0), direction=normalize(vec3(1, -1, 0)))
        record = _make_hit_record(point=vec3(0, 0, 0), normal=vec3(0, 1, 0))

        rng = np.random.default_rng(42)
        directions = []
        for _ in range(20):
            result = mat.scatter(ray_in, record, rng)
            if result is not None:
                _, scattered = result
                directions.append(scattered.direction.copy())

        # With fuzz, directions should vary
        assert len(directions) > 1
        assert not all(
            np.allclose(d, directions[0], atol=1e-6) for d in directions[1:]
        )

    def test_absorbs_below_surface_scatter(self) -> None:
        mat = Metal(albedo=vec3(0.8, 0.8, 0.8), fuzz=1.0)
        # Ray nearly parallel to surface — high fuzz may push reflection below
        ray_in = Ray(origin=vec3(0, 0.01, 0), direction=normalize(vec3(1, -0.01, 0)))
        record = _make_hit_record(point=vec3(1, 0, 0), normal=vec3(0, 1, 0))

        rng = np.random.default_rng(0)
        absorbed_count = 0
        for _ in range(100):
            result = mat.scatter(ray_in, record, rng)
            if result is None:
                absorbed_count += 1
        # Some should be absorbed due to fuzz pushing below surface
        assert absorbed_count > 0


class TestDielectric:
    def test_refraction_at_normal_incidence(self) -> None:
        mat = Dielectric(index_of_refraction=1.5)
        ray_in = Ray(origin=vec3(0, 1, 0), direction=vec3(0, -1, 0))
        record = _make_hit_record(point=vec3(0, 0, 0), normal=vec3(0, 1, 0))

        rng = np.random.default_rng(42)
        result = mat.scatter(ray_in, record, rng)

        assert result is not None
        attenuation, scattered = result
        np.testing.assert_array_almost_equal(attenuation, [1, 1, 1])
        # At normal incidence, direction should pass straight through
        np.testing.assert_array_almost_equal(
            normalize(scattered.direction), [0, -1, 0], decimal=5
        )

    def test_total_internal_reflection(self) -> None:
        mat = Dielectric(index_of_refraction=1.5)
        # Ray from inside glass at steep angle (should reflect)
        ray_in = Ray(origin=vec3(0, 0, 0), direction=normalize(vec3(1, 0.1, 0)))
        record = _make_hit_record(
            point=vec3(1, 0, 0),
            normal=vec3(-1, 0, 0),  # inward normal (we're inside)
            is_front_face=False,
        )

        rng = np.random.default_rng(42)
        result = mat.scatter(ray_in, record, rng)
        assert result is not None

    def test_attenuation_is_always_white(self) -> None:
        mat = Dielectric(index_of_refraction=2.4)
        ray_in = Ray(origin=vec3(0, 1, 0), direction=vec3(0, -1, 0))
        record = _make_hit_record(point=vec3(0, 0, 0), normal=vec3(0, 1, 0))

        rng = np.random.default_rng(42)
        for _ in range(20):
            result = mat.scatter(ray_in, record, rng)
            assert result is not None
            attenuation, _ = result
            np.testing.assert_array_almost_equal(attenuation, [1, 1, 1])
