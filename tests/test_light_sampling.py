"""Tests for direct light sampling: it must reduce noise without changing the result."""

import numpy as np
import pytest

from raytracer import sampling
from raytracer.bvh import BVHNode
from raytracer.hit import HittableList
from raytracer.jit import kernels
from raytracer.jit.path_tracer import STACK_SIZE, trace_path
from raytracer.jit.scene import compile_scene
from raytracer.lights import LightSampler
from raytracer.materials import Dielectric, DiffuseLight, Lambertian, Metal
from raytracer.ray import Ray
from raytracer.renderer import ray_color, render
from raytracer.shapes import Cube, Cylinder, Plane, Sphere, Triangle
from raytracer.vec3 import vec3
from scenes import SCENE_REGISTRY

LIGHT = DiffuseLight(emit_color=vec3(4.0, 3.0, 2.0))
GRAY = Lambertian(albedo=vec3(0.6, 0.6, 0.6))
BLACK = np.zeros(3)

SPHERE = Sphere(center=vec3(0, 2, 0), radius=0.8, material=LIGHT)
CUBE = Cube(minimum=vec3(-1, 1, -0.5), maximum=vec3(0.5, 2, 1), material=LIGHT)
PANEL = Cube(minimum=vec3(-1, 2, -1), maximum=vec3(1, 2, 1), material=LIGHT)
TRIANGLE = Triangle(v0=vec3(-1, 1, 0), v1=vec3(1, 1.5, 0.5), v2=vec3(0, 2, -1), material=LIGHT)


@pytest.mark.parametrize(
    ("shape", "origin"),
    [
        pytest.param(SPHERE, vec3(0.5, 0, 0.2), id="sphere"),
        pytest.param(SPHERE, vec3(0.2, 2.3, 0.1), id="inside-sphere"),
        pytest.param(CUBE, vec3(0, 0, 0), id="cube-one-face"),
        pytest.param(CUBE, vec3(2, 0, -1.5), id="cube-three-faces"),
        pytest.param(CUBE, vec3(0.1, 1.4, 0.2), id="inside-cube"),
        pytest.param(PANEL, vec3(0.3, 0, 0), id="flat-cube"),
        pytest.param(TRIANGLE, vec3(0, 0, 0), id="triangle"),
    ],
)
def test_density_matches_sampled_directions(shape, origin) -> None:
    """The mean of 1/pdf over samples must be the solid angle of the shape."""
    rng = np.random.default_rng(0)
    count = 20_000

    inverse_pdfs = []
    for _ in range(count):
        ray = Ray(origin=origin, direction=shape.sample_direction(origin=origin, rng=rng))
        assert np.linalg.norm(ray.direction) == pytest.approx(1.0)
        record = shape.hit(ray=ray, t_min=1e-6, t_max=float("inf"))
        if record is not None:  # rounding may push samples off the edge
            inverse_pdfs.append(1.0 / shape.direction_pdf(ray=ray, record=record))
    assert len(inverse_pdfs) > 0.99 * count

    # Reference: fraction of uniformly distributed directions that hit the shape
    directions = rng.normal(size=(count, 3))
    hits = [shape.hit(Ray(origin, d), 1e-6, float("inf")) is not None for d in directions]
    fraction = np.mean(hits)
    solid_angle = 4.0 * np.pi * fraction
    reference_error = 4.0 * np.pi * np.sqrt(fraction * (1.0 - fraction) / count)
    sampling_error = np.std(inverse_pdfs) / np.sqrt(count)
    tolerance = 5.0 * np.hypot(reference_error, sampling_error) + 1e-9
    assert np.sum(inverse_pdfs) / count == pytest.approx(solid_angle, abs=tolerance)


def test_density_does_not_depend_on_direction_length() -> None:
    origin = vec3(0, 0, 0)
    for shape in (SPHERE, CUBE, TRIANGLE):
        direction = shape.sample_direction(origin=origin, rng=np.random.default_rng(1))
        pdfs = []
        for scale in (1.0, 3.0):
            ray = Ray(origin=origin, direction=scale * direction)
            record = shape.hit(ray=ray, t_min=1e-6, t_max=float("inf"))
            pdfs.append(shape.direction_pdf(ray=ray, record=record))
        assert pdfs[0] == pytest.approx(pdfs[1])


def test_power_heuristic_weights_add_up_to_one() -> None:
    for a, b in [(1.0, 2.0), (0.0, 1.0), (1e200, 1e-200)]:
        total = sampling.power_heuristic(a, b)
        total += sampling.power_heuristic(b, a) if b > 0.0 else 0.0
        assert total == pytest.approx(1.0)


def test_compiled_kernels_match_python() -> None:
    rng = np.random.default_rng(2)
    for _ in range(50):
        a, b, c, d = rng.uniform(-3.0, 3.0, size=(4, 3))
        low, high = np.minimum(b, c), np.maximum(b, c)
        r1, r2, r3 = rng.random(3)
        calls = {
            "power_heuristic": (r1, r2),
            "area_pdf": (a, r1, b / np.linalg.norm(b), r2),
            "sphere_sample_direction": (a, b, 1.0, r1, r2),
            "sphere_direction_pdf": (a, b, 1.0),
            "triangle_area": (b, c, d),
            "triangle_sample_direction": (a, b, c, d, r1, r2),
            "cube_visible_area": (a, low, high),
            "cube_sample_direction": (a, low, high, r1, r2, r3),
        }
        for name, args in calls.items():
            expected = getattr(sampling, name)(*args)
            np.testing.assert_allclose(getattr(kernels, name)(*args), expected, atol=1e-12)


class TestLightSampler:
    def test_finds_supported_lights_in_nested_containers(self) -> None:
        cylinder = Cylinder(vec3(0, 0, 0), vec3(0, 1, 0), radius=1.0, height=1.0, material=LIGHT)
        plane = Plane(point=vec3(0, 5, 0), normal=vec3(0, -1, 0), material=LIGHT)
        gray = Sphere(center=vec3(3, 0, 0), radius=1.0, material=GRAY)
        world = HittableList([plane, cylinder, BVHNode([SPHERE, gray, CUBE]), TRIANGLE, SPHERE])
        lights = LightSampler(world).lights
        assert len(lights) == 3
        assert set(lights) == {SPHERE, CUBE, TRIANGLE}


def _mean_compiled(world, ray: Ray, depth: int, light_sampling: bool, count: int, sky=BLACK):
    """Return mean and standard error of the compiled path tracer for one ray."""
    scene = compile_scene(world, light_sampling=light_sampling)
    stack = np.empty(STACK_SIZE, dtype=np.int64)
    args = (scene, ray.origin, ray.direction, depth, sky, sky, stack)
    colors = np.array([trace_path(*args) for _ in range(count)])
    return colors.mean(axis=0), colors.std(axis=0) / np.sqrt(count)


def test_sphere_light_matches_analytic_irradiance() -> None:
    """A sphere straight above a diffuse floor reflects ``albedo * L * (r / d)^2``."""
    floor = Plane(point=vec3(0, 0, 0), normal=vec3(0, 1, 0), material=GRAY)
    light = Sphere(center=vec3(0, 3, 0), radius=0.5, material=LIGHT)
    world = HittableList([floor, light])
    ray = Ray(origin=vec3(2, 1, 0), direction=vec3(-2, -1, 0))
    expected = 0.6 * vec3(4.0, 3.0, 2.0) * (0.5 / 3.0) ** 2

    mean, _ = _mean_compiled(world, ray, depth=2, light_sampling=True, count=5000)
    np.testing.assert_allclose(mean, expected, rtol=0.02)

    # The Python renderer also sees the sky, so compare it without the light's share
    rng = np.random.default_rng(3)
    lights = LightSampler(world)
    colors = [ray_color(ray, world, 2, rng, lights=lights) for _ in range(3000)]
    sky_only = [ray_color(ray, HittableList([floor]), 2, rng) for _ in range(3000)]
    blocked_sky = 0.6 * vec3(0.5, 0.7, 1.0) * (0.5 / 3.0) ** 2  # sky hidden by the sphere
    actual = np.mean(colors, axis=0) - np.mean(sky_only, axis=0) + blocked_sky
    np.testing.assert_allclose(actual, expected, atol=0.01)


def _many_lights_scene() -> HittableList:
    """Room with every kind of light, shadows, and non-diffuse materials."""
    return HittableList(
        [
            Plane(point=vec3(0, 0, 0), normal=vec3(0, 1, 0), material=GRAY),
            Sphere(center=vec3(-2, 1.5, 0), radius=0.4, material=LIGHT),
            Cube(minimum=vec3(1, 2, -1), maximum=vec3(2, 2.2, 1), material=LIGHT),
            Triangle(vec3(-1, 2, -2), vec3(1, 2, -2), vec3(0, 3, -2), material=LIGHT),
            Cylinder(vec3(0, 3, 2), vec3(1, 0, 0), radius=0.3, height=2.0, material=LIGHT),
            Sphere(center=vec3(0, 0.6, 0), radius=0.5, material=GRAY),
            Sphere(center=vec3(0.9, 0.4, 0.6), radius=0.4, material=Dielectric(1.5)),
            Sphere(center=vec3(-0.9, 0.4, 0.6), radius=0.4, material=Metal(vec3(1, 1, 1), 0.2)),
        ]
    )


@pytest.mark.parametrize("depth", [1, 2, 3, 8])
@pytest.mark.parametrize(
    "target", [(0.3, 0, 0.8), (-1.2, 0, 0.1), (0.1, 1.0, 0.1), (-0.9, 0.6, 1)]
)
def test_expected_color_is_unchanged(depth: int, target: tuple) -> None:
    world = _many_lights_scene()
    origin = vec3(0, 2, 5)
    ray = Ray(origin=origin, direction=vec3(*target) - origin)
    sky = vec3(0.1, 0.1, 0.2)
    with_mean, with_error = _mean_compiled(world, ray, depth, True, 20_000, sky)
    without_mean, without_error = _mean_compiled(world, ray, depth, False, 20_000, sky)
    tolerance = 5.0 * np.hypot(with_error, without_error) + 1e-9
    assert np.all(np.abs(with_mean - without_mean) < tolerance)


def test_expected_color_is_unchanged_in_python_backend() -> None:
    world = _many_lights_scene()
    rng = np.random.default_rng(4)
    lights = LightSampler(world)
    origin = vec3(0, 2, 5)
    ray = Ray(origin=origin, direction=vec3(0.3, 0, 0.8) - origin)

    sampled = np.array([ray_color(ray, world, 4, rng, lights=lights) for _ in range(3000)])
    plain = np.array([ray_color(ray, world, 4, rng) for _ in range(12_000)])
    error = np.hypot(sampled.std(axis=0) / np.sqrt(3000), plain.std(axis=0) / np.sqrt(12_000))
    assert np.all(np.abs(sampled.mean(axis=0) - plain.mean(axis=0)) < 5.0 * error)


def _cornell(backend: str, light_sampling: bool, size: int, spp: int, seed: int = 0):
    camera, world = SCENE_REGISTRY["cornell_box"]()
    return render(
        camera=camera,
        world=world,
        image_width=size,
        image_height=size,
        samples_per_pixel=spp,
        max_depth=8,
        rng=np.random.default_rng(seed),
        backend=backend,
        light_sampling=light_sampling,
    ).astype(float)


@pytest.mark.parametrize("backend", ["python", "compiled"])
def test_light_sampling_reduces_noise(backend: str) -> None:
    reference = _cornell("compiled", light_sampling=True, size=16, spp=2000, seed=1)
    errors = [
        np.sqrt(np.mean((_cornell(backend, enabled, size=16, spp=8) - reference) ** 2))
        for enabled in (True, False)
    ]
    assert errors[0] < 0.5 * errors[1]


@pytest.mark.parametrize("backend", ["python", "compiled"])
def test_scenes_without_lights_are_unaffected(backend: str) -> None:
    camera, world = SCENE_REGISTRY["three_spheres"]()
    images = [
        render(
            camera,
            world,
            16,
            9,
            samples_per_pixel=2,
            rng=np.random.default_rng(0),
            backend=backend,
            light_sampling=enabled,
        )
        for enabled in (True, False)
    ]
    np.testing.assert_array_equal(images[0], images[1])


def test_python_workers_give_the_same_image_with_lights() -> None:
    camera, world = SCENE_REGISTRY["cornell_box"]()
    images = [
        render(
            camera, world, 8, 8, samples_per_pixel=2, rng=np.random.default_rng(0), workers=workers
        )
        for workers in (1, 2)
    ]
    np.testing.assert_array_equal(images[0], images[1])
