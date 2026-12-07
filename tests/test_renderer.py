"""Tests for the renderer and camera modules."""

import numpy as np
import pytest

from raytracer.camera import Camera
from raytracer.hit import HittableList
from raytracer.materials import Lambertian
from raytracer.ray import Ray
from raytracer.renderer import ray_color, render
from raytracer.shapes.sphere import Sphere
from raytracer.vec3 import vec3


class TestRayColor:
    def test_miss_returns_sky_gradient(self) -> None:
        world = HittableList()
        upward_ray = Ray(origin=vec3(0, 0, 0), direction=vec3(0, 1, 0))
        color = ray_color(ray=upward_ray, world=world, remaining_depth=10)
        # Looking straight up should be mostly blue
        assert color[2] > color[0]

    def test_miss_at_horizon_returns_white(self) -> None:
        world = HittableList()
        horizontal_ray = Ray(origin=vec3(0, 0, 0), direction=vec3(0, 0, -1))
        color = ray_color(ray=horizontal_ray, world=world, remaining_depth=10)
        # Horizontal ray: blend ~0.5, so mixed white/blue
        assert color[0] > 0.5
        assert color[1] > 0.5

    def test_depth_zero_returns_black(self) -> None:
        world = HittableList()
        ray = Ray(origin=vec3(0, 0, 0), direction=vec3(0, 0, -1))
        color = ray_color(ray=ray, world=world, remaining_depth=0)
        np.testing.assert_array_almost_equal(color, [0, 0, 0])

    def test_hit_without_material_returns_normal_color(self) -> None:
        sphere = Sphere(center=vec3(0, 0, -1), radius=0.5)
        world = HittableList([sphere])
        ray = Ray(origin=vec3(0, 0, 0), direction=vec3(0, 0, -1))
        color = ray_color(ray=ray, world=world, remaining_depth=10)
        # Normal-based coloring: all components should be in [0, 1]
        assert all(0.0 <= component <= 1.0 for component in color)


class TestRender:
    def test_render_produces_correct_shape(self) -> None:
        camera = Camera(
            lookfrom=vec3(0, 0, 0),
            lookat=vec3(0, 0, -1),
            vup=vec3(0, 1, 0),
            vertical_fov=90.0,
            aspect_ratio=2.0,
        )
        world = HittableList()
        image = render(
            camera=camera,
            world=world,
            image_width=4,
            image_height=2,
            samples_per_pixel=1,
        )
        assert image.shape == (2, 4, 3)
        assert image.dtype == np.uint8

    def test_render_with_sphere_has_nonuniform_pixels(self) -> None:
        camera = Camera(
            lookfrom=vec3(0, 0, 0),
            lookat=vec3(0, 0, -1),
            vup=vec3(0, 1, 0),
            vertical_fov=90.0,
            aspect_ratio=2.0,
        )
        sphere = Sphere(center=vec3(0, 0, -1), radius=0.5)
        world = HittableList([sphere])
        image = render(
            camera=camera,
            world=world,
            image_width=10,
            image_height=5,
            samples_per_pixel=1,
            rng=np.random.default_rng(42),
        )
        # Sphere should create variation -- not all pixels identical
        unique_colors = len(np.unique(image.reshape(-1, 3), axis=0))
        assert unique_colors > 1

    def test_render_with_workers_produces_correct_shape(self) -> None:
        camera = Camera(
            lookfrom=vec3(0, 0, 0),
            lookat=vec3(0, 0, -1),
            vup=vec3(0, 1, 0),
            vertical_fov=90.0,
            aspect_ratio=2.0,
        )
        sphere = Sphere(center=vec3(0, 0, -1), radius=0.5)
        world = HittableList([sphere])
        image = render(
            camera=camera,
            world=world,
            image_width=10,
            image_height=5,
            samples_per_pixel=1,
            rng=np.random.default_rng(42),
            workers=2,
        )
        assert image.shape == (5, 10, 3)
        assert image.dtype == np.uint8

    def test_render_with_workers_is_reproducible_given_seed(self) -> None:
        camera = Camera(
            lookfrom=vec3(0, 0, 0),
            lookat=vec3(0, 0, -1),
            vup=vec3(0, 1, 0),
            vertical_fov=90.0,
            aspect_ratio=2.0,
        )
        sphere = Sphere(center=vec3(0, 0, -1), radius=0.5)
        world = HittableList([sphere])

        def _render() -> np.ndarray:
            return render(
                camera=camera,
                world=world,
                image_width=10,
                image_height=5,
                samples_per_pixel=2,
                rng=np.random.default_rng(42),
                workers=3,
            )

        first = _render()
        second = _render()
        np.testing.assert_array_equal(first, second)

    def test_image_does_not_depend_on_worker_count(self) -> None:
        camera = Camera(
            lookfrom=vec3(0, 0, 0),
            lookat=vec3(0, 0, -1),
            vup=vec3(0, 1, 0),
            vertical_fov=90.0,
            aspect_ratio=2.0,
        )
        material = Lambertian(albedo=vec3(0.5, 0.5, 0.5))
        world = HittableList([Sphere(center=vec3(0, 0, -1), radius=0.5, material=material)])
        images = [
            render(
                camera=camera,
                world=world,
                image_width=10,
                image_height=5,
                samples_per_pixel=2,
                rng=np.random.default_rng(42),
                workers=workers,
            )
            for workers in (1, 2, 8)
        ]
        np.testing.assert_array_equal(images[0], images[1])
        np.testing.assert_array_equal(images[0], images[2])

    @pytest.mark.parametrize(("width", "height"), [(1, 1), (1, 3), (3, 1)])
    def test_render_single_pixel_dimensions(self, width: int, height: int) -> None:
        camera = Camera(
            lookfrom=vec3(0, 0, 0),
            lookat=vec3(0, 0, -1),
            vup=vec3(0, 1, 0),
            vertical_fov=90.0,
            aspect_ratio=width / height,
        )
        image = render(
            camera=camera,
            world=HittableList(),
            image_width=width,
            image_height=height,
            samples_per_pixel=1,
        )
        assert image.shape == (height, width, 3)

    def test_samples_stay_inside_viewport(self) -> None:
        class RecordingCamera(Camera):
            def get_ray(self, viewport_u, viewport_v, rng=None):
                samples.append((viewport_u, viewport_v))
                return super().get_ray(viewport_u, viewport_v, rng)

        samples: list[tuple[float, float]] = []
        camera = RecordingCamera(
            lookfrom=vec3(0, 0, 0),
            lookat=vec3(0, 0, -1),
            vup=vec3(0, 1, 0),
            vertical_fov=90.0,
            aspect_ratio=1.0,
        )
        render(
            camera=camera,
            world=HittableList(),
            image_width=4,
            image_height=4,
            samples_per_pixel=20,
            rng=np.random.default_rng(0),
        )
        assert np.min(samples) >= 0.0
        assert np.max(samples) <= 1.0
