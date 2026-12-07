"""Tests for texture coordinates on cubes and planes."""

import numpy as np
from PIL import Image
import pytest

from raytracer import uv
from raytracer.camera import Camera
from raytracer.hit import HittableList
from raytracer.jit import kernels
from raytracer.materials import DiffuseLight
from raytracer.ray import Ray
from raytracer.renderer import render
from raytracer.shapes import Cube, Plane
from raytracer.textures import ImageTexture
from raytracer.vec3 import cross, normalize, vec3

INFINITY = float("inf")
DIRECTIONS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


def _expected_up(normal: np.ndarray) -> np.ndarray:
    """Return the direction in which v should grow on an axis-aligned surface."""
    if normal[1] == 0.0:
        return vec3(0, 1, 0)
    return vec3(0, 0, -normal[1])


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_cube_faces_show_the_full_image_upright(direction: tuple) -> None:
    normal = vec3(*direction)
    up = _expected_up(normal)
    right = cross(up, normal)
    center, half_size = vec3(1, 2, 3), vec3(0.5, 1.0, 2.0)
    cube = Cube(minimum=center - half_size, maximum=center + half_size)

    for u in (0.1, 0.5, 0.8):
        for v in (0.2, 0.9):
            offset = normal * 5.0 + (2 * u - 1) * right + (2 * v - 1) * up
            ray = Ray(origin=center + half_size * offset, direction=-normal)
            record = cube.hit(ray, 0.001, INFINITY)
            assert (record.u, record.v) == pytest.approx((u, v))


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_plane_tiles_repeat_and_are_upright(direction: tuple) -> None:
    normal = vec3(*direction)
    up = _expected_up(normal)
    right = cross(up, normal)
    corner = vec3(1, 2, 3)
    plane = Plane(point=corner, normal=normal, tile_size=2.0)

    for tile_u, tile_v in [(0, 0), (3, -2), (-1, 5)]:
        offset = 2.0 * ((tile_u + 0.3) * right + (tile_v + 0.8) * up)
        ray = Ray(origin=corner + offset + normal, direction=-normal)
        record = plane.hit(ray, 0.001, INFINITY)
        assert (record.u, record.v) == pytest.approx((0.3, 0.8))


def test_tilted_plane_axes_are_orthonormal() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        normal = normalize(rng.normal(size=3))
        plane = Plane(point=vec3(0, 0, 0), normal=normal)
        frame = np.array([plane._u_axis, plane._v_axis, normal])
        np.testing.assert_allclose(frame @ frame.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(frame) == pytest.approx(1.0)  # not mirrored


@pytest.mark.parametrize("tile_size", [0.0, -1.0])
def test_invalid_tile_size_is_rejected(tile_size: float) -> None:
    with pytest.raises(ValueError, match="tile_size"):
        Plane(point=vec3(0, 0, 0), normal=vec3(0, 1, 0), tile_size=tile_size)


def test_flat_cube_has_finite_coordinates() -> None:
    assert uv.cube_uv(vec3(0.5, 1, 0), vec3(0, 1, 0), vec3(1, 1, 0), 1, 1.0) == (0.5, 1.0)


def test_compiled_kernels_match_python() -> None:
    rng = np.random.default_rng(1)
    for _ in range(50):
        a, b, point, normal = rng.uniform(-3.0, 3.0, size=(4, 3))
        low, high = np.minimum(a, b), np.maximum(a, b)
        for axis in range(3):
            for side in (-1.0, 1.0):
                args = (point, low, high, axis, side)
                assert kernels.cube_uv(*args) == pytest.approx(uv.cube_uv(*args))
        plane = Plane(point=a, normal=normalize(normal), tile_size=1.7)
        args = (point, plane.point, plane._u_axis, plane._v_axis, plane.tile_size)
        assert kernels.plane_uv(*args) == pytest.approx(uv.plane_uv(*args))


@pytest.mark.parametrize("backend", ["python", "compiled"])
@pytest.mark.parametrize("shape_type", ["cube", "plane"])
def test_rendered_texture_matches_image(tmp_path, backend: str, shape_type: str) -> None:
    """Looking straight at an emissive textured face must reproduce the image."""
    pixels = np.array(
        [[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [255, 255, 255]]], dtype=np.uint8
    )
    path = tmp_path / "image.png"
    Image.fromarray(pixels).save(path)
    material = DiffuseLight(emit_color=ImageTexture(path=path))
    if shape_type == "cube":
        shape = Cube(minimum=vec3(-1, -1, -2), maximum=vec3(1, 1, 0), material=material)
    else:
        shape = Plane(vec3(-1, -1, 0), vec3(0, 0, 1), material=material, tile_size=2.0)

    camera = Camera(
        lookfrom=vec3(0, 0, 1),
        lookat=vec3(0, 0, 0),
        vup=vec3(0, 1, 0),
        vertical_fov=89.99,  # the view spans the 2x2 face
        aspect_ratio=1.0,
    )
    image = render(camera, HittableList([shape]), 2, 2, samples_per_pixel=1, backend=backend)
    np.testing.assert_array_equal(image, pixels)
