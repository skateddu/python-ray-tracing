"""Tests for the compiled backend: it must agree with the object-based renderer."""

import numpy as np
from PIL import Image
import pytest

from raytracer.bvh import BVHNode
from raytracer.camera import Camera
from raytracer.hit import HittableList
from raytracer.jit.path_tracer import STACK_SIZE, closest_hit, surface_at, texture_value
from raytracer.jit.scene import compile_scene
from raytracer.materials import Dielectric, DiffuseLight, Lambertian, Metal
from raytracer.ray import Ray
from raytracer.renderer import render
from raytracer.shapes import Cube, Cylinder, Plane, Sphere, Triangle, TriangleMesh
from raytracer.textures import CheckerTexture, ImageTexture, SolidColor
from raytracer.vec3 import normalize, vec3
from scenes import SCENE_REGISTRY

GRAY = Lambertian(albedo=vec3(0.5, 0.5, 0.5))
STACK = np.empty(STACK_SIZE, dtype=np.int64)


def _random_shapes(rng: np.random.Generator, count: int) -> list:
    """Create ``count`` randomly placed shapes of every bounded kind."""
    shapes = []
    for _ in range(count):
        center = rng.uniform(-5.0, 5.0, size=3)
        size = rng.uniform(0.2, 1.0, size=3)
        axis = rng.normal(size=3)
        v0, v1, v2 = center + rng.uniform(-1.0, 1.0, size=(3, 3))
        uvs = tuple(tuple(uv) for uv in rng.random(size=(3, 2)))
        shapes += [
            Sphere(center=center, radius=size[0], material=GRAY),
            Sphere(center=center + 1.0, radius=-size[1], material=GRAY),
            Cube(minimum=center - size, maximum=center + size, material=GRAY),
            Cylinder(center=center, axis=axis, radius=size[0], height=size[1], material=GRAY),
            Triangle(v0=v0, v1=v1, v2=v2, material=GRAY),
            Triangle(v0=v0 + 1.0, v1=v1 + 1.0, v2=v2 + 1.0, material=GRAY, uvs=uvs),
            Triangle(v0 - 1.0, v1 - 1.0, v2 - 1.0, GRAY, normals=tuple(rng.normal(size=(3, 3)))),
        ]
    return shapes


def _assert_same_hits(world, rng: np.random.Generator, count: int = 500) -> None:
    """Compare compiled and object-based intersections on random rays."""
    scene = compile_scene(world)
    hit_count = 0
    for _ in range(count):
        ray = Ray(origin=rng.uniform(-6.0, 6.0, size=3), direction=rng.normal(size=3))
        expected = world.hit(ray=ray, t_min=0.001, t_max=float("inf"))
        shape, t = closest_hit(scene, ray.origin, ray.direction, STACK)
        if expected is None:
            assert shape == -1
            continue

        hit_count += 1
        assert shape >= 0
        assert t == pytest.approx(expected.t)
        geometric, shading, u, v = surface_at(scene, shape, t, ray.origin, ray.direction)
        sign = 1.0 if expected.is_front_face else -1.0
        np.testing.assert_allclose(geometric, sign * expected.geometric_normal, atol=1e-7)
        np.testing.assert_allclose(shading, sign * expected.normal, atol=1e-7)
        assert (u, v) == pytest.approx((expected.u, expected.v), abs=1e-7)
    assert hit_count > 0


class TestIntersectionParity:
    def test_mixed_shapes(self) -> None:
        rng = np.random.default_rng(1)
        plane = Plane(point=vec3(0, -3, 0), normal=normalize(vec3(0.1, 1, 0)), material=GRAY)
        _assert_same_hits(HittableList([plane, *_random_shapes(rng, count=8)]), rng)

    @pytest.mark.parametrize("count", [1, 2, 3])
    def test_small_scenes(self, count: int) -> None:
        rng = np.random.default_rng(2)
        _assert_same_hits(HittableList(_random_shapes(rng, count=1)[:count]), rng, count=2000)

    def test_only_unbounded_shapes(self) -> None:
        plane = Plane(point=vec3(0, -3, 0), normal=vec3(0, 1, 0), material=GRAY)
        _assert_same_hits(HittableList([plane]), np.random.default_rng(3))

    def test_nested_containers(self) -> None:
        rng = np.random.default_rng(4)
        plane = Plane(point=vec3(0, -3, 0), normal=vec3(0, 1, 0), material=GRAY)
        shapes = _random_shapes(rng, count=3)
        world = BVHNode([HittableList([plane, *shapes[:4]]), BVHNode(shapes[4:11]), *shapes[11:]])
        assert len(compile_scene(world).shape_kind) == len(shapes) + 1
        _assert_same_hits(world, rng)

    def test_mesh(self, tmp_path) -> None:
        path = tmp_path / "quad.obj"
        path.write_text(
            "v -4 -4 0\nv 4 -4 0\nv 4 4 0\nv -4 4 0\n"
            "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nf 1/1 2/2 3/3 4/4\n"
        )
        world = HittableList([TriangleMesh(path=path, material=GRAY)])
        _assert_same_hits(world, np.random.default_rng(5))

    def test_flat_cube_is_hit(self) -> None:
        panel = Cube(minimum=vec3(-1, 2, -1), maximum=vec3(1, 2, 1), material=GRAY)
        scene = compile_scene(HittableList([panel]))
        shape, t = closest_hit(scene, vec3(0, 0, 0), vec3(0, 1, 0), STACK)
        assert shape == 0
        assert t == pytest.approx(2.0)

    def test_empty_scene(self) -> None:
        scene = compile_scene(HittableList())
        assert closest_hit(scene, vec3(0, 0, 0), vec3(0, 0, -1), STACK)[0] == -1


def test_texture_parity(tmp_path) -> None:
    rng = np.random.default_rng(6)
    textures = [SolidColor(color=vec3(0.1, 0.2, 0.3))]
    for i, size in enumerate([(5, 3), (4, 7)]):  # (height, width)
        path = tmp_path / f"{i}.png"
        Image.fromarray(rng.integers(0, 256, size=(*size, 3), dtype=np.uint8)).save(path)
        textures.append(ImageTexture(path=path))
    inner = CheckerTexture(even=textures[0], odd=textures[1], scale=7.0)
    textures.append(CheckerTexture(even=inner, odd=textures[2], scale=2.0))

    for texture in textures:
        sphere = Sphere(center=vec3(0, 0, 0), radius=1.0, material=Lambertian(albedo=texture))
        scene = compile_scene(HittableList([sphere]))
        index = scene.material_texture[0]
        for _ in range(100):
            u, v = rng.uniform(-0.2, 1.2, size=2)
            point = rng.uniform(-3.0, 3.0, size=3)
            np.testing.assert_allclose(
                texture_value(scene, index, u, v, point), texture.value(u, v, point), atol=1e-7
            )


def _camera() -> Camera:
    return Camera(
        lookfrom=vec3(0, 1, 4),
        lookat=vec3(0, 0, 0),
        vup=vec3(0, 1, 0),
        vertical_fov=50.0,
        aspect_ratio=1.5,
        aperture=0.2,
        focus_distance=4.0,
    )


def _material_scene() -> HittableList:
    """Scene using every material, including glass cubes and a missing material."""
    checker = CheckerTexture(even=vec3(0.2, 0.3, 0.1), odd=vec3(0.9, 0.9, 0.9), scale=3.0)
    glass = Dielectric(index_of_refraction=1.5)
    metal = Metal(albedo=vec3(0.8, 0.6, 0.2), fuzz=0.4)
    light = DiffuseLight(emit_color=vec3(0.9, 0.7, 0.5))
    return HittableList(
        [
            Sphere(center=vec3(0, -100.5, 0), radius=100.0, material=Lambertian(albedo=checker)),
            Cube(minimum=vec3(-0.5, -0.5, -0.5), maximum=vec3(0.5, 0.5, 0.5), material=glass),
            Sphere(center=vec3(1.2, 0, 0), radius=0.5, material=metal),
            Sphere(center=vec3(-1.2, 0, 0), radius=0.5, material=light),
            Sphere(center=vec3(0, 1, -1), radius=0.4),
        ]
    )


def test_images_agree_statistically() -> None:
    world = _material_scene()
    size = {"image_width": 24, "image_height": 16, "max_depth": 8}
    expected = render(
        _camera(), world, samples_per_pixel=40, rng=np.random.default_rng(0), **size
    )
    actual = render(
        _camera(),
        world,
        samples_per_pixel=40,
        rng=np.random.default_rng(0),
        backend="compiled",
        **size,
    )

    difference = actual.astype(float) - expected.astype(float)
    assert np.abs(difference.mean(axis=(0, 1))).max() < 2.0
    # Averaging 4x4 blocks removes most noise but still localizes shading errors
    blocks = difference.reshape(4, 4, 6, 4, 3).mean(axis=(1, 3))
    assert np.abs(blocks).max() < 10.0


@pytest.mark.parametrize("name", SCENE_REGISTRY)
def test_demo_scenes_compile(name: str) -> None:
    camera, world = SCENE_REGISTRY[name]()
    image = render(camera, world, 8, 6, samples_per_pixel=1, backend="compiled")
    assert image.shape == (6, 8, 3)
    assert image.dtype == np.uint8
    assert image.any()


def test_image_depends_on_seed_but_not_on_thread_count() -> None:
    def _render(seed: int, workers: int | None) -> np.ndarray:
        return render(
            _camera(),
            _material_scene(),
            image_width=24,
            image_height=16,
            samples_per_pixel=2,
            rng=np.random.default_rng(seed),
            workers=workers,
            backend="compiled",
        )

    reference = _render(seed=0, workers=1)
    np.testing.assert_array_equal(reference, _render(seed=0, workers=2))
    np.testing.assert_array_equal(reference, _render(seed=0, workers=None))
    assert not np.array_equal(reference, _render(seed=1, workers=1))


class TestUnsupportedTypes:
    def test_custom_shape(self) -> None:
        class CustomSphere(Sphere):
            pass

        with pytest.raises(TypeError, match="CustomSphere"):
            compile_scene(HittableList([CustomSphere(center=vec3(0, 0, 0), radius=1.0)]))

    def test_custom_material(self) -> None:
        class CustomMetal(Metal):
            pass

        material = CustomMetal(albedo=vec3(1, 1, 1))
        with pytest.raises(TypeError, match="CustomMetal"):
            compile_scene(Sphere(center=vec3(0, 0, 0), radius=1.0, material=material))

    def test_custom_texture(self) -> None:
        class CustomColor(SolidColor):
            pass

        material = Lambertian(albedo=CustomColor(color=vec3(1, 1, 1)))
        with pytest.raises(TypeError, match="CustomColor"):
            compile_scene(Sphere(center=vec3(0, 0, 0), radius=1.0, material=material))

    def test_custom_camera(self) -> None:
        class CustomCamera(Camera):
            pass

        camera = CustomCamera(
            lookfrom=vec3(0, 0, 0),
            lookat=vec3(0, 0, -1),
            vup=vec3(0, 1, 0),
            vertical_fov=90.0,
            aspect_ratio=1.0,
        )
        with pytest.raises(TypeError, match="CustomCamera"):
            render(camera, HittableList(), 2, 2, backend="compiled")

    def test_unknown_backend(self) -> None:
        with pytest.raises(ValueError, match="Unknown backend"):
            render(_camera(), HittableList(), 2, 2, backend="gpu")  # type: ignore[arg-type]
