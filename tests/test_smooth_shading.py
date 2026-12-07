"""Tests for interpolated vertex normals."""

import numpy as np
import pytest

from raytracer import shading
from raytracer.camera import Camera
from raytracer.hit import HittableList
from raytracer.jit import kernels
from raytracer.jit.path_tracer import STACK_SIZE, trace_path
from raytracer.jit.scene import compile_scene
from raytracer.materials import Dielectric, DiffuseLight, Lambertian, Metal
from raytracer.ray import Ray
from raytracer.renderer import render
from raytracer.shapes import Plane, Sphere, Triangle, TriangleMesh
from raytracer.shapes.mesh import load_obj, parse_obj
from raytracer.vec3 import normalize, vec3

INFINITY = float("inf")
GRAY = Lambertian(albedo=vec3(0.6, 0.6, 0.6))


@pytest.fixture
def sphere_obj(tmp_path):
    """Write a coarse unit sphere with exact vertex normals."""
    rings, sectors = 6, 10
    lines = []
    for i in range(rings + 1):
        for j in range(sectors):
            theta, phi = np.pi * i / rings, 2 * np.pi * j / sectors
            x, y, z = np.sin(theta) * np.cos(phi), np.cos(theta), np.sin(theta) * np.sin(phi)
            lines += [f"v {x} {y} {z}", f"vn {x} {y} {z}"]
    for i in range(rings):
        for j in range(sectors):
            a, b = i * sectors + j + 1, i * sectors + (j + 1) % sectors + 1
            quad = (a, b, b + sectors, a + sectors)
            lines.append("f " + " ".join(f"{k}//{k}" for k in quad))
    path = tmp_path / "sphere.obj"
    path.write_text("\n".join(lines))
    return path


class TestParseObj:
    def test_reads_normals(self, tmp_path) -> None:
        path = tmp_path / "normals.obj"
        path.write_text(
            "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvn 0 0 1\nvn 0 1 1\n"
            "f 1//1 2//2 3//1 4//2\nf 1/1/-2 2/1/-1 3/1/-2\nf 1 2 3\nf 1/1 2/1 3/1\n"
        )
        data = parse_obj(path)
        assert len(data.normals) == 2
        assert data.face_normal_indices == [[0, 1, 0], [0, 0, 1], [0, 1, 0], None, None]

    def test_load_obj_keeps_its_return_value(self, sphere_obj) -> None:
        assert len(load_obj(sphere_obj)) == 4


class TestTriangleNormals:
    V = (vec3(0, 0, 0), vec3(1, 0, 0), vec3(0, 1, 0))
    N = (vec3(-0.5, 0, 2), vec3(1, 0, 2), vec3(0, 1, 2))

    def _hit(self, triangle: Triangle, x: float, y: float, z: float = 1.0):
        return triangle.hit(Ray(vec3(x, y, z), vec3(0, 0, -z)), 0.001, INFINITY)

    def test_interpolates_between_vertices(self) -> None:
        triangle = Triangle(*self.V, normals=self.N)
        for vertex, normal in zip(self.V, self.N):
            point = 0.9999 * vertex + 0.0001 * sum(self.V) / 3.0
            record = self._hit(triangle, point[0], point[1])
            np.testing.assert_allclose(record.normal, normalize(normal), atol=1e-3)
            np.testing.assert_allclose(record.geometric_normal, [0, 0, 1])
            assert record.has_smooth_normal

    def test_back_face_flips_both_normals(self) -> None:
        triangle = Triangle(*self.V, normals=self.N)
        front = self._hit(triangle, 0.2, 0.3)
        back = self._hit(triangle, 0.2, 0.3, z=-1.0)
        assert front.is_front_face and not back.is_front_face
        np.testing.assert_allclose(back.normal, -front.normal)
        np.testing.assert_allclose(back.geometric_normal, -front.geometric_normal)

    def test_normals_opposite_to_winding_are_flipped(self) -> None:
        expected = self._hit(Triangle(*self.V, normals=self.N), 0.2, 0.3)
        inverted = Triangle(*self.V, normals=tuple(-n for n in self.N))
        np.testing.assert_allclose(self._hit(inverted, 0.2, 0.3).normal, expected.normal)

    def test_flat_triangle_has_one_normal(self) -> None:
        record = self._hit(Triangle(*self.V), 0.2, 0.3)
        assert not record.has_smooth_normal
        assert record.geometric_normal is record.normal

    def test_zero_normal_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="zero"):
            Triangle(*self.V, normals=(vec3(0, 0, 0), vec3(0, 0, 1), vec3(0, 0, 1)))


class TestMesh:
    def test_smooth_mesh_approximates_sphere_normals(self, sphere_obj) -> None:
        errors = []
        for smooth in (True, False):
            mesh = TriangleMesh(sphere_obj, material=GRAY, smooth=smooth)
            rng = np.random.default_rng(0)
            cosines = []
            for _ in range(300):
                direction = -normalize(rng.normal(size=3))
                record = mesh.hit(Ray(-3.0 * direction, direction), 0.001, INFINITY)
                cosines.append(np.dot(record.normal, normalize(record.point)))
            errors.append(np.degrees(np.arccos(np.clip(cosines, -1.0, 1.0))).mean())
        assert errors[0] < 0.2 * errors[1]

    def test_zero_normals_in_file_fall_back_to_flat(self, tmp_path) -> None:
        path = tmp_path / "zero.obj"
        path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 0\nf 1//1 2//1 3//1\n")
        mesh = TriangleMesh(path, material=GRAY)
        record = mesh.hit(Ray(vec3(0.2, 0.2, 1), vec3(0, 0, -1)), 0.001, INFINITY)
        assert not record.has_smooth_normal


def _random_unit(rng: np.random.Generator) -> np.ndarray:
    return normalize(rng.normal(size=3))


class TestShadingMath:
    def test_smooth_normal_always_faces_the_viewer(self) -> None:
        rng = np.random.default_rng(1)
        for _ in range(500):
            n0, n1, n2, geometric = (_random_unit(rng) for _ in range(4))
            direction = 3.0 * rng.normal(size=3)
            b1, b2 = sorted(rng.random(2))
            normal = np.array(
                shading.smooth_normal(n0, n1, n2, b1, b2 - b1, geometric, direction)
            )
            assert np.linalg.norm(normal) == pytest.approx(1.0)
            # Shading and geometric normal must see the ray from the same side
            assert np.dot(normal, direction) * np.dot(geometric, direction) > 0.0

    def test_keep_on_side(self) -> None:
        rng = np.random.default_rng(2)
        for _ in range(100):
            direction, geometric = rng.normal(size=3), _random_unit(rng)
            for side in (-1.0, 1.0):
                result = np.array(shading.keep_on_side(direction, geometric, side))
                assert side * np.dot(result, geometric) >= 0.0
                assert np.linalg.norm(result) == pytest.approx(np.linalg.norm(direction))

    @pytest.mark.parametrize("tilt", [0.0, 0.5, 1.2, 1.5])
    def test_diffuse_density_matches_scattering(self, tilt: float) -> None:
        """The density must integrate to one and describe what ``scatter`` does."""
        rng = np.random.default_rng(3)
        geometric = vec3(0, 0, 1)
        normal = vec3(np.sin(tilt), 0, np.cos(tilt))
        directions = rng.normal(size=(40_000, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        pdf = np.array([kernels.diffuse_pdf(d, normal, geometric) for d in directions])
        assert 4.0 * np.pi * pdf.mean() == pytest.approx(1.0, abs=0.03)
        assert np.all(pdf[directions[:, 2] <= 0.0] == 0.0)

        triangle = Triangle(
            vec3(-1, -1, 0), vec3(1, -1, 0), vec3(0, 1, 0), material=GRAY, normals=(normal,) * 3
        )
        ray = Ray(vec3(1, 0, 1), vec3(-1, 0, -1))
        record = triangle.hit(ray, 0.001, INFINITY)
        scattered = np.array(
            [normalize(GRAY.scatter(ray, record, rng)[1].direction) for _ in range(10_000)]
        )
        assert np.all(scattered[:, 2] >= 0.0)
        expected_mean = 4.0 * np.pi * (pdf[:, None] * directions).mean(axis=0)
        np.testing.assert_allclose(scattered.mean(axis=0), expected_mean, atol=0.03)

    def test_compiled_kernels_match_python(self) -> None:
        rng = np.random.default_rng(4)
        for _ in range(100):
            n0, n1, n2, geometric = (_random_unit(rng) for _ in range(4))
            direction = rng.normal(size=3)
            calls = {
                "smooth_normal": (n0, n1, n2, 0.2, 0.5, geometric, direction),
                "keep_on_side": (direction, geometric, -1.0),
                "diffuse_pdf": (direction, n0, geometric),
            }
            for name, args in calls.items():
                expected = getattr(shading, name)(*args)
                np.testing.assert_allclose(getattr(kernels, name)(*args), expected, atol=1e-12)


def _trace(world, ray: Ray, count: int, sky: np.ndarray, light_sampling: bool = True):
    scene = compile_scene(world, light_sampling=light_sampling)
    stack = np.empty(STACK_SIZE, dtype=np.int64)
    args = (scene, ray.origin, ray.direction, 30, sky, sky, stack)
    return np.array([trace_path(*args) for _ in range(count)])


@pytest.mark.parametrize(
    "material",
    [Lambertian(vec3(1, 1, 1)), Metal(vec3(1, 1, 1)), Dielectric(1.5)],
    ids=["diffuse", "metal", "glass"],
)
def test_white_mesh_under_uniform_light_loses_no_energy(sphere_obj, material) -> None:
    """A surface that absorbs nothing must vanish against a uniform background."""
    world = HittableList([TriangleMesh(sphere_obj, material=material)])
    rng = np.random.default_rng(5)
    colors = []
    for _ in range(1000):
        # Aim at random points of the silhouette disk, including grazing angles
        x, y = rng.uniform(-1.0, 1.0, size=2)
        colors.append(_trace(world, Ray(vec3(x, y, 3), vec3(0, 0, -1)), 1, np.ones(3))[0])
    # Only paths trapped inside the glass beyond the depth limit may be lost
    assert np.mean(colors) > (0.98 if isinstance(material, Dielectric) else 1.0 - 1e-9)
    assert np.max(colors) < 1.0 + 1e-9


@pytest.mark.parametrize("target", [(0, 0, 0), (0.7, 0.3, 0), (-0.8, 0.1, 0), (1.2, -1.0, 0)])
def test_light_sampling_does_not_change_smooth_meshes(sphere_obj, target) -> None:
    light = DiffuseLight(emit_color=vec3(4, 3, 2))
    normals = (vec3(0.5, -1, 0), vec3(-0.5, -1, 0), vec3(0, -1, 0.5))
    world = HittableList(
        [
            TriangleMesh(sphere_obj, material=GRAY),
            Plane(point=vec3(0, -1, 0), normal=vec3(0, 1, 0), material=GRAY),
            Sphere(center=vec3(2, 2, 1), radius=0.5, material=light),
            # A light with interpolated normals still has the area of a flat triangle
            Triangle(vec3(-2, 2, 0), vec3(-1, 2, 0), vec3(-1.5, 2, 1), light, normals=normals),
        ]
    )
    origin = vec3(0, 1, 5)
    ray = Ray(origin, vec3(*target) - origin)
    sampled = _trace(world, ray, 20_000, 0.1 * np.ones(3))
    plain = _trace(world, ray, 60_000, 0.1 * np.ones(3), light_sampling=False)
    error = np.hypot(sampled.std(axis=0) / np.sqrt(20_000), plain.std(axis=0) / np.sqrt(60_000))
    assert np.all(np.abs(sampled.mean(axis=0) - plain.mean(axis=0)) < 5.0 * error)


def test_backends_agree_on_smooth_meshes(sphere_obj) -> None:
    materials = [GRAY, Metal(vec3(0.9, 0.8, 0.6), fuzz=0.1), Dielectric(1.5)]
    world = HittableList(
        [
            TriangleMesh(sphere_obj, material=m, scale=0.9, offset=vec3(2.0 * i - 2.0, 0, 0))
            for i, m in enumerate(materials)
        ]
    )
    world.add(Plane(point=vec3(0, -0.9, 0), normal=vec3(0, 1, 0), material=GRAY))
    world.add(Sphere(vec3(0, 4, 2), 0.8, DiffuseLight(emit_color=vec3(3, 3, 3))))
    camera = Camera(vec3(0, 1, 6), vec3(0, 0, 0), vec3(0, 1, 0), 40.0, 2.0)
    images = [
        render(
            camera,
            world,
            32,
            16,
            samples_per_pixel=30,
            max_depth=8,
            rng=np.random.default_rng(6),
            backend=backend,
        ).astype(float)
        for backend in ("python", "compiled")
    ]
    difference = images[0] - images[1]
    assert np.abs(difference.mean(axis=(0, 1))).max() < 2.0
    blocks = difference.reshape(4, 4, 8, 4, 3).mean(axis=(1, 3))
    assert np.abs(blocks).max() < 12.0
