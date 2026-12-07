"""Tests for OBJ loading and TriangleMesh."""

import numpy as np
import pytest

from raytracer.materials import Lambertian
from raytracer.ray import Ray
from raytracer.shapes.mesh import TriangleMesh, load_obj
from raytracer.vec3 import vec3


@pytest.fixture
def triangle_obj(tmp_path):
    """Create a minimal OBJ file with one triangle."""
    content = """\
# Simple triangle
v 0.0 0.0 0.0
v 1.0 0.0 0.0
v 0.0 1.0 0.0
f 1 2 3
"""
    path = tmp_path / "triangle.obj"
    path.write_text(content)
    return path


@pytest.fixture
def quad_obj(tmp_path):
    """Create an OBJ file with one quad (should be triangulated)."""
    content = """\
v 0.0 0.0 0.0
v 1.0 0.0 0.0
v 1.0 1.0 0.0
v 0.0 1.0 0.0
f 1 2 3 4
"""
    path = tmp_path / "quad.obj"
    path.write_text(content)
    return path


@pytest.fixture
def textured_obj(tmp_path):
    """Create an OBJ file with texture coordinates."""
    content = """\
v 0.0 0.0 0.0
v 1.0 0.0 0.0
v 0.0 1.0 0.0
vt 0.0 0.0
vt 1.0 0.0
vt 0.0 1.0
f 1/1 2/2 3/3
"""
    path = tmp_path / "textured.obj"
    path.write_text(content)
    return path


class TestLoadObj:
    def test_loads_triangle(self, triangle_obj) -> None:
        vertices, faces, tex_coords, face_uvs = load_obj(triangle_obj)

        assert len(vertices) == 3
        assert len(faces) == 1
        assert faces[0] == [0, 1, 2]
        np.testing.assert_array_almost_equal(vertices[0], [0, 0, 0])
        np.testing.assert_array_almost_equal(vertices[1], [1, 0, 0])
        np.testing.assert_array_almost_equal(vertices[2], [0, 1, 0])

    def test_triangulates_quad(self, quad_obj) -> None:
        vertices, faces, tex_coords, face_uvs = load_obj(quad_obj)

        assert len(vertices) == 4
        assert len(faces) == 2  # quad -> 2 triangles
        assert faces[0] == [0, 1, 2]
        assert faces[1] == [0, 2, 3]

    def test_loads_texture_coordinates(self, textured_obj) -> None:
        vertices, faces, tex_coords, face_uvs = load_obj(textured_obj)

        assert len(tex_coords) == 3
        assert tex_coords[0] == (0.0, 0.0)
        assert tex_coords[1] == (1.0, 0.0)
        assert len(face_uvs) == 1
        assert face_uvs[0] == [0, 1, 2]

    def test_skips_comments_and_blank_lines(self, tmp_path) -> None:
        content = """\
# comment
v 0.0 0.0 0.0

# another comment
v 1.0 0.0 0.0
v 0.0 1.0 0.0
f 1 2 3
"""
        path = tmp_path / "comments.obj"
        path.write_text(content)
        vertices, faces, _, _ = load_obj(path)
        assert len(vertices) == 3
        assert len(faces) == 1

    def test_handles_vertex_texture_normal_format(self, tmp_path) -> None:
        """OBJ format f v/vt/vn."""
        content = """\
v 0.0 0.0 0.0
v 1.0 0.0 0.0
v 0.0 1.0 0.0
vt 0.0 0.0
vt 1.0 0.0
vt 0.0 1.0
vn 0.0 0.0 1.0
f 1/1/1 2/2/1 3/3/1
"""
        path = tmp_path / "full_format.obj"
        path.write_text(content)
        vertices, faces, tex_coords, face_uvs = load_obj(path)
        assert len(faces) == 1
        assert len(tex_coords) == 3
        assert len(face_uvs) == 1


    def test_negative_indices_are_relative_to_current_position(self, tmp_path) -> None:
        content = """\
v 0.0 0.0 0.0
v 1.0 0.0 0.0
v 0.0 1.0 0.0
vt 0.0 0.0
vt 1.0 0.0
vt 0.0 1.0
f -3/-3 -2/-2 -1/-1
v 5.0 0.0 0.0
f -3 -2 -1
"""
        path = tmp_path / "negative.obj"
        path.write_text(content)
        _, faces, _, face_uvs = load_obj(path)
        assert faces == [[0, 1, 2], [1, 2, 3]]
        assert face_uvs == [[0, 1, 2]]


class TestTriangleMesh:
    def test_creates_mesh_from_obj(self, triangle_obj) -> None:
        material = Lambertian(albedo=vec3(0.5, 0.5, 0.5))
        mesh = TriangleMesh(path=triangle_obj, material=material)

        assert mesh.triangle_count == 1

    def test_hit_detects_intersection(self, triangle_obj) -> None:
        material = Lambertian(albedo=vec3(0.5, 0.5, 0.5))
        mesh = TriangleMesh(path=triangle_obj, material=material)

        # Ray pointing at the triangle from above
        ray = Ray(origin=vec3(0.2, 0.2, 1), direction=vec3(0, 0, -1))
        record = mesh.hit(ray=ray, t_min=0.001, t_max=float("inf"))

        assert record is not None
        np.testing.assert_array_almost_equal(record.point, [0.2, 0.2, 0])

    def test_hit_misses_outside_triangle(self, triangle_obj) -> None:
        material = Lambertian(albedo=vec3(0.5, 0.5, 0.5))
        mesh = TriangleMesh(path=triangle_obj, material=material)

        # Ray outside the triangle
        ray = Ray(origin=vec3(2, 2, 1), direction=vec3(0, 0, -1))
        record = mesh.hit(ray=ray, t_min=0.001, t_max=float("inf"))

        assert record is None

    def test_scale_and_offset(self, triangle_obj) -> None:
        material = Lambertian(albedo=vec3(0.5, 0.5, 0.5))
        mesh = TriangleMesh(
            path=triangle_obj, material=material, scale=2.0, offset=vec3(0, 0, -5)
        )

        # Scaled by 2x: vertices at (0,0,-5), (2,0,-5), (0,2,-5)
        ray = Ray(origin=vec3(0.5, 0.5, 0), direction=vec3(0, 0, -1))
        record = mesh.hit(ray=ray, t_min=0.001, t_max=float("inf"))

        assert record is not None
        assert abs(record.point[2] - (-5.0)) < 1e-6

    def test_bounding_box_exists(self, triangle_obj) -> None:
        material = Lambertian(albedo=vec3(0.5, 0.5, 0.5))
        mesh = TriangleMesh(path=triangle_obj, material=material)

        box = mesh.bounding_box()
        assert box is not None

    def test_quad_mesh_has_two_triangles(self, quad_obj) -> None:
        material = Lambertian(albedo=vec3(0.5, 0.5, 0.5))
        mesh = TriangleMesh(path=quad_obj, material=material)

        assert mesh.triangle_count == 2

    def test_empty_obj_raises_value_error(self, tmp_path) -> None:
        path = tmp_path / "empty.obj"
        path.write_text("# no faces\nv 0 0 0\n")
        material = Lambertian(albedo=vec3(0.5, 0.5, 0.5))

        with pytest.raises(ValueError, match="no valid triangles"):
            TriangleMesh(path=path, material=material)

    def test_degenerate_triangles_are_skipped(self, tmp_path) -> None:
        path = tmp_path / "degenerate.obj"
        path.write_text("v 0 0 0\nv 1 0 0\nv 2 0 0\nv 0 1 0\nf 1 2 3\nf 1 1 2\nf 1 2 4\n")
        mesh = TriangleMesh(path=path, material=Lambertian(albedo=vec3(0.5, 0.5, 0.5)))

        assert mesh.triangle_count == 1
        ray = Ray(origin=vec3(0.2, 0.2, 1), direction=vec3(0, 0, -1))
        record = mesh.hit(ray=ray, t_min=0.001, t_max=float("inf"))
        assert record is not None
        assert np.all(np.isfinite(record.normal))

    def test_only_degenerate_triangles_raises_value_error(self, tmp_path) -> None:
        path = tmp_path / "all_degenerate.obj"
        path.write_text("v 0 0 0\nv 1 0 0\nv 2 0 0\nf 1 2 3\n")

        with pytest.raises(ValueError, match="no valid triangles"):
            TriangleMesh(path=path, material=Lambertian(albedo=vec3(0.5, 0.5, 0.5)))
