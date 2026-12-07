"""Tests for the demo scenes."""

import numpy as np
import pytest

from raytracer.renderer import render
from raytracer.shapes import Plane, TriangleMesh
from raytracer.shapes.mesh import parse_obj
from scenes import SCENE_REGISTRY
from scenes.mesh_gallery import trefoil_knot_obj


def test_cornell_box_is_well_exposed() -> None:
    camera, world = SCENE_REGISTRY["cornell_box"]()
    image = render(
        camera=camera,
        world=world,
        image_width=48,
        image_height=48,
        samples_per_pixel=400,
        max_depth=15,
        rng=np.random.default_rng(0),
        backend="compiled",
    )
    # Only the light panel itself should be pure white
    white_fraction = np.all(image == 255, axis=2).mean()
    assert 0.0 < white_fraction < 0.1
    assert 80.0 < image.mean() < 180.0


def test_trefoil_knot_is_closed_and_faces_outward(tmp_path) -> None:
    path = tmp_path / "knot.obj"
    path.write_text(trefoil_knot_obj())
    data = parse_obj(path)
    assert data.face_normal_indices == data.faces

    edges = set()
    for face in data.faces:
        v0, v1, v2 = (data.vertices[index] for index in face)
        face_normal = np.cross(v1 - v0, v2 - v0)
        face_normal /= np.linalg.norm(face_normal)
        for index in face:
            assert np.linalg.norm(data.normals[index]) == pytest.approx(1.0, abs=1e-5)
            assert np.dot(face_normal, data.normals[index]) > 0.7
        edges.update(zip(face, face[1:] + face[:1]))
    # In a closed surface each edge is shared by two faces, in opposite directions
    assert len(edges) == 3 * len(data.faces)
    assert all((b, a) in edges for a, b in edges)


def test_mesh_gallery_stands_on_the_ground() -> None:
    _, world = SCENE_REGISTRY["mesh_gallery"]()
    ground = next(shape for shape in world.objects if isinstance(shape, Plane))
    meshes = [shape for shape in world.objects if isinstance(shape, TriangleMesh)]
    assert len(meshes) == 3
    for mesh in meshes:
        gap = mesh.bounding_box().minimum[1] - ground.point[1]
        assert 0.0 <= gap < 0.02
