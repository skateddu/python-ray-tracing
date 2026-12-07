"""Triangle mesh with Wavefront OBJ file loading."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import NamedTuple

from raytracer.aabb import AABB
from raytracer.base import Hittable, Material
from raytracer.bvh import BVHNode
from raytracer.hit import HitRecord
from raytracer.ray import Ray
from raytracer.shapes.triangle import Triangle
from raytracer.vec3 import Vec3, cross, length_squared, vec3

logger = logging.getLogger(__name__)


def _resolve_obj_index(token: str, count: int) -> int:
    """Convert an OBJ index to a 0-based index.

    Parameters
    ----------
    token : str
        Index as written in the file: 1-based if positive, relative to the
        most recently defined element if negative (-1 = last).
    count : int
        Number of elements defined so far.

    Returns
    -------
    int
        0-based index.
    """
    index = int(token)
    return count + index if index < 0 else index - 1


class ObjData(NamedTuple):
    """Contents of a Wavefront OBJ file, with 0-based indices.

    Attributes
    ----------
    vertices : list[Vec3]
        Vertex positions.
    faces : list[list[int]]
        Vertex index triples.
    tex_coords : list[tuple[float, float]]
        Texture coordinates (empty if none in file).
    face_uv_indices : list[list[int]]
        Texture index triples of the faces that have them.
    normals : list[Vec3]
        Vertex normals (empty if none in file).
    face_normal_indices : list[list[int] | None]
        Normal index triple of each face, or None if the face has no normals.
    """

    vertices: list[Vec3]
    faces: list[list[int]]
    tex_coords: list[tuple[float, float]]
    face_uv_indices: list[list[int]]
    normals: list[Vec3]
    face_normal_indices: list[list[int] | None]


def parse_obj(path: str | Path) -> ObjData:
    """Parse a Wavefront OBJ file.

    Supports vertex positions (v), texture coordinates (vt), normals (vn) and
    face definitions (f) with optional texture and normal indices. Polygons
    with more than 3 vertices are triangulated using fan decomposition.

    Parameters
    ----------
    path : str | Path
        Path to the .obj file.

    Returns
    -------
    ObjData
        Geometry of the file.
    """
    data = ObjData([], [], [], [], [], [])

    with Path(path).open() as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split()
            match parts[0]:
                case "v":
                    x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                    data.vertices.append(vec3(x=x, y=y, z=z))
                case "vt":
                    u, v = float(parts[1]), float(parts[2])
                    data.tex_coords.append((u, v))
                case "vn":
                    x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                    data.normals.append(vec3(x=x, y=y, z=z))
                case "f":
                    vert_indices = []
                    uv_indices = []
                    normal_indices = []
                    for token in parts[1:]:
                        indices = token.split("/")
                        vert_indices.append(_resolve_obj_index(indices[0], len(data.vertices)))
                        if len(indices) >= 2 and indices[1]:
                            uv_indices.append(
                                _resolve_obj_index(indices[1], len(data.tex_coords))
                            )
                        if len(indices) >= 3 and indices[2]:
                            normal_indices.append(
                                _resolve_obj_index(indices[2], len(data.normals))
                            )

                    # Fan triangulation for polygons with > 3 vertices
                    has_uvs = len(uv_indices) == len(vert_indices)
                    has_normals = len(normal_indices) == len(vert_indices)
                    for i in range(1, len(vert_indices) - 1):
                        corners = (0, i, i + 1)
                        data.faces.append([vert_indices[c] for c in corners])
                        if has_uvs:
                            data.face_uv_indices.append([uv_indices[c] for c in corners])
                        data.face_normal_indices.append(
                            [normal_indices[c] for c in corners] if has_normals else None
                        )

    return data


def load_obj(
    path: str | Path,
) -> tuple[list[Vec3], list[list[int]], list[tuple[float, float]], list[list[int]]]:
    """Load vertices, faces and texture coordinates from a Wavefront OBJ file.

    Use ``parse_obj`` to also get the vertex normals.

    Parameters
    ----------
    path : str | Path
        Path to the .obj file.

    Returns
    -------
    tuple
        (vertices, faces, tex_coords, face_uv_indices), as in ``ObjData``.
    """
    data = parse_obj(path)
    return data.vertices, data.faces, data.tex_coords, data.face_uv_indices


class TriangleMesh(Hittable):
    """A mesh of triangles loaded from an OBJ file, accelerated with BVH.

    Degenerate (zero-area) triangles have no normal and are skipped.

    Attributes
    ----------
    triangle_count : int
        Number of triangles in the mesh.
    """

    def __init__(
        self,
        path: str | Path,
        material: Material,
        scale: float = 1.0,
        offset: Vec3 | None = None,
        smooth: bool = True,
    ) -> None:
        """Load an OBJ file and build a BVH over its triangles.

        Parameters
        ----------
        path : str | Path
            Path to the .obj file.
        material : Material
            Material to assign to all triangles.
        scale : float
            Uniform scale factor applied to all vertices.
        offset : Vec3 | None
            Translation offset applied after scaling.
        smooth : bool
            Interpolate the vertex normals of the file, if it has any, so that
            curved surfaces do not look faceted. False shows the flat faces.

        Raises
        ------
        ValueError
            If the OBJ file contains no valid triangles.
        """
        data = parse_obj(path)
        vertices, faces, tex_coords = data.vertices, data.faces, data.tex_coords
        face_uv_indices = data.face_uv_indices
        has_uvs = len(face_uv_indices) == len(faces) and len(tex_coords) > 0

        triangles: list[Triangle] = []
        skipped_count = 0
        uv_iter = face_uv_indices if has_uvs else [None] * len(faces)

        for (i0, i1, i2), uv_face, normal_face in zip(faces, uv_iter, data.face_normal_indices):
            transformed = []
            for idx in (i0, i1, i2):
                v = vertices[idx] * scale
                if offset is not None:
                    v = v + offset
                transformed.append(v)

            edge1 = transformed[1] - transformed[0]
            edge2 = transformed[2] - transformed[0]
            if length_squared(v=cross(a=edge1, b=edge2)) == 0.0:
                skipped_count += 1
                continue

            uvs = None
            if uv_face is not None:
                ti0, ti1, ti2 = uv_face
                uvs = (tex_coords[ti0], tex_coords[ti1], tex_coords[ti2])

            normals = None
            if smooth and normal_face is not None:
                n0, n1, n2 = (data.normals[index] for index in normal_face)
                if n0.any() and n1.any() and n2.any():  # some exporters write zero normals
                    normals = (n0, n1, n2)

            triangles.append(
                Triangle(
                    v0=transformed[0],
                    v1=transformed[1],
                    v2=transformed[2],
                    material=material,
                    uvs=uvs,
                    normals=normals,
                )
            )

        if skipped_count:
            logger.warning("Skipped %d degenerate triangle(s) in %s", skipped_count, path)

        if not triangles:
            raise ValueError(f"OBJ file {path!r} contains no valid triangles")

        self.triangle_count = len(triangles)
        self._bvh = BVHNode(objects=triangles)

        logger.info("Loaded mesh %s: %d triangles", path, self.triangle_count)

    def hit(self, ray: Ray, t_min: float, t_max: float) -> HitRecord | None:
        """Test ray intersection against the mesh BVH.

        Parameters
        ----------
        ray : Ray
            The ray to test.
        t_min : float
            Minimum valid t parameter.
        t_max : float
            Maximum valid t parameter.

        Returns
        -------
        HitRecord | None
            Closest hit record, or None if no intersection.
        """
        return self._bvh.hit(ray=ray, t_min=t_min, t_max=t_max)

    def bounding_box(self) -> AABB | None:
        """Return the bounding box of the entire mesh.

        Returns
        -------
        AABB | None
            Bounding box of the BVH root.
        """
        return self._bvh.bounding_box()
