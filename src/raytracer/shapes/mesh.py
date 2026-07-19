"""Triangle mesh with Wavefront OBJ file loading."""

from __future__ import annotations

import logging
from pathlib import Path

from raytracer.aabb import AABB
from raytracer.base import Hittable, Material
from raytracer.bvh import BVHNode
from raytracer.hit import HitRecord
from raytracer.ray import Ray
from raytracer.shapes.triangle import Triangle
from raytracer.vec3 import Vec3, vec3

logger = logging.getLogger(__name__)


def load_obj(
    path: str | Path,
) -> tuple[list[Vec3], list[list[int]], list[tuple[float, float]], list[list[int]]]:
    """Parse a Wavefront OBJ file into vertices, faces, and texture coordinates.

    Supports vertex positions (v), texture coordinates (vt), and face
    definitions (f) with optional texture indices. Polygons with more
    than 3 vertices are triangulated using fan decomposition.

    Parameters
    ----------
    path : str | Path
        Path to the .obj file.

    Returns
    -------
    tuple
        (vertices, faces, tex_coords, face_uv_indices) where:
        - vertices: list of Vec3 positions
        - faces: list of [i0, i1, i2] vertex index triples (0-based)
        - tex_coords: list of (u, v) pairs (empty if none in file)
        - face_uv_indices: list of [ti0, ti1, ti2] texture index triples
          (empty if none in file)
    """
    path = Path(path)
    vertices: list[Vec3] = []
    tex_coords: list[tuple[float, float]] = []
    faces: list[list[int]] = []
    face_uv_indices: list[list[int]] = []

    with path.open() as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split()
            match parts[0]:
                case "v":
                    x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                    vertices.append(vec3(x=x, y=y, z=z))
                case "vt":
                    u, v = float(parts[1]), float(parts[2])
                    tex_coords.append((u, v))
                case "f":
                    vert_indices = []
                    uv_indices = []
                    for token in parts[1:]:
                        indices = token.split("/")
                        vert_indices.append(int(indices[0]) - 1)
                        if len(indices) >= 2 and indices[1]:
                            uv_indices.append(int(indices[1]) - 1)

                    # Fan triangulation for polygons with > 3 vertices
                    for i in range(1, len(vert_indices) - 1):
                        faces.append([vert_indices[0], vert_indices[i], vert_indices[i + 1]])
                        if len(uv_indices) == len(vert_indices):
                            face_uv_indices.append(
                                [uv_indices[0], uv_indices[i], uv_indices[i + 1]]
                            )

    return vertices, faces, tex_coords, face_uv_indices


class TriangleMesh(Hittable):
    """A mesh of triangles loaded from an OBJ file, accelerated with BVH.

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

        Raises
        ------
        ValueError
            If the OBJ file contains no valid triangles.
        """
        vertices, faces, tex_coords, face_uv_indices = load_obj(path)
        has_uvs = len(face_uv_indices) == len(faces) and len(tex_coords) > 0

        triangles: list[Triangle] = []
        uv_iter = face_uv_indices if has_uvs else [None] * len(faces)

        for (i0, i1, i2), uv_face in zip(faces, uv_iter):
            transformed = []
            for idx in (i0, i1, i2):
                v = vertices[idx] * scale
                if offset is not None:
                    v = v + offset
                transformed.append(v)

            uvs = None
            if uv_face is not None:
                ti0, ti1, ti2 = uv_face
                uvs = (tex_coords[ti0], tex_coords[ti1], tex_coords[ti2])

            triangles.append(
                Triangle(
                    v0=transformed[0],
                    v1=transformed[1],
                    v2=transformed[2],
                    material=material,
                    uvs=uvs,
                )
            )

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
