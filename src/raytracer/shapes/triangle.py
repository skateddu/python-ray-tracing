"""Triangle shape with ray-triangle intersection via Moller-Trumbore algorithm."""

import numpy as np

from raytracer import sampling, shading
from raytracer.aabb import AABB
from raytracer.base import Hittable, Material
from raytracer.hit import HitRecord
from raytracer.jit import select
from raytracer.ray import Ray
from raytracer.vec3 import EPSILON, Vec3, cross, dot, normalize, vec3


def _triangle_intersect_python(
    origin: Vec3,
    direction: Vec3,
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
    t_min: float,
    t_max: float,
) -> tuple[float, float, float]:
    """Compute triangle-ray intersection and barycentric coordinates in one pass.

    Parameters
    ----------
    origin : Vec3
        Ray origin point.
    direction : Vec3
        Ray direction vector.
    v0, v1, v2 : Vec3
        Triangle vertex positions.
    t_min : float
        Minimum t parameter to consider.
    t_max : float
        Maximum t parameter to consider.

    Returns
    -------
    tuple[float, float, float]
        ``(t, u, v)`` on hit, ``(-1.0, 0.0, 0.0)`` on miss.
    """
    edge1 = v1 - v0
    edge2 = v2 - v0

    h = cross(a=direction, b=edge2)
    determinant = dot(a=edge1, b=h)

    if abs(determinant) < EPSILON:
        return (-1.0, 0.0, 0.0)

    inverse_determinant = 1.0 / determinant
    s = origin - v0

    u = inverse_determinant * dot(a=s, b=h)
    if u < 0.0 or u > 1.0:
        return (-1.0, 0.0, 0.0)

    q = cross(a=s, b=edge1)
    v = inverse_determinant * dot(a=direction, b=q)
    if v < 0.0 or u + v > 1.0:
        return (-1.0, 0.0, 0.0)

    t = inverse_determinant * dot(a=edge2, b=q)
    if t < t_min or t > t_max:
        return (-1.0, 0.0, 0.0)
    return (t, u, v)


_triangle_intersect = select("triangle_intersect", _triangle_intersect_python)
_triangle_sample_direction = select(
    "triangle_sample_direction", sampling.triangle_sample_direction
)
_triangle_area = select("triangle_area", sampling.triangle_area)
_area_pdf = select("area_pdf", sampling.area_pdf)
_smooth_normal = select("smooth_normal", shading.smooth_normal)

# Type alias for per-vertex UV coordinates
TriangleUVs = tuple[tuple[float, float], tuple[float, float], tuple[float, float]]


class Triangle(Hittable):
    """A triangle defined by three vertices with optional UV coordinates.

    Attributes
    ----------
    v0 : Vec3
        First vertex.
    v1 : Vec3
        Second vertex.
    v2 : Vec3
        Third vertex.
    material : Material | None
        Material assigned to this triangle.
    uvs : TriangleUVs | None
        Per-vertex texture coordinates as ((u0, v0), (u1, v1), (u2, v2)),
        or None if no texture coordinates are assigned.
    normals : tuple[Vec3, Vec3, Vec3] | None
        Unit vertex normals to interpolate for smooth shading, or None for
        flat shading. They are flipped if needed to point to the same side as
        the face normal, which depends on the vertex order.
    """

    is_samplable = True

    def __init__(
        self,
        v0: Vec3,
        v1: Vec3,
        v2: Vec3,
        material: Material | None = None,
        uvs: TriangleUVs | None = None,
        normals: tuple[Vec3, Vec3, Vec3] | None = None,
    ) -> None:
        """Initialize with three vertices and optional material, UVs and vertex normals.

        Raises
        ------
        ValueError
            If a vertex normal has zero length.
        """
        self.v0 = v0
        self.v1 = v1
        self.v2 = v2
        self.material = material
        self.uvs = uvs

        # Precompute face normal (constant for the lifetime of the triangle)
        edge1 = v1 - v0
        edge2 = v2 - v0
        self._face_normal = normalize(v=cross(a=edge1, b=edge2))

        self.normals = None
        if normals is not None:
            if not all(np.any(normal) for normal in normals):
                raise ValueError("vertex normals must not be zero")
            n0, n1, n2 = (normalize(v=normal) for normal in normals)
            if dot(a=n0 + n1 + n2, b=self._face_normal) < 0.0:
                n0, n1, n2 = -n0, -n1, -n2
            self.normals = (n0, n1, n2)

        # Precompute bounding box
        padding = vec3(x=EPSILON, y=EPSILON, z=EPSILON)
        mins = np.minimum(np.minimum(v0, v1), v2)
        maxs = np.maximum(np.maximum(v0, v1), v2)
        self._bbox = AABB(minimum=mins - padding, maximum=maxs + padding)

    def hit(self, ray: Ray, t_min: float, t_max: float) -> HitRecord | None:
        """Test ray-triangle intersection using the Moller-Trumbore algorithm.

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
            Hit record if intersection found within [t_min, t_max], None otherwise.
        """
        t, bary_u, bary_v = _triangle_intersect(
            ray.origin, ray.direction, self.v0, self.v1, self.v2, t_min, t_max
        )
        if t < 0.0:
            return None

        # Compute texture coordinates from barycentric coords
        if self.uvs is not None:
            w = 1.0 - bary_u - bary_v
            tex_u = w * self.uvs[0][0] + bary_u * self.uvs[1][0] + bary_v * self.uvs[2][0]
            tex_v = w * self.uvs[0][1] + bary_u * self.uvs[1][1] + bary_v * self.uvs[2][1]
        else:
            tex_u = bary_u
            tex_v = bary_v

        shading_normal = None
        if self.normals is not None:
            x, y, z = _smooth_normal(
                *self.normals, bary_u, bary_v, self._face_normal, ray.direction
            )
            shading_normal = vec3(x=x, y=y, z=z)

        return HitRecord.create(
            t=t,
            ray=ray,
            outward_normal=self._face_normal,
            material=self.material,
            shape=self,
            shading_normal=shading_normal,
            u=tex_u,
            v=tex_v,
        )

    def sample_direction(self, origin: Vec3, rng: np.random.Generator) -> Vec3:
        """Choose a random direction from a point toward this triangle."""
        r1, r2 = rng.random(size=2)
        x, y, z = _triangle_sample_direction(origin, self.v0, self.v1, self.v2, r1, r2)
        return vec3(x=x, y=y, z=z)

    def direction_pdf(self, ray: Ray, record: HitRecord) -> float:
        """Return the density of ``sample_direction`` for a ray hitting this triangle."""
        area = _triangle_area(self.v0, self.v1, self.v2)
        return _area_pdf(ray.direction, record.t, record.geometric_normal, area)

    def bounding_box(self) -> AABB:
        """Return the axis-aligned bounding box enclosing this triangle.

        Returns
        -------
        AABB
            Bounding box with a small padding to avoid zero-thickness slabs.
        """
        return self._bbox
