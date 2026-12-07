"""Infinite plane shape with ray-plane intersection."""

from raytracer import uv
from raytracer.base import Hittable, Material
from raytracer.hit import HitRecord
from raytracer.jit import select
from raytracer.ray import Ray
from raytracer.vec3 import EPSILON, Vec3, cross, dot, normalize, vec3


def _plane_intersect_t_python(
    ray_origin: Vec3,
    ray_direction: Vec3,
    plane_point: Vec3,
    plane_normal: Vec3,
    t_min: float,
    t_max: float,
) -> float:
    """Compute the ray-plane intersection parameter.

    Parameters
    ----------
    ray_origin : Vec3
        Ray origin.
    ray_direction : Vec3
        Ray direction.
    plane_point : Vec3
        A point on the plane.
    plane_normal : Vec3
        Surface normal of the plane (must be unit vector).
    t_min : float
        Minimum valid t parameter.
    t_max : float
        Maximum valid t parameter.

    Returns
    -------
    float
        Intersection t parameter, or -1.0 if no intersection.
    """
    denominator = dot(a=ray_direction, b=plane_normal)
    if abs(denominator) < EPSILON:
        return -1.0

    t = dot(a=plane_point - ray_origin, b=plane_normal) / denominator
    if t < t_min or t > t_max:
        return -1.0
    return t


_plane_intersect_t = select("plane_intersect_t", _plane_intersect_t_python)
_plane_uv = select("plane_uv", uv.plane_uv)


class Plane(Hittable):
    """An infinite plane defined by a point and a normal vector.

    Textures repeat in square tiles, with a tile corner at ``point``.

    Attributes
    ----------
    point : Vec3
        A point on the plane.
    normal : Vec3
        Surface normal of the plane (must be unit vector).
    material : Material | None
        Material assigned to this plane.
    tile_size : float
        Side of a texture tile in world units.
    """

    def __init__(
        self,
        point: Vec3,
        normal: Vec3,
        material: Material | None = None,
        tile_size: float = 1.0,
    ) -> None:
        """Initialize with a point, a normal, and optional material and tile size."""
        if tile_size <= 0.0:
            raise ValueError(f"tile_size must be positive, got {tile_size}")
        self.point = point
        self.normal = normal
        self.material = material
        self.tile_size = tile_size
        self._u_axis, self._v_axis = self._build_texture_axes()

    def _build_texture_axes(self) -> tuple[Vec3, Vec3]:
        """Build the unit vectors along which texture coordinates grow.

        Images stand upright on walls. On floors and ceilings their top points
        toward -z and +z respectively, as on the faces of a cube.

        Returns
        -------
        tuple[Vec3, Vec3]
            Orthonormal pair (u_axis, v_axis) spanning the plane.
        """
        if abs(self.normal[1]) < 0.9:
            up = vec3(x=0.0, y=1.0, z=0.0)
        else:
            up = vec3(x=0.0, y=0.0, z=-1.0 if self.normal[1] > 0.0 else 1.0)
        u_axis = normalize(v=cross(a=up, b=self.normal))
        v_axis = normalize(v=cross(a=self.normal, b=u_axis))
        return u_axis, v_axis

    def hit(self, ray: Ray, t_min: float, t_max: float) -> HitRecord | None:
        """Test ray-plane intersection.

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
        t = _plane_intersect_t(
            ray_origin=ray.origin,
            ray_direction=ray.direction,
            plane_point=self.point,
            plane_normal=self.normal,
            t_min=t_min,
            t_max=t_max,
        )
        if t < 0.0:
            return None

        u, v = _plane_uv(ray.at(t=t), self.point, self._u_axis, self._v_axis, self.tile_size)
        return HitRecord.create(
            t=t,
            ray=ray,
            outward_normal=self.normal,
            material=self.material,
            shape=self,
            u=u,
            v=v,
        )
