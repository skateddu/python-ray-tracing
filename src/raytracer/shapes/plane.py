"""Infinite plane shape with ray-plane intersection."""

from raytracer.base import Hittable, Material
from raytracer.hit import HitRecord
from raytracer.jit import select
from raytracer.ray import Ray
from raytracer.vec3 import EPSILON, Vec3, dot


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


class Plane(Hittable):
    """An infinite plane defined by a point and a normal vector.

    Attributes
    ----------
    point : Vec3
        A point on the plane.
    normal : Vec3
        Surface normal of the plane (must be unit vector).
    material : Material | None
        Material assigned to this plane.
    """

    def __init__(self, point: Vec3, normal: Vec3, material: Material | None = None) -> None:
        """Initialize with a point on the plane, its normal, and optional material."""
        self.point = point
        self.normal = normal
        self.material = material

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

        return HitRecord.create(
            t=t,
            ray=ray,
            outward_normal=self.normal,
            material=self.material,
            shape=self,
        )
