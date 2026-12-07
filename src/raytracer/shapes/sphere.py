"""Sphere shape with ray-sphere intersection via quadratic formula."""

import math

import numpy as np

from raytracer import sampling
from raytracer.aabb import AABB
from raytracer.base import Hittable, Material
from raytracer.hit import HitRecord
from raytracer.jit import select
from raytracer.ray import Ray
from raytracer.vec3 import Vec3, dot, vec3


def _sphere_intersect_t_python(
    origin: Vec3,
    direction: Vec3,
    center: Vec3,
    radius: float,
    t_min: float,
    t_max: float,
) -> float:
    """Compute sphere-ray intersection using quadratic formula.

    Parameters
    ----------
    origin : Vec3
        Ray origin point.
    direction : Vec3
        Ray direction vector.
    center : Vec3
        Sphere center point.
    radius : float
        Sphere radius.
    t_min : float
        Minimum t parameter to consider.
    t_max : float
        Maximum t parameter to consider.

    Returns
    -------
    float
        t parameter of intersection, or -1.0 if no intersection.
    """
    oc = origin - center
    a = dot(a=direction, b=direction)
    half_b = dot(a=oc, b=direction)
    c = dot(a=oc, b=oc) - radius * radius

    discriminant = half_b * half_b - a * c
    if discriminant < 0:
        return -1.0

    sqrt_discriminant = math.sqrt(discriminant)

    root = (-half_b - sqrt_discriminant) / a
    if root < t_min or root > t_max:
        root = (-half_b + sqrt_discriminant) / a
        if root < t_min or root > t_max:
            return -1.0
    return root


_sphere_intersect_t = select("sphere_intersect_t", _sphere_intersect_t_python)
_sphere_sample_direction = select("sphere_sample_direction", sampling.sphere_sample_direction)
_sphere_direction_pdf = select("sphere_direction_pdf", sampling.sphere_direction_pdf)


class Sphere(Hittable):
    """A sphere defined by center and radius.

    Attributes
    ----------
    center : Vec3
        Center point of the sphere.
    radius : float
        Radius of the sphere (must be positive).
    material : Material | None
        Material assigned to this sphere.
    """

    is_samplable = True

    def __init__(self, center: Vec3, radius: float, material: Material | None = None) -> None:
        """Initialize with center position, radius, and optional material."""
        self.center = center
        self.radius = radius
        self.material = material

    def hit(self, ray: Ray, t_min: float, t_max: float) -> HitRecord | None:
        """Test ray-sphere intersection using the quadratic formula.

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
        root = _sphere_intersect_t(
            ray.origin, ray.direction, self.center, self.radius, t_min, t_max
        )
        if root < 0.0:
            return None

        point = ray.at(t=root)
        outward_normal = (point - self.center) / self.radius

        # Spherical UV mapping from the outward normal
        theta = math.acos(max(-1.0, min(1.0, -outward_normal[1])))
        phi = math.atan2(-outward_normal[2], outward_normal[0]) + math.pi

        return HitRecord.create(
            t=root,
            ray=ray,
            outward_normal=outward_normal,
            material=self.material,
            shape=self,
            u=phi / (2.0 * math.pi),
            v=theta / math.pi,
        )

    def sample_direction(self, origin: Vec3, rng: np.random.Generator) -> Vec3:
        """Choose a random direction from a point toward this sphere."""
        r1, r2 = rng.random(size=2)
        x, y, z = _sphere_sample_direction(origin, self.center, self.radius, r1, r2)
        return vec3(x=x, y=y, z=z)

    def direction_pdf(self, ray: Ray, record: HitRecord) -> float:
        """Return the density of ``sample_direction`` for a ray hitting this sphere."""
        return _sphere_direction_pdf(ray.origin, self.center, self.radius)

    def bounding_box(self) -> AABB:
        """Return the axis-aligned bounding box enclosing this sphere.

        Returns
        -------
        AABB
            Bounding box.
        """
        abs_radius = abs(self.radius)
        radius_vec = vec3(x=abs_radius, y=abs_radius, z=abs_radius)
        return AABB(
            minimum=self.center - radius_vec,
            maximum=self.center + radius_vec,
        )
