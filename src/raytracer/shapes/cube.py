"""Axis-aligned box shape with ray-box intersection via slab method."""

import math

import numpy as np

from raytracer import sampling, uv
from raytracer.aabb import AABB
from raytracer.base import Hittable, Material
from raytracer.hit import HitRecord
from raytracer.jit import select
from raytracer.ray import Ray
from raytracer.vec3 import EPSILON, Vec3, vec3


def _cube_intersect_python(
    ray_origin: Vec3,
    ray_direction: Vec3,
    box_min: Vec3,
    box_max: Vec3,
    t_min: float,
    t_max: float,
) -> tuple[float, int]:
    """Compute ray-box intersection using the slab method.

    Parameters
    ----------
    ray_origin : Vec3
        Ray origin.
    ray_direction : Vec3
        Ray direction.
    box_min : Vec3
        Corner with smallest coordinates.
    box_max : Vec3
        Corner with largest coordinates.
    t_min : float
        Minimum valid t parameter.
    t_max : float
        Maximum valid t parameter.

    Returns
    -------
    tuple[float, int]
        (t, axis) where axis (0=x, 1=y, 2=z) identifies the slab that
        produced the hit face, or (-1.0, -1) if no intersection.
    """
    t_near = -math.inf
    t_far = math.inf
    near_axis = 0
    far_axis = 0

    for axis in range(3):
        direction_component = ray_direction[axis]

        if abs(direction_component) < EPSILON:
            if ray_origin[axis] < box_min[axis] or ray_origin[axis] > box_max[axis]:
                return (-1.0, -1)
            continue

        inverse_direction = 1.0 / direction_component
        t0 = (box_min[axis] - ray_origin[axis]) * inverse_direction
        t1 = (box_max[axis] - ray_origin[axis]) * inverse_direction

        if inverse_direction < 0.0:
            t0, t1 = t1, t0

        if t0 > t_near:
            t_near = t0
            near_axis = axis
        if t1 < t_far:
            t_far = t1
            far_axis = axis

        if t_near > t_far:
            return (-1.0, -1)

    if t_near >= t_min and t_near <= t_max:
        return (t_near, near_axis)
    if t_far >= t_min and t_far <= t_max:
        return (t_far, far_axis)
    return (-1.0, -1)


_cube_intersect = select("cube_intersect", _cube_intersect_python)
_cube_sample_direction = select("cube_sample_direction", sampling.cube_sample_direction)
_cube_visible_area = select("cube_visible_area", sampling.cube_visible_area)
_area_pdf = select("area_pdf", sampling.area_pdf)
_cube_uv = select("cube_uv", uv.cube_uv)


class Cube(Hittable):
    """An axis-aligned box defined by two opposite corners.

    Textures are mapped in full onto each of the six faces.

    Attributes
    ----------
    minimum : Vec3
        Corner with smallest coordinates.
    maximum : Vec3
        Corner with largest coordinates.
    material : Material | None
        Material assigned to this cube.
    """

    is_samplable = True

    def __init__(self, minimum: Vec3, maximum: Vec3, material: Material | None = None) -> None:
        """Initialize with minimum and maximum corners and optional material."""
        self.minimum = minimum
        self.maximum = maximum
        self.material = material

    def hit(self, ray: Ray, t_min: float, t_max: float) -> HitRecord | None:
        """Test ray-box intersection using the slab method.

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
        hit_t, hit_axis = _cube_intersect(
            ray_origin=ray.origin,
            ray_direction=ray.direction,
            box_min=self.minimum,
            box_max=self.maximum,
            t_min=t_min,
            t_max=t_max,
        )
        if hit_axis < 0:
            return None

        # Outward normal points along the hit axis, away from box center. The side is
        # derived from the hit position, not the ray direction: a ray leaving the box
        # hits the opposite face from one entering it.
        hit_coordinate = ray.origin[hit_axis] + hit_t * ray.direction[hit_axis]
        center_coordinate = 0.5 * (self.minimum[hit_axis] + self.maximum[hit_axis])
        outward_normal = vec3(x=0.0, y=0.0, z=0.0)
        side = 1.0 if hit_coordinate > center_coordinate else -1.0
        outward_normal[hit_axis] = side
        u, v = _cube_uv(ray.at(t=hit_t), self.minimum, self.maximum, hit_axis, side)

        return HitRecord.create(
            t=hit_t,
            ray=ray,
            outward_normal=outward_normal,
            material=self.material,
            shape=self,
            u=u,
            v=v,
        )

    def sample_direction(self, origin: Vec3, rng: np.random.Generator) -> Vec3:
        """Choose a random direction from a point toward this cube."""
        r1, r2, r3 = rng.random(size=3)
        x, y, z = _cube_sample_direction(origin, self.minimum, self.maximum, r1, r2, r3)
        return vec3(x=x, y=y, z=z)

    def direction_pdf(self, ray: Ray, record: HitRecord) -> float:
        """Return the density of ``sample_direction`` for a ray hitting this cube."""
        area = _cube_visible_area(ray.origin, self.minimum, self.maximum)
        return _area_pdf(ray.direction, record.t, record.geometric_normal, area)

    def bounding_box(self) -> AABB:
        """Return the axis-aligned bounding box for this cube.

        Returns
        -------
        AABB
            Bounding box (same as the cube itself).
        """
        return AABB(minimum=self.minimum.copy(), maximum=self.maximum.copy())
