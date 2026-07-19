"""Axis-aligned bounding box for BVH acceleration."""

from __future__ import annotations

import numpy as np

from raytracer.jit import select
from raytracer.ray import Ray
from raytracer.vec3 import EPSILON, Vec3


def _aabb_hit_python(
    box_min: Vec3,
    box_max: Vec3,
    ray_origin: Vec3,
    ray_direction: Vec3,
    t_min: float,
    t_max: float,
) -> bool:
    """AABB slab test for ray-box intersection.

    Uses the slab method along each axis to determine if a ray passes through
    the axis-aligned bounding box within the parametric range [t_min, t_max].

    Parameters
    ----------
    box_min : Vec3
        Minimum corner of the bounding box.
    box_max : Vec3
        Maximum corner of the bounding box.
    ray_origin : Vec3
        Ray origin point.
    ray_direction : Vec3
        Ray direction vector.
    t_min : float
        Minimum valid t parameter.
    t_max : float
        Maximum valid t parameter.

    Returns
    -------
    bool
        True if the ray passes through the box within [t_min, t_max].
    """
    for axis in range(3):
        direction_component = ray_direction[axis]
        if abs(direction_component) < EPSILON:
            if ray_origin[axis] < box_min[axis] or ray_origin[axis] > box_max[axis]:
                return False
            continue

        inverse_direction = 1.0 / direction_component
        t0 = (box_min[axis] - ray_origin[axis]) * inverse_direction
        t1 = (box_max[axis] - ray_origin[axis]) * inverse_direction

        if inverse_direction < 0.0:
            t0, t1 = t1, t0

        if t0 > t_min:
            t_min = t0
        if t1 < t_max:
            t_max = t1

        if t_max <= t_min:
            return False

    return True


_aabb_hit = select("aabb_hit_check", _aabb_hit_python)


class AABB:
    """Axis-aligned bounding box for BVH acceleration.

    Attributes
    ----------
    minimum : Vec3
        Corner with smallest coordinates.
    maximum : Vec3
        Corner with largest coordinates.
    """

    def __init__(self, minimum: Vec3, maximum: Vec3) -> None:
        """Initialize with minimum and maximum corner coordinates."""
        self.minimum = minimum
        self.maximum = maximum

    def hit(self, ray: Ray, t_min: float, t_max: float) -> bool:
        """Test whether a ray intersects this bounding box.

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
        bool
            True if the ray passes through the box.
        """
        return _aabb_hit(
            box_min=self.minimum,
            box_max=self.maximum,
            ray_origin=ray.origin,
            ray_direction=ray.direction,
            t_min=t_min,
            t_max=t_max,
        )

    @staticmethod
    def surrounding_box(box_a: AABB, box_b: AABB) -> AABB:
        """Compute the bounding box that encloses two boxes.

        Parameters
        ----------
        box_a : AABB
            First bounding box.
        box_b : AABB
            Second bounding box.

        Returns
        -------
        AABB
            The enclosing bounding box.
        """
        small = np.minimum(box_a.minimum, box_b.minimum)
        big = np.maximum(box_a.maximum, box_b.maximum)
        return AABB(minimum=small, maximum=big)
