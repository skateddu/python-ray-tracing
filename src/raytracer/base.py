"""Abstract base classes for the ray tracer: Hittable and Material."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from raytracer.aabb import AABB
from raytracer.config import COLOR_BLACK
from raytracer.ray import Ray
from raytracer.vec3 import Vec3

if TYPE_CHECKING:
    from raytracer.hit import HitRecord


class Hittable(ABC):
    """Abstract base for objects that can be intersected by a ray."""

    @abstractmethod
    def hit(self, ray: Ray, t_min: float, t_max: float) -> HitRecord | None:
        """Test ray intersection within a valid parameter range.

        Parameters
        ----------
        ray : Ray
            The ray to test against.
        t_min : float
            Minimum valid t parameter.
        t_max : float
            Maximum valid t parameter.

        Returns
        -------
        HitRecord | None
            Hit record if intersection found, None otherwise.
        """

    def bounding_box(self) -> AABB | None:
        """Return the axis-aligned bounding box for this object.

        Returns
        -------
        AABB | None
            Bounding box, or None if unbounded (e.g. infinite planes).
        """
        return None


class Material(ABC):
    """Abstract base for materials that define how rays scatter off surfaces."""

    def scatter(
        self, ray_in: Ray, record: HitRecord, rng: np.random.Generator | None = None
    ) -> tuple[Vec3, Ray] | None:
        """Compute the scattered ray and attenuation color.

        Parameters
        ----------
        ray_in : Ray
            The incoming ray.
        record : HitRecord
            Hit information (point, normal, face).
        rng : np.random.Generator | None
            Random number generator.

        Returns
        -------
        tuple[Vec3, Ray] | None
            (attenuation, scattered_ray) if the ray scatters, None if absorbed.
        """
        return None

    def emitted(self, u: float, v: float, point: Vec3) -> Vec3:
        """Return light emitted by this material.

        Parameters
        ----------
        u : float
            Surface u coordinate.
        v : float
            Surface v coordinate.
        point : Vec3
            Hit point in world space.

        Returns
        -------
        Vec3
            Emitted color (default black — non-emissive).
        """
        return COLOR_BLACK
