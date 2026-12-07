"""Abstract base classes for the ray tracer: Hittable and Material."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from raytracer.aabb import AABB
from raytracer.config import COLOR_BLACK
from raytracer.ray import Ray
from raytracer.vec3 import Vec3

if TYPE_CHECKING:
    from raytracer.hit import HitRecord


class Hittable(ABC):
    """Abstract base for objects that can be intersected by a ray.

    Attributes
    ----------
    is_samplable : bool
        True if ``sample_direction`` and ``direction_pdf`` are implemented, so
        the shape can be sampled directly when it is a light.
    """

    is_samplable: ClassVar[bool] = False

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

    def sample_direction(self, origin: Vec3, rng: np.random.Generator) -> Vec3:
        """Choose a random direction from a point toward this object.

        Parameters
        ----------
        origin : Vec3
            Starting point.
        rng : np.random.Generator
            Random number generator.

        Returns
        -------
        Vec3
            Unit direction, or zero if the object has no extent from there.
        """
        raise NotImplementedError

    def direction_pdf(self, ray: Ray, record: HitRecord) -> float:
        """Return the density of ``sample_direction`` for a ray hitting this object.

        Parameters
        ----------
        ray : Ray
            Ray starting from the point passed to ``sample_direction``.
        record : HitRecord
            Hit of the ray on this object.

        Returns
        -------
        float
            Density per unit solid angle.
        """
        raise NotImplementedError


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

    def scattering_pdf(self, record: HitRecord, direction: Vec3) -> float | None:
        """Return the density with which ``scatter`` chooses a direction.

        Materials that return a value get direct light sampling. It must match
        ``scatter`` exactly: override both together.

        Parameters
        ----------
        record : HitRecord
            Hit information (point, normal, face).
        direction : Vec3
            Scattered direction (not necessarily normalized).

        Returns
        -------
        float | None
            Density per unit solid angle, or None (default) if it cannot be
            evaluated, as for mirrors and glass.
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
