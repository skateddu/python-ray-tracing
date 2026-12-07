"""Light sources that can be sampled directly (next event estimation).

Waiting for a randomly scattered ray to hit a small light is very noisy.
Instead, at each diffuse bounce the renderer also aims a ray at a light chosen
here. Emissive spheres, cubes and triangles (including meshes) are supported;
other emissive shapes still light the scene, but only when hit by chance.
"""

from __future__ import annotations

import numpy as np

from raytracer.base import Hittable
from raytracer.bvh import BVHNode
from raytracer.hit import HitRecord, HittableList
from raytracer.materials import DiffuseLight
from raytracer.ray import Ray
from raytracer.shapes.mesh import TriangleMesh
from raytracer.vec3 import Vec3


def collect_shapes(world: Hittable) -> list[Hittable]:
    """Flatten nested lists, BVHs and meshes into a list of shapes.

    Parameters
    ----------
    world : Hittable
        Scene geometry.

    Returns
    -------
    list[Hittable]
        Primitive shapes. Custom containers are returned as they are.
    """
    shapes: list[Hittable] = []
    pending: list[Hittable | None] = [world]
    while pending:
        obj = pending.pop()
        if obj is None:
            continue
        if type(obj) is HittableList:
            pending.extend(reversed(obj.objects))
        elif type(obj) is BVHNode:
            pending.extend(reversed(obj._unbounded))
            # Single-object nodes store the same child twice
            if obj.right is not obj.left:
                pending.append(obj.right)
            pending.append(obj.left)
        elif type(obj) is TriangleMesh:
            pending.append(obj._bvh)
        else:
            shapes.append(obj)
    return shapes


def is_sampled_light(shape: Hittable) -> bool:
    """Tell whether a shape is a light that can be sampled directly."""
    return shape.is_samplable and type(getattr(shape, "material", None)) is DiffuseLight


class LightSampler:
    """Choose directions toward the lights of a scene.

    Attributes
    ----------
    lights : list[Hittable]
        Lights that can be sampled, each chosen with equal probability.
    """

    def __init__(self, world: Hittable) -> None:
        """Find the lights of a scene."""
        # dict.fromkeys removes duplicates while keeping a reproducible order
        self.lights = list(dict.fromkeys(filter(is_sampled_light, collect_shapes(world))))
        self._light_set = set(self.lights)  # shapes compare by identity

    def sample(self, origin: Vec3, rng: np.random.Generator) -> tuple[Hittable, Vec3]:
        """Choose a light and a direction toward it.

        Parameters
        ----------
        origin : Vec3
            Point being lit.
        rng : np.random.Generator
            Random number generator.

        Returns
        -------
        tuple[Hittable, Vec3]
            The chosen light and a direction toward it. The light may be
            hidden by other objects.
        """
        light = self.lights[int(rng.random() * len(self.lights))]
        return light, light.sample_direction(origin=origin, rng=rng)

    def pdf(self, ray: Ray, record: HitRecord) -> float:
        """Return the density with which ``sample`` generates a ray that hit a light.

        Parameters
        ----------
        ray : Ray
            Ray starting from the point being lit.
        record : HitRecord
            Closest hit of the ray.

        Returns
        -------
        float
            Density per unit solid angle, 0 if the hit is not a sampled light.
        """
        if record.shape not in self._light_set:
            return 0.0
        return record.shape.direction_pdf(ray=ray, record=record) / len(self.lights)
