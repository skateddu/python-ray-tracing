"""Bounding Volume Hierarchy for accelerated ray-scene intersection."""

import logging

import numpy as np

from raytracer.aabb import AABB
from raytracer.base import Hittable
from raytracer.hit import HitRecord
from raytracer.ray import Ray
from raytracer.vec3 import vec3

logger = logging.getLogger(name=__name__)


class BVHNode(Hittable):
    """A node in the Bounding Volume Hierarchy tree.

    Each node stores a bounding box and either two children (interior node)
    or a single hittable object (leaf node). Construction recursively splits
    the object list along the longest axis of their combined bounding box.

    Attributes
    ----------
    left : Hittable
        Left child.
    right : Hittable
        Right child.
    box : AABB
        Bounding box enclosing both children (excludes unbounded objects).
    """

    def __init__(self, objects: list[Hittable], rng: np.random.Generator | None = None) -> None:
        """Build a BVH tree from a list of hittable objects."""
        if rng is None:
            rng = np.random.default_rng()

        # Separate bounded and unbounded objects
        bounded: list[Hittable] = []
        self._unbounded: list[Hittable] = []
        for obj in objects:
            if obj.bounding_box() is not None:
                bounded.append(obj)
            else:
                self._unbounded.append(obj)

        if not bounded:
            # All objects are unbounded — store them as a flat list
            self.left: Hittable | None = None
            self.right: Hittable | None = None
            self.box: AABB | None = None
            logger.debug("BVH: all %d objects are unbounded, using linear scan", len(objects))
            return

        self._build_tree(bounded, rng)

        if self._unbounded:
            logger.debug(
                "BVH: %d bounded objects in tree, %d unbounded in linear scan",
                len(bounded),
                len(self._unbounded),
            )

    def _build_tree(self, objects: list[Hittable], _rng: np.random.Generator) -> None:
        """Recursively build the BVH tree from bounded objects.

        Parameters
        ----------
        objects : list[Hittable]
            Objects to organize (all must have bounding boxes).
        _rng : np.random.Generator
            Random generator (unused, kept for API consistency).
        """
        count = len(objects)

        if count == 1:
            self.left = objects[0]
            self.right = objects[0]
            self.box = objects[0].bounding_box()
            return

        if count == 2:
            self.left = objects[0]
            self.right = objects[1]
            box_left = objects[0].bounding_box()
            box_right = objects[1].bounding_box()
            self.box = AABB.surrounding_box(box_a=box_left, box_b=box_right)
            return

        # Find the longest axis of the combined bounding box
        axis = self._longest_axis(objects)

        # Sort by the chosen axis center
        objects.sort(key=lambda obj: self._box_center(obj, axis))

        mid = count // 2
        self.left = BVHNode(objects=objects[:mid], rng=_rng)
        self.right = BVHNode(objects=objects[mid:], rng=_rng)
        # Rebuild unbounded lists — only the root should track unbounded
        self.left._unbounded = []
        self.right._unbounded = []

        box_left = self.left.bounding_box()
        box_right = self.right.bounding_box()
        if box_left is not None and box_right is not None:
            self.box = AABB.surrounding_box(box_a=box_left, box_b=box_right)
        elif box_left is not None:
            self.box = box_left
        else:
            self.box = box_right

    @staticmethod
    def _longest_axis(objects: list[Hittable]) -> int:
        """Find the axis with the greatest extent across all bounding boxes.

        Parameters
        ----------
        objects : list[Hittable]
            Objects with bounding boxes.

        Returns
        -------
        int
            Axis index (0=x, 1=y, 2=z).
        """
        global_min = vec3(x=float("inf"), y=float("inf"), z=float("inf"))
        global_max = vec3(x=float("-inf"), y=float("-inf"), z=float("-inf"))

        for obj in objects:
            box = obj.bounding_box()
            for i in range(3):
                if box.minimum[i] < global_min[i]:
                    global_min[i] = box.minimum[i]
                if box.maximum[i] > global_max[i]:
                    global_max[i] = box.maximum[i]

        extent = global_max - global_min
        if extent[0] >= extent[1] and extent[0] >= extent[2]:
            return 0
        if extent[1] >= extent[2]:
            return 1
        return 2

    @staticmethod
    def _box_center(obj: Hittable, axis: int) -> float:
        """Get the center of an object's bounding box along an axis.

        Parameters
        ----------
        obj : Hittable
            Object with a bounding box.
        axis : int
            Axis index (0=x, 1=y, 2=z).

        Returns
        -------
        float
            Center coordinate.
        """
        box = obj.bounding_box()
        return (box.minimum[axis] + box.maximum[axis]) / 2.0

    def hit(self, ray: Ray, t_min: float, t_max: float) -> HitRecord | None:
        """Test ray intersection using the BVH tree.

        First tests bounded objects via the tree, then tests unbounded objects
        linearly.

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
        closest_record: HitRecord | None = None
        closest_t = t_max

        # Test bounded objects via tree
        if self.box is not None and self.box.hit(ray=ray, t_min=t_min, t_max=closest_t):
            if (record := self.left.hit(ray=ray, t_min=t_min, t_max=closest_t)) is not None:
                closest_record = record
                closest_t = record.t
            if (record := self.right.hit(ray=ray, t_min=t_min, t_max=closest_t)) is not None:
                closest_record = record
                closest_t = record.t

        # Test unbounded objects linearly
        for obj in self._unbounded:
            if (record := obj.hit(ray=ray, t_min=t_min, t_max=closest_t)) is not None:
                closest_record = record
                closest_t = record.t

        return closest_record

    def bounding_box(self) -> AABB | None:
        """Return the bounding box of this BVH node.

        Returns
        -------
        AABB | None
            Bounding box, or None if the node holds any unbounded object
            (which no finite box could enclose).
        """
        return None if self._unbounded else self.box
