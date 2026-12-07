"""Hit record and hittable list for ray-object intersection."""

from __future__ import annotations

from dataclasses import dataclass, field

from raytracer.aabb import AABB
from raytracer.base import Hittable, Material
from raytracer.ray import Ray
from raytracer.vec3 import Vec3, dot, vec3


@dataclass
class HitRecord:
    """Record of a ray-object intersection.

    Attributes
    ----------
    t : float
        Parameter along the ray where the hit occurred.
    point : Vec3
        World-space position of the hit.
    normal : Vec3
        Surface normal at the hit point (always points against the ray).
    is_front_face : bool
        True if the ray hit the outside surface.
    material : Material | None
        Material of the hit surface.
    u : float
        Horizontal texture coordinate in [0, 1].
    v : float
        Vertical texture coordinate in [0, 1].
    shape : Hittable | None
        Shape that was hit, used to recognize light sources.
    geometric_normal : Vec3 | None
        Normal of the actual surface, on the same side as ``normal``. It differs
        from ``normal`` only with interpolated normals; None means they are equal.
    """

    t: float = 0.0
    point: Vec3 = field(default_factory=lambda: vec3(x=0, y=0, z=0))
    normal: Vec3 = field(default_factory=lambda: vec3(x=0, y=0, z=0))
    is_front_face: bool = True
    material: Material | None = None
    u: float = 0.0
    v: float = 0.0
    shape: Hittable | None = None
    geometric_normal: Vec3 | None = None

    def __post_init__(self) -> None:
        """Use the shading normal as geometric normal unless given."""
        if self.geometric_normal is None:
            self.geometric_normal = self.normal

    @property
    def has_smooth_normal(self) -> bool:
        """Whether the shading normal was interpolated."""
        return self.geometric_normal is not self.normal

    def set_face_normal(self, ray: Ray, outward_normal: Vec3) -> None:
        """Set the normal to always point against the incoming ray.

        Parameters
        ----------
        ray : Ray
            The incoming ray.
        outward_normal : Vec3
            The outward-pointing surface normal (unit vector).
        """
        self.is_front_face = dot(a=ray.direction, b=outward_normal) < 0.0
        self.normal = outward_normal if self.is_front_face else -outward_normal
        self.geometric_normal = self.normal

    @staticmethod
    def create(
        t: float,
        ray: Ray,
        outward_normal: Vec3,
        material: Material | None,
        u: float = 0.0,
        v: float = 0.0,
        shape: Hittable | None = None,
        shading_normal: Vec3 | None = None,
    ) -> HitRecord:
        """Create a HitRecord with proper face normal orientation.

        Encapsulates the common pattern of constructing a record,
        computing the hit point, and setting the face normal.

        Parameters
        ----------
        t : float
            Parameter along the ray where the hit occurred.
        ray : Ray
            The ray that produced the hit.
        outward_normal : Vec3
            Outward-pointing normal of the actual surface (unit vector).
        material : Material | None
            Material of the hit surface.
        u : float
            Horizontal texture coordinate in [0, 1].
        v : float
            Vertical texture coordinate in [0, 1].
        shape : Hittable | None
            Shape that was hit.
        shading_normal : Vec3 | None
            Outward-pointing interpolated normal (unit vector), if any.

        Returns
        -------
        HitRecord
            Fully initialized hit record.
        """
        is_front_face = dot(a=ray.direction, b=outward_normal) < 0.0
        geometric_normal = outward_normal if is_front_face else -outward_normal
        if shading_normal is None:
            normal = geometric_normal
        else:
            normal = shading_normal if is_front_face else -shading_normal
        return HitRecord(
            t=t,
            point=ray.at(t=t),
            normal=normal,
            is_front_face=is_front_face,
            material=material,
            u=u,
            v=v,
            shape=shape,
            geometric_normal=geometric_normal,
        )


class HittableList(Hittable):
    """Collection of hittable objects tested sequentially.

    Attributes
    ----------
    objects : list[Hittable]
        List of hittable objects in the scene.
    """

    def __init__(self, objects: list[Hittable] | None = None) -> None:
        """Initialize the list, optionally from an existing list of objects."""
        self.objects: list[Hittable] = objects if objects is not None else []

    def add(self, obj: Hittable) -> None:
        """Append a hittable object to the list.

        Parameters
        ----------
        obj : Hittable
            Object to add.
        """
        self.objects.append(obj)

    def hit(self, ray: Ray, t_min: float, t_max: float) -> HitRecord | None:
        """Find the closest intersection across all objects.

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

        for obj in self.objects:
            if (record := obj.hit(ray=ray, t_min=t_min, t_max=closest_t)) is not None:
                closest_record = record
                closest_t = record.t

        return closest_record

    def bounding_box(self) -> AABB | None:
        """Return the bounding box enclosing all objects.

        Returns
        -------
        AABB | None
            Combined bounding box, or None if the list is empty or contains
            any unbounded object (which no finite box could enclose).
        """
        result: AABB | None = None
        for obj in self.objects:
            box = obj.bounding_box()
            if box is None:
                return None
            result = box if result is None else AABB.surrounding_box(box_a=result, box_b=box)
        return result
