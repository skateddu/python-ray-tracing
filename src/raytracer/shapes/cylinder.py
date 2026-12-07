"""Finite cylinder shape with ray-cylinder intersection via quadratic formula."""

import math

from raytracer.aabb import AABB
from raytracer.base import Hittable, Material
from raytracer.hit import HitRecord
from raytracer.jit import select
from raytracer.ray import Ray
from raytracer.vec3 import EPSILON, Vec3, cross, dot, normalize, vec3


def _cylinder_intersect_python(
    ray_origin: Vec3,
    ray_direction: Vec3,
    center: Vec3,
    axis: Vec3,
    u_axis: Vec3,
    v_axis: Vec3,
    radius: float,
    half_height: float,
    height: float,
    t_min: float,
    t_max: float,
) -> tuple[float, float, float, float, float, float]:
    """Compute ray-cylinder intersection (lateral surface + caps).

    Parameters
    ----------
    ray_origin : Vec3
        Ray origin.
    ray_direction : Vec3
        Ray direction.
    center : Vec3
        Midpoint of the cylinder axis.
    axis : Vec3
        Unit direction vector along the cylinder axis.
    u_axis : Vec3
        Unit vector spanning the plane perpendicular to axis.
    v_axis : Vec3
        Second unit vector spanning the plane perpendicular to axis.
    radius : float
        Radius of the cylinder.
    half_height : float
        Half of the cylinder's total height.
    height : float
        Total height of the cylinder.
    t_min : float
        Minimum valid t parameter.
    t_max : float
        Maximum valid t parameter.

    Returns
    -------
    tuple[float, float, float, float, float, float]
        (t, nx, ny, nz, u, v) on hit, (-1.0, 0.0, 0.0, 0.0, 0.0, 0.0) on miss.
    """
    delta = ray_origin - center
    d_dot_a = dot(a=ray_direction, b=axis)
    delta_dot_a = dot(a=delta, b=axis)

    d_perp = ray_direction - d_dot_a * axis
    delta_perp = delta - delta_dot_a * axis

    closest_t = t_max
    hit_info: tuple[Vec3, float, float] | None = None

    # --- Lateral surface (quadratic) ---
    a = dot(a=d_perp, b=d_perp)
    half_b = dot(a=delta_perp, b=d_perp)
    c = dot(a=delta_perp, b=delta_perp) - radius * radius

    if a > EPSILON:
        discriminant = half_b * half_b - a * c
        if discriminant >= 0.0:
            sqrt_d = math.sqrt(discriminant)
            for sign in (-1.0, 1.0):
                root = (-half_b + sign * sqrt_d) / a
                if root < t_min or root > closest_t:
                    continue
                h = delta_dot_a + root * d_dot_a
                if -half_height <= h <= half_height:
                    axis_point = center + h * axis
                    outward_normal = (ray_origin + root * ray_direction - axis_point) / radius
                    local_x = dot(a=outward_normal, b=u_axis)
                    local_z = dot(a=outward_normal, b=v_axis)
                    u = (math.atan2(local_z, local_x) + math.pi) / (2.0 * math.pi)
                    v = (h + half_height) / height
                    closest_t = root
                    hit_info = (outward_normal, u, v)

    # --- Cap disks (top and bottom) ---
    if abs(d_dot_a) > EPSILON:
        for cap_sign in (-1.0, 1.0):
            cap_h = cap_sign * half_height
            t_cap = (cap_h - delta_dot_a) / d_dot_a
            if t_cap < t_min or t_cap > closest_t:
                continue
            cap_center = center + cap_h * axis
            offset = ray_origin + t_cap * ray_direction - cap_center
            if dot(a=offset, b=offset) <= radius * radius:
                outward_normal = cap_sign * axis
                local_x = dot(a=offset, b=u_axis) / radius
                local_z = dot(a=offset, b=v_axis) / radius
                u = (local_x + 1.0) * 0.5
                v = (local_z + 1.0) * 0.5
                closest_t = t_cap
                hit_info = (outward_normal, u, v)

    if hit_info is None:
        return (-1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    outward_normal, u, v = hit_info
    return (closest_t, outward_normal[0], outward_normal[1], outward_normal[2], u, v)


_cylinder_intersect = select("cylinder_intersect", _cylinder_intersect_python)


class Cylinder(Hittable):
    """A finite cylinder defined by center, axis, radius, and height.

    The cylinder extends symmetrically along the axis from the center,
    with closed caps (disks) at both ends.

    Attributes
    ----------
    center : Vec3
        Midpoint of the cylinder axis.
    axis : Vec3
        Unit direction vector along the cylinder axis.
    radius : float
        Radius of the cylinder.
    height : float
        Total height of the cylinder.
    material : Material | None
        Material assigned to this cylinder.
    """

    def __init__(
        self,
        center: Vec3,
        axis: Vec3,
        radius: float,
        height: float,
        material: Material | None = None,
    ) -> None:
        """Initialize with center, axis direction, radius, height, and optional material."""
        self.center = center
        self.axis = normalize(v=axis)
        self.radius = radius
        self.height = height
        self.material = material
        self._half_height = height / 2.0
        self._u_axis, self._v_axis = self._build_local_frame()

    def _build_local_frame(self) -> tuple[Vec3, Vec3]:
        """Build two orthonormal vectors perpendicular to the cylinder axis.

        Returns
        -------
        tuple[Vec3, Vec3]
            Orthonormal pair (u_axis, v_axis) spanning the plane
            perpendicular to self.axis.
        """
        if abs(self.axis[1]) < 0.9:
            arbitrary = vec3(x=0.0, y=1.0, z=0.0)
        else:
            arbitrary = vec3(x=1.0, y=0.0, z=0.0)
        u_axis = normalize(v=cross(a=self.axis, b=arbitrary))
        v_axis = cross(a=self.axis, b=u_axis)
        return u_axis, v_axis

    def hit(self, ray: Ray, t_min: float, t_max: float) -> HitRecord | None:
        """Test ray-cylinder intersection (lateral surface + caps).

        The lateral surface is solved with a quadratic equation obtained
        by projecting the ray onto the plane perpendicular to the axis.
        Cap intersections are ray-disk tests at both ends.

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
        t, nx, ny, nz, u, v = _cylinder_intersect(
            ray_origin=ray.origin,
            ray_direction=ray.direction,
            center=self.center,
            axis=self.axis,
            u_axis=self._u_axis,
            v_axis=self._v_axis,
            radius=self.radius,
            half_height=self._half_height,
            height=self.height,
            t_min=t_min,
            t_max=t_max,
        )
        if t < 0.0:
            return None

        return HitRecord.create(
            t=t,
            ray=ray,
            outward_normal=vec3(x=nx, y=ny, z=nz),
            material=self.material,
            shape=self,
            u=u,
            v=v,
        )

    def bounding_box(self) -> AABB:
        """Return the axis-aligned bounding box enclosing this cylinder.

        For each axis i, the disk extent is ``radius * sqrt(1 - axis[i]^2)``.

        Returns
        -------
        AABB
            Bounding box.
        """
        min_vals = vec3(x=0.0, y=0.0, z=0.0)
        max_vals = vec3(x=0.0, y=0.0, z=0.0)
        for i in range(3):
            disk_extent = self.radius * math.sqrt(1.0 - self.axis[i] ** 2)
            top_i = self.center[i] + self._half_height * self.axis[i]
            bot_i = self.center[i] - self._half_height * self.axis[i]
            min_vals[i] = min(top_i, bot_i) - disk_extent
            max_vals[i] = max(top_i, bot_i) + disk_extent
        return AABB(minimum=min_vals, maximum=max_vals)
