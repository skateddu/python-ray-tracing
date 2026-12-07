"""Materials: Lambertian (diffuse), Metal (specular), and Dielectric (glass)."""

from __future__ import annotations

import math

import numpy as np

from raytracer import shading
from raytracer.base import Material
from raytracer.hit import HitRecord
from raytracer.jit import select
from raytracer.ray import Ray
from raytracer.textures import Texture, wrap_texture
from raytracer.vec3 import (
    Vec3,
    dot,
    is_near_zero,
    length,
    normalize,
    random_in_unit_sphere,
    random_unit_vector,
    reflect,
    refract,
    vec3,
)

_keep_on_side = select("keep_on_side", shading.keep_on_side)
_diffuse_pdf = select("diffuse_pdf", shading.diffuse_pdf)


def _fix_side(direction: Vec3, record: HitRecord, side: float = 1.0) -> Vec3:
    """Keep a scattered direction on one side of a surface with interpolated normals."""
    if not record.has_smooth_normal:
        return direction
    x, y, z = _keep_on_side(direction, record.geometric_normal, side)
    return vec3(x=x, y=y, z=z)


class Lambertian(Material):
    """Diffuse material that scatters rays in random directions around the normal.

    Accepts either a Vec3 color or a Texture object. Vec3 values are
    automatically wrapped in a SolidColor texture.

    Attributes
    ----------
    texture : Texture
        Surface texture providing the albedo color.
    """

    def __init__(self, albedo: Vec3 | Texture) -> None:
        """Initialize with an albedo color or texture."""
        self.texture = wrap_texture(value=albedo)

    def scatter(
        self,
        ray_in: Ray,
        record: HitRecord,
        rng: np.random.Generator | None = None
    ) -> tuple[Vec3, Ray] | None:
        """Scatter the ray in a random direction around the surface normal."""
        scatter_direction = record.normal + random_unit_vector(rng)

        # Catch degenerate scatter direction (random vector opposite to normal)
        if is_near_zero(v=scatter_direction):
            scatter_direction = record.normal
        scatter_direction = _fix_side(direction=scatter_direction, record=record)

        scattered_ray = Ray(origin=record.point, direction=scatter_direction)
        attenuation = self.texture.value(u=record.u, v=record.v, point=record.point)
        return (attenuation, scattered_ray)

    def scattering_pdf(self, record: HitRecord, direction: Vec3) -> float:
        """Return the cosine-weighted density ``cos(theta) / pi``."""
        if record.has_smooth_normal:
            return _diffuse_pdf(direction, record.normal, record.geometric_normal)
        cosine = dot(a=record.normal, b=direction) / length(v=direction)
        return max(0.0, cosine) / math.pi


class Metal(Material):
    """Reflective metal material with optional fuzziness.

    Accepts either a Vec3 color or a Texture object. Vec3 values are
    automatically wrapped in a SolidColor texture.

    Attributes
    ----------
    texture : Texture
        Surface texture providing the albedo color.
    fuzz : float
        Fuzziness factor in [0, 1]. 0 = perfect mirror, 1 = very rough.
    """

    def __init__(self, albedo: Vec3 | Texture, fuzz: float = 0.0) -> None:
        """Initialize with an albedo color or texture and fuzziness factor."""
        self.texture = wrap_texture(value=albedo)
        self.fuzz = min(fuzz, 1.0)

    def scatter(
        self, ray_in: Ray, record: HitRecord, rng: np.random.Generator | None = None
    ) -> tuple[Vec3, Ray] | None:
        """Reflect the ray with optional fuzziness."""
        reflected_direction = reflect(
            v=normalize(v=ray_in.direction), n=record.normal
        )
        reflected_direction = _fix_side(direction=reflected_direction, record=record)

        if self.fuzz > 0.0:
            fuzz_offset = self.fuzz * random_in_unit_sphere(rng)
            reflected_direction = reflected_direction + fuzz_offset

        scattered_ray = Ray(origin=record.point, direction=reflected_direction)

        # Absorb rays that scatter below the surface
        is_above_surface = dot(a=scattered_ray.direction, b=record.geometric_normal) > 0.0
        if not is_above_surface:
            return None

        attenuation = self.texture.value(u=record.u, v=record.v, point=record.point)
        return (attenuation, scattered_ray)


class Dielectric(Material):
    """Transparent material with refraction (glass, water, diamond).

    Uses Snell's law for refraction and Schlick's approximation for
    the probability of reflection vs refraction.

    Attributes
    ----------
    index_of_refraction : float
        Refractive index (1.0 = air, 1.5 = glass, 2.4 = diamond).
    """

    def __init__(self, index_of_refraction: float) -> None:
        """Initialize with a refractive index."""
        self.index_of_refraction = index_of_refraction

    def scatter(
        self, ray_in: Ray, record: HitRecord, rng: np.random.Generator | None = None
    ) -> tuple[Vec3, Ray] | None:
        """Refract or reflect the ray based on Snell's law and Schlick's approximation."""
        if rng is None:
            rng = np.random.default_rng()

        white_attenuation = vec3(x=1.0, y=1.0, z=1.0)

        if record.is_front_face:
            refraction_ratio = 1.0 / self.index_of_refraction
        else:
            refraction_ratio = self.index_of_refraction

        unit_direction = normalize(v=ray_in.direction)
        cos_theta = min(dot(a=-unit_direction, b=record.normal), 1.0)
        sin_theta = math.sqrt(1.0 - cos_theta * cos_theta)

        # Total internal reflection when sin(theta_t) > 1
        is_total_internal_reflection = refraction_ratio * sin_theta > 1.0
        is_schlick_reflection = (
            _schlick_reflectance(cosine=cos_theta, refraction_ratio=refraction_ratio)
            > rng.random()
        )

        if is_total_internal_reflection or is_schlick_reflection:
            out_direction = reflect(v=unit_direction, n=record.normal)
            out_direction = _fix_side(direction=out_direction, record=record)
        else:
            out_direction = refract(
                uv=unit_direction,
                n=record.normal,
                etai_over_etat=refraction_ratio,
            )
            out_direction = _fix_side(direction=out_direction, record=record, side=-1.0)

        scattered_ray = Ray(origin=record.point, direction=out_direction)
        return (white_attenuation, scattered_ray)


def _schlick_reflectance_python(cosine: float, refraction_ratio: float) -> float:
    """Pure-Python Schlick's approximation for reflectance."""
    base_reflectance = (1.0 - refraction_ratio) / (1.0 + refraction_ratio)
    base_reflectance = base_reflectance * base_reflectance
    return base_reflectance + (1.0 - base_reflectance) * ((1.0 - cosine) ** 5)


_schlick_reflectance = select("schlick_reflectance", _schlick_reflectance_python)


class DiffuseLight(Material):
    """Emissive material that emits light but does not scatter incoming rays.

    Accepts either a Vec3 color or a Texture object. Vec3 values are
    automatically wrapped in a SolidColor texture.

    Attributes
    ----------
    texture : Texture
        Surface texture providing the emission color.
    """

    def __init__(self, emit_color: Vec3 | Texture) -> None:
        """Initialize with an emission color or texture."""
        self.texture = wrap_texture(value=emit_color)

    def emitted(self, u: float, v: float, point: Vec3) -> Vec3:
        """Return the texture color at the hit point."""
        return self.texture.value(u=u, v=v, point=point)
