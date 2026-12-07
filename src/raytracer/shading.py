"""Shading with interpolated normals.

A mesh looks smooth when its normals vary gradually across each flat triangle.
The interpolated *shading* normal then differs from the *geometric* normal of
the triangle, and directions chosen around the former can end up on the wrong
side of the surface. The functions here handle these cases.

Like ``raytracer.sampling``, these are plain Python functions that
``raytracer.jit.kernels`` also compiles with ``@njit``: they must not call each
other, and they return vectors as tuples.
"""

import math

from raytracer.vec3 import EPSILON, Vec3

MIN_FACING_COSINE = 1e-3
"""Smallest cosine allowed between a shading normal and the direction to the viewer."""


def smooth_normal(
    n0: Vec3, n1: Vec3, n2: Vec3, b1: float, b2: float, geometric_normal: Vec3, direction: Vec3
) -> tuple[float, float, float]:
    """Interpolate vertex normals at a point of a triangle.

    Near silhouettes the interpolated normal may face away from the viewer,
    which is impossible for a visible surface: it is then bent just enough to
    face the viewer again.

    Parameters
    ----------
    n0, n1, n2 : Vec3
        Unit normals at the vertices.
    b1, b2 : float
        Barycentric coordinates of the second and third vertex.
    geometric_normal : Vec3
        Unit outward normal of the triangle.
    direction : Vec3
        Direction of the incoming ray (not necessarily normalized).

    Returns
    -------
    tuple[float, float, float]
        Unit outward shading normal.
    """
    b0 = 1.0 - b1 - b2
    x = b0 * n0[0] + b1 * n1[0] + b2 * n2[0]
    y = b0 * n0[1] + b1 * n1[1] + b2 * n2[1]
    z = b0 * n0[2] + b1 * n1[2] + b2 * n2[2]
    length = math.sqrt(x * x + y * y + z * z)
    if length < EPSILON:
        return (geometric_normal[0], geometric_normal[1], geometric_normal[2])
    x, y, z = x / length, y / length, z / length

    # Unit vector toward the viewer, mirrored to the outer side for back-face hits
    facing = (
        direction[0] * geometric_normal[0]
        + direction[1] * geometric_normal[1]
        + direction[2] * geometric_normal[2]
    )
    scale = (-1.0 if facing < 0.0 else 1.0) / math.sqrt(
        direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2]
    )
    wx, wy, wz = scale * direction[0], scale * direction[1], scale * direction[2]
    cosine = x * wx + y * wy + z * wz
    if cosine < MIN_FACING_COSINE:
        missing = MIN_FACING_COSINE - cosine
        x, y, z = x + missing * wx, y + missing * wy, z + missing * wz
        length = math.sqrt(x * x + y * y + z * z)
        if length < EPSILON:
            return (geometric_normal[0], geometric_normal[1], geometric_normal[2])
        x, y, z = x / length, y / length, z / length
    return (x, y, z)


def keep_on_side(
    direction: Vec3, geometric_normal: Vec3, side: float
) -> tuple[float, float, float]:
    """Mirror a direction through the surface if it points to the wrong side.

    Parameters
    ----------
    direction : Vec3
        Scattered direction.
    geometric_normal : Vec3
        Unit normal of the actual surface.
    side : float
        +1 to stay on the side of the normal, -1 for the opposite one.

    Returns
    -------
    tuple[float, float, float]
        Direction of the same length on the requested side.
    """
    height = (
        direction[0] * geometric_normal[0]
        + direction[1] * geometric_normal[1]
        + direction[2] * geometric_normal[2]
    )
    shift = 2.0 * height if height * side < 0.0 else 0.0
    return (
        direction[0] - shift * geometric_normal[0],
        direction[1] - shift * geometric_normal[1],
        direction[2] - shift * geometric_normal[2],
    )


def diffuse_pdf(direction: Vec3, normal: Vec3, geometric_normal: Vec3) -> float:
    """Return the density of a diffuse bounce passed through ``keep_on_side``.

    A direction is chosen either directly or as the mirror image of one below
    the surface, so the densities of both cases add up.

    Parameters
    ----------
    direction : Vec3
        Scattered direction (not necessarily normalized).
    normal : Vec3
        Unit shading normal.
    geometric_normal : Vec3
        Unit normal of the actual surface.

    Returns
    -------
    float
        Density per unit solid angle, 0 below the surface.
    """
    height = (
        direction[0] * geometric_normal[0]
        + direction[1] * geometric_normal[1]
        + direction[2] * geometric_normal[2]
    )
    if height <= 0.0:
        return 0.0
    length = math.sqrt(
        direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2]
    )
    cosine = direction[0] * normal[0] + direction[1] * normal[1] + direction[2] * normal[2]
    normals_cosine = (
        normal[0] * geometric_normal[0]
        + normal[1] * geometric_normal[1]
        + normal[2] * geometric_normal[2]
    )
    mirrored_cosine = cosine - 2.0 * height * normals_cosine
    return (max(0.0, cosine) + max(0.0, mirrored_cosine)) / (length * math.pi)
