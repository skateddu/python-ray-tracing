"""Texture coordinates of flat shapes.

Like ``raytracer.sampling``, these are plain Python functions that
``raytracer.jit.kernels`` also compiles with ``@njit``: they must not call each
other. Seen from outside the shape, ``u`` grows to the right and ``v`` upward,
so images appear upright and not mirrored.
"""

import math

from raytracer.vec3 import Vec3


def cube_uv(
    point: Vec3, box_min: Vec3, box_max: Vec3, axis: int, side: float
) -> tuple[float, float]:
    """Return texture coordinates on a box, with the full image on each face.

    Parameters
    ----------
    point : Vec3
        Point on the surface.
    box_min, box_max : Vec3
        Box corners.
    axis : int
        Axis perpendicular to the face (0=x, 1=y, 2=z).
    side : float
        +1 for the face at ``box_max``, -1 for the one at ``box_min``.

    Returns
    -------
    tuple[float, float]
        ``(u, v)`` in [0, 1], up to rounding.
    """
    # Side faces: v follows y. Top and bottom: u follows x.
    horizontal = 2 if axis == 0 else 0
    vertical = 2 if axis == 1 else 1
    width = box_max[horizontal] - box_min[horizontal]
    height = box_max[vertical] - box_min[vertical]
    u = (point[horizontal] - box_min[horizontal]) / width if width > 0.0 else 0.0
    v = (point[vertical] - box_min[vertical]) / height if height > 0.0 else 0.0

    if axis == 0 and side > 0.0:
        u = 1.0 - u
    elif axis == 1 and side > 0.0:
        v = 1.0 - v
    elif axis == 2 and side < 0.0:
        u = 1.0 - u
    return u, v


def plane_uv(
    point: Vec3, plane_point: Vec3, u_axis: Vec3, v_axis: Vec3, tile_size: float
) -> tuple[float, float]:
    """Return texture coordinates on a plane, repeating in square tiles.

    Parameters
    ----------
    point : Vec3
        Point on the surface.
    plane_point : Vec3
        Reference point of the plane: a lower-left tile corner.
    u_axis, v_axis : Vec3
        Unit vectors spanning the plane.
    tile_size : float
        Side of a tile in world units.

    Returns
    -------
    tuple[float, float]
        ``(u, v)`` in [0, 1].
    """
    x = point[0] - plane_point[0]
    y = point[1] - plane_point[1]
    z = point[2] - plane_point[2]
    u = (x * u_axis[0] + y * u_axis[1] + z * u_axis[2]) / tile_size
    v = (x * v_axis[0] + y * v_axis[1] + z * v_axis[2]) / tile_size
    return u - math.floor(u), v - math.floor(v)
