"""Math for sampling directions toward light sources.

These functions are plain Python but restricted to what Numba can compile:
``raytracer.jit.kernels`` wraps the same code with ``@njit``, so the formulas
exist only once. For that reason they must not call each other, and they return
directions as tuples, which compiled code handles without allocating memory.
Random numbers are passed in as arguments, uniform in [0, 1).

All densities are per unit solid angle, as seen from the point being lit.
"""

import math

from raytracer.vec3 import EPSILON, Vec3


def power_heuristic(pdf: float, other_pdf: float) -> float:
    """Weight a sample when two strategies could have produced it.

    The weights of both strategies add up to one, so combining them does not
    change the expected result, and each is trusted where its density is high.

    Parameters
    ----------
    pdf : float
        Density of the strategy that produced the sample.
    other_pdf : float
        Density of the other strategy for the same sample.

    Returns
    -------
    float
        Weight in [0, 1].
    """
    if pdf <= 0.0:
        return 0.0
    ratio = other_pdf / pdf
    return 1.0 / (1.0 + ratio * ratio)


def area_pdf(direction: Vec3, t: float, normal: Vec3, area: float) -> float:
    """Convert a uniform density over a surface into a density over directions.

    Parameters
    ----------
    direction : Vec3
        Ray direction (not necessarily normalized).
    t : float
        Ray parameter of the hit on the surface.
    normal : Vec3
        Unit surface normal at the hit (either side).
    area : float
        Total area being sampled.

    Returns
    -------
    float
        ``distance^2 / (cos(theta) * area)``, or 0 for edge-on surfaces.
    """
    projection = abs(
        direction[0] * normal[0] + direction[1] * normal[1] + direction[2] * normal[2]
    )
    if projection < EPSILON or area <= 0.0:
        return 0.0
    length_squared = (
        direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2]
    )
    return t * t * length_squared * math.sqrt(length_squared) / (projection * area)


def sphere_sample_direction(
    origin: Vec3, center: Vec3, radius: float, r1: float, r2: float
) -> tuple[float, float, float]:
    """Sample a direction uniformly in the cone that a sphere subtends.

    From inside the sphere, every direction hits it: the whole unit sphere of
    directions is sampled.

    Parameters
    ----------
    origin : Vec3
        Point being lit.
    center : Vec3
        Sphere center.
    radius : float
        Sphere radius.
    r1, r2 : float
        Uniform random numbers.

    Returns
    -------
    tuple[float, float, float]
        Unit direction.
    """
    wx = center[0] - origin[0]
    wy = center[1] - origin[1]
    wz = center[2] - origin[2]
    distance_squared = wx * wx + wy * wy + wz * wz
    radius_squared = radius * radius

    if distance_squared <= radius_squared:
        wx, wy, wz = 0.0, 0.0, 1.0
        cone_height = 2.0
    else:
        distance = math.sqrt(distance_squared)
        wx, wy, wz = wx / distance, wy / distance, wz / distance
        # 1 - cos(theta_max), written to stay accurate for small distant spheres
        sin_squared = radius_squared / distance_squared
        cone_height = sin_squared / (1.0 + math.sqrt(1.0 - sin_squared))

    drop = r2 * cone_height
    along = 1.0 - drop
    across = math.sqrt(max(0.0, drop * (2.0 - drop)))
    phi = 2.0 * math.pi * r1
    a = across * math.cos(phi)
    b = across * math.sin(phi)

    # Orthonormal basis around w (Duff et al., "Building an Orthonormal Basis, Revisited")
    sign = 1.0 if wz >= 0.0 else -1.0
    c = -1.0 / (sign + wz)
    d = wx * wy * c
    return (
        a * (1.0 + sign * wx * wx * c) + b * d + along * wx,
        a * sign * d + b * (sign + wy * wy * c) + along * wy,
        -a * sign * wx - b * wy + along * wz,
    )


def sphere_direction_pdf(origin: Vec3, center: Vec3, radius: float) -> float:
    """Return the density of ``sphere_sample_direction`` for directions hitting the sphere.

    Parameters
    ----------
    origin : Vec3
        Point being lit.
    center : Vec3
        Sphere center.
    radius : float
        Sphere radius.

    Returns
    -------
    float
        Constant density over the subtended cone.
    """
    x = center[0] - origin[0]
    y = center[1] - origin[1]
    z = center[2] - origin[2]
    distance_squared = x * x + y * y + z * z
    radius_squared = radius * radius
    if distance_squared <= radius_squared:
        return 1.0 / (4.0 * math.pi)
    sin_squared = radius_squared / distance_squared
    cone_height = sin_squared / (1.0 + math.sqrt(1.0 - sin_squared))
    if cone_height <= 0.0:
        return 0.0
    return 1.0 / (2.0 * math.pi * cone_height)


def triangle_area(v0: Vec3, v1: Vec3, v2: Vec3) -> float:
    """Return the area of a triangle.

    Parameters
    ----------
    v0, v1, v2 : Vec3
        Triangle vertices.

    Returns
    -------
    float
        Area.
    """
    ax, ay, az = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
    bx, by, bz = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
    cx = ay * bz - az * by
    cy = az * bx - ax * bz
    cz = ax * by - ay * bx
    return 0.5 * math.sqrt(cx * cx + cy * cy + cz * cz)


def triangle_sample_direction(
    origin: Vec3, v0: Vec3, v1: Vec3, v2: Vec3, r1: float, r2: float
) -> tuple[float, float, float]:
    """Sample the direction toward a uniformly distributed point of a triangle.

    Parameters
    ----------
    origin : Vec3
        Point being lit.
    v0, v1, v2 : Vec3
        Triangle vertices.
    r1, r2 : float
        Uniform random numbers.

    Returns
    -------
    tuple[float, float, float]
        Unit direction (zero if the sampled point coincides with ``origin``).
    """
    root = math.sqrt(r1)
    b1 = root * (1.0 - r2)
    b2 = root * r2
    b0 = 1.0 - b1 - b2
    x = b0 * v0[0] + b1 * v1[0] + b2 * v2[0] - origin[0]
    y = b0 * v0[1] + b1 * v1[1] + b2 * v2[1] - origin[1]
    z = b0 * v0[2] + b1 * v1[2] + b2 * v2[2] - origin[2]
    length = math.sqrt(x * x + y * y + z * z)
    if length <= 0.0:
        return (0.0, 0.0, 0.0)
    return (x / length, y / length, z / length)


def cube_visible_area(origin: Vec3, box_min: Vec3, box_max: Vec3) -> float:
    """Return the total area of the box faces that can be seen from a point.

    Parameters
    ----------
    origin : Vec3
        Point being lit.
    box_min, box_max : Vec3
        Box corners.

    Returns
    -------
    float
        Area of the faces turned toward ``origin``, or of all six from inside.
    """
    visible_area = 0.0
    half_area = 0.0
    is_inside = True
    for axis in range(3):
        i, j = (axis + 1) % 3, (axis + 2) % 3
        face_area = (box_max[i] - box_min[i]) * (box_max[j] - box_min[j])
        half_area += face_area
        if origin[axis] < box_min[axis] or origin[axis] > box_max[axis]:
            visible_area += face_area
            is_inside = False
    return 2.0 * half_area if is_inside else visible_area


def cube_sample_direction(
    origin: Vec3, box_min: Vec3, box_max: Vec3, r1: float, r2: float, r3: float
) -> tuple[float, float, float]:
    """Sample the direction toward a uniform point on the visible faces of a box.

    Parameters
    ----------
    origin : Vec3
        Point being lit.
    box_min, box_max : Vec3
        Box corners.
    r1, r2, r3 : float
        Uniform random numbers: the first selects the face.

    Returns
    -------
    tuple[float, float, float]
        Unit direction (zero if no face is visible or the sampled point
        coincides with ``origin``).
    """
    total_area = 0.0
    is_inside = True
    for axis in range(3):
        if origin[axis] < box_min[axis] or origin[axis] > box_max[axis]:
            is_inside = False
    for axis in range(3):
        i, j = (axis + 1) % 3, (axis + 2) % 3
        face_area = (box_max[i] - box_min[i]) * (box_max[j] - box_min[j])
        if is_inside:
            total_area += 2.0 * face_area
        elif origin[axis] < box_min[axis] or origin[axis] > box_max[axis]:
            total_area += face_area

    # Pick a visible face with probability proportional to its area
    remaining = r1 * total_area
    face_axis = -1
    face_position = 0.0
    for axis in range(3):
        i, j = (axis + 1) % 3, (axis + 2) % 3
        face_area = (box_max[i] - box_min[i]) * (box_max[j] - box_min[j])
        if face_area <= 0.0:
            continue
        if remaining >= 0.0 and (is_inside or origin[axis] < box_min[axis]):
            face_axis = axis
            face_position = box_min[axis]
            remaining -= face_area
        if remaining >= 0.0 and (is_inside or origin[axis] > box_max[axis]):
            face_axis = axis
            face_position = box_max[axis]
            remaining -= face_area
    if face_axis < 0:
        return (0.0, 0.0, 0.0)

    # r2 and r3 locate the point along the two axes of the face
    x = box_min[0] + (r2 if face_axis == 2 else r3) * (box_max[0] - box_min[0])
    y = box_min[1] + (r2 if face_axis == 0 else r3) * (box_max[1] - box_min[1])
    z = box_min[2] + (r2 if face_axis == 1 else r3) * (box_max[2] - box_min[2])
    if face_axis == 0:
        x = face_position
    elif face_axis == 1:
        y = face_position
    else:
        z = face_position

    x, y, z = x - origin[0], y - origin[1], z - origin[2]
    length = math.sqrt(x * x + y * y + z * z)
    if length <= 0.0:
        return (0.0, 0.0, 0.0)
    return (x / length, y / length, z / length)
