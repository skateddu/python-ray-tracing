"""Numba JIT-compiled kernels for hot-path ray tracing operations.

All functions are decorated with ``@njit(cache=True)`` for ahead-of-time
compilation on first call and disk caching for subsequent runs.
"""

import math

from numba import njit
import numpy as np

from raytracer import sampling, shading, uv
from raytracer.vec3 import EPSILON, Vec3

# ---------------------------------------------------------------------------
# Vec3 operations
# ---------------------------------------------------------------------------


@njit(cache=True)
def dot(a: Vec3, b: Vec3) -> float:
    """Compute the dot product of two 3-component vectors.

    Parameters
    ----------
    a : Vec3
        First vector.
    b : Vec3
        Second vector.

    Returns
    -------
    float
        Dot product ``a . b``.
    """
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=True)
def cross(a: Vec3, b: Vec3) -> Vec3:
    """Compute the cross product of two 3-component vectors.

    Parameters
    ----------
    a : Vec3
        First vector.
    b : Vec3
        Second vector.

    Returns
    -------
    Vec3
        Cross product ``a x b``.
    """
    result = np.empty(3, dtype=np.float64)
    result[0] = a[1] * b[2] - a[2] * b[1]
    result[1] = a[2] * b[0] - a[0] * b[2]
    result[2] = a[0] * b[1] - a[1] * b[0]
    return result


@njit(cache=True)
def length_squared(v: Vec3) -> float:
    """Return the squared length of a 3-component vector.

    Parameters
    ----------
    v : Vec3
        Input vector.

    Returns
    -------
    float
        Squared magnitude ``|v|^2``.
    """
    return v[0] * v[0] + v[1] * v[1] + v[2] * v[2]


@njit(cache=True)
def length(v: Vec3) -> float:
    """Return the length (magnitude) of a 3-component vector.

    Parameters
    ----------
    v : Vec3
        Input vector.

    Returns
    -------
    float
        Magnitude ``|v|``.
    """
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


@njit(cache=True)
def normalize(v: Vec3) -> Vec3:
    """Return a unit vector in the same direction.

    Parameters
    ----------
    v : Vec3
        Input vector (must be non-zero).

    Returns
    -------
    Vec3
        Unit vector ``v / |v|``.
    """
    inv_len = 1.0 / math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    result = np.empty(3, dtype=np.float64)
    result[0] = v[0] * inv_len
    result[1] = v[1] * inv_len
    result[2] = v[2] * inv_len
    return result


@njit(cache=True)
def reflect(v: Vec3, n: Vec3) -> Vec3:
    """Reflect vector v around surface normal n.

    Parameters
    ----------
    v : Vec3
        Incident vector.
    n : Vec3
        Surface normal (must be unit vector).

    Returns
    -------
    Vec3
        Reflected vector ``v - 2(v.n)n``.
    """
    d = 2.0 * (v[0] * n[0] + v[1] * n[1] + v[2] * n[2])
    result = np.empty(3, dtype=np.float64)
    result[0] = v[0] - d * n[0]
    result[1] = v[1] - d * n[1]
    result[2] = v[2] - d * n[2]
    return result


@njit(cache=True)
def refract(uv: Vec3, n: Vec3, etai_over_etat: float) -> Vec3:
    """Refract a unit vector through a surface using Snell's law.

    Parameters
    ----------
    uv : Vec3
        Incident unit vector.
    n : Vec3
        Surface normal (must be unit vector).
    etai_over_etat : float
        Ratio of refractive indices (incident / transmitted).

    Returns
    -------
    Vec3
        Refracted vector.
    """
    cos_theta = min(-(uv[0] * n[0] + uv[1] * n[1] + uv[2] * n[2]), 1.0)

    perp_x = etai_over_etat * (uv[0] + cos_theta * n[0])
    perp_y = etai_over_etat * (uv[1] + cos_theta * n[1])
    perp_z = etai_over_etat * (uv[2] + cos_theta * n[2])

    perp_len_sq = perp_x * perp_x + perp_y * perp_y + perp_z * perp_z
    par_factor = -math.sqrt(abs(1.0 - perp_len_sq))

    result = np.empty(3, dtype=np.float64)
    result[0] = perp_x + par_factor * n[0]
    result[1] = perp_y + par_factor * n[1]
    result[2] = perp_z + par_factor * n[2]
    return result


# ---------------------------------------------------------------------------
# Intersection kernels
# ---------------------------------------------------------------------------


@njit(cache=True)
def sphere_intersect_t(
    origin: Vec3,
    direction: Vec3,
    center: Vec3,
    radius: float,
    t_min: float,
    t_max: float,
) -> float:
    """Compute the nearest ray-sphere intersection parameter.

    Uses the half-b optimization of the quadratic formula.

    Parameters
    ----------
    origin : Vec3
        Ray origin.
    direction : Vec3
        Ray direction.
    center : Vec3
        Sphere center.
    radius : float
        Sphere radius.
    t_min : float
        Minimum valid t parameter.
    t_max : float
        Maximum valid t parameter.

    Returns
    -------
    float
        Nearest t parameter of intersection, or ``-1.0`` on miss.
    """
    oc_x = origin[0] - center[0]
    oc_y = origin[1] - center[1]
    oc_z = origin[2] - center[2]

    a = direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2]
    half_b = oc_x * direction[0] + oc_y * direction[1] + oc_z * direction[2]
    c = oc_x * oc_x + oc_y * oc_y + oc_z * oc_z - radius * radius

    discriminant = half_b * half_b - a * c
    if discriminant < 0.0:
        return -1.0

    sqrt_d = math.sqrt(discriminant)

    root = (-half_b - sqrt_d) / a
    if root < t_min or root > t_max:
        root = (-half_b + sqrt_d) / a
        if root < t_min or root > t_max:
            return -1.0
    return root


@njit(cache=True)
def aabb_hit_check(
    box_min: Vec3,
    box_max: Vec3,
    ray_origin: Vec3,
    ray_direction: Vec3,
    t_min: float,
    t_max: float,
) -> bool:
    """Test whether a ray intersects an axis-aligned bounding box.

    Uses the slab method with early exit.

    Parameters
    ----------
    box_min : Vec3
        Corner with smallest coordinates.
    box_max : Vec3
        Corner with largest coordinates.
    ray_origin : Vec3
        Ray origin.
    ray_direction : Vec3
        Ray direction.
    t_min : float
        Minimum valid t parameter.
    t_max : float
        Maximum valid t parameter.

    Returns
    -------
    bool
        True if the ray passes through the box.
    """
    for axis in range(3):
        d = ray_direction[axis]
        if abs(d) < EPSILON:
            if ray_origin[axis] < box_min[axis] or ray_origin[axis] > box_max[axis]:
                return False
            continue

        inv_d = 1.0 / d
        t0 = (box_min[axis] - ray_origin[axis]) * inv_d
        t1 = (box_max[axis] - ray_origin[axis]) * inv_d

        if inv_d < 0.0:
            t0, t1 = t1, t0
        if t0 > t_min:
            t_min = t0
        if t1 < t_max:
            t_max = t1
        if t_max <= t_min:
            return False

    return True


@njit(cache=True)
def triangle_intersect(
    origin: Vec3,
    direction: Vec3,
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
    t_min: float,
    t_max: float,
) -> tuple[float, float, float]:
    """Compute ray-triangle intersection using the Moller-Trumbore algorithm.

    Returns the parametric distance ``t`` and barycentric coordinates
    ``(u, v)`` in a single pass, avoiding redundant recomputation.

    Parameters
    ----------
    origin : Vec3
        Ray origin.
    direction : Vec3
        Ray direction.
    v0 : Vec3
        First triangle vertex.
    v1 : Vec3
        Second triangle vertex.
    v2 : Vec3
        Third triangle vertex.
    t_min : float
        Minimum valid t parameter.
    t_max : float
        Maximum valid t parameter.

    Returns
    -------
    tuple[float, float, float]
        ``(t, u, v)`` on hit, ``(-1.0, 0.0, 0.0)`` on miss.
    """
    edge1_x = v1[0] - v0[0]
    edge1_y = v1[1] - v0[1]
    edge1_z = v1[2] - v0[2]

    edge2_x = v2[0] - v0[0]
    edge2_y = v2[1] - v0[1]
    edge2_z = v2[2] - v0[2]

    h_x = direction[1] * edge2_z - direction[2] * edge2_y
    h_y = direction[2] * edge2_x - direction[0] * edge2_z
    h_z = direction[0] * edge2_y - direction[1] * edge2_x

    det = edge1_x * h_x + edge1_y * h_y + edge1_z * h_z
    if abs(det) < EPSILON:
        return (-1.0, 0.0, 0.0)

    inv_det = 1.0 / det
    s_x = origin[0] - v0[0]
    s_y = origin[1] - v0[1]
    s_z = origin[2] - v0[2]

    u = inv_det * (s_x * h_x + s_y * h_y + s_z * h_z)
    if u < 0.0 or u > 1.0:
        return (-1.0, 0.0, 0.0)

    q_x = s_y * edge1_z - s_z * edge1_y
    q_y = s_z * edge1_x - s_x * edge1_z
    q_z = s_x * edge1_y - s_y * edge1_x

    v = inv_det * (direction[0] * q_x + direction[1] * q_y + direction[2] * q_z)
    if v < 0.0 or u + v > 1.0:
        return (-1.0, 0.0, 0.0)

    t = inv_det * (edge2_x * q_x + edge2_y * q_y + edge2_z * q_z)
    if t < t_min or t > t_max:
        return (-1.0, 0.0, 0.0)
    return (t, u, v)


@njit(cache=True)
def plane_intersect_t(
    ray_origin: Vec3,
    ray_direction: Vec3,
    plane_point: Vec3,
    plane_normal: Vec3,
    t_min: float,
    t_max: float,
) -> float:
    """Compute the ray-plane intersection parameter.

    Parameters
    ----------
    ray_origin : Vec3
        Ray origin.
    ray_direction : Vec3
        Ray direction.
    plane_point : Vec3
        A point on the plane.
    plane_normal : Vec3
        Surface normal of the plane (must be unit vector).
    t_min : float
        Minimum valid t parameter.
    t_max : float
        Maximum valid t parameter.

    Returns
    -------
    float
        Intersection ``t`` parameter, or ``-1.0`` on miss.
    """
    denominator = (
        ray_direction[0] * plane_normal[0]
        + ray_direction[1] * plane_normal[1]
        + ray_direction[2] * plane_normal[2]
    )
    if abs(denominator) < EPSILON:
        return -1.0

    numerator = (
        (plane_point[0] - ray_origin[0]) * plane_normal[0]
        + (plane_point[1] - ray_origin[1]) * plane_normal[1]
        + (plane_point[2] - ray_origin[2]) * plane_normal[2]
    )
    t = numerator / denominator
    if t < t_min or t > t_max:
        return -1.0
    return t


@njit(cache=True)
def cube_intersect(
    ray_origin: Vec3,
    ray_direction: Vec3,
    box_min: Vec3,
    box_max: Vec3,
    t_min: float,
    t_max: float,
) -> tuple[float, int]:
    """Compute ray-box intersection using the slab method.

    Parameters
    ----------
    ray_origin : Vec3
        Ray origin.
    ray_direction : Vec3
        Ray direction.
    box_min : Vec3
        Corner with smallest coordinates.
    box_max : Vec3
        Corner with largest coordinates.
    t_min : float
        Minimum valid t parameter.
    t_max : float
        Maximum valid t parameter.

    Returns
    -------
    tuple[float, int]
        ``(t, axis)`` where ``axis`` (0=x, 1=y, 2=z) identifies the slab
        that produced the hit face, or ``(-1.0, -1)`` on miss.
    """
    t_near = -math.inf
    t_far = math.inf
    near_axis = 0
    far_axis = 0

    for axis in range(3):
        direction_component = ray_direction[axis]

        if abs(direction_component) < EPSILON:
            if ray_origin[axis] < box_min[axis] or ray_origin[axis] > box_max[axis]:
                return (-1.0, -1)
            continue

        inverse_direction = 1.0 / direction_component
        t0 = (box_min[axis] - ray_origin[axis]) * inverse_direction
        t1 = (box_max[axis] - ray_origin[axis]) * inverse_direction

        if inverse_direction < 0.0:
            t0, t1 = t1, t0

        if t0 > t_near:
            t_near = t0
            near_axis = axis
        if t1 < t_far:
            t_far = t1
            far_axis = axis

        if t_near > t_far:
            return (-1.0, -1)

    if t_near >= t_min and t_near <= t_max:
        return (t_near, near_axis)
    if t_far >= t_min and t_far <= t_max:
        return (t_far, far_axis)
    return (-1.0, -1)


@njit(cache=True)
def cylinder_intersect(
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
        Unit vector spanning the plane perpendicular to ``axis``.
    v_axis : Vec3
        Second unit vector spanning the plane perpendicular to ``axis``.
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
        ``(t, nx, ny, nz, u, v)`` on hit, ``(-1.0, 0.0, 0.0, 0.0, 0.0, 0.0)``
        on miss.
    """
    delta_x = ray_origin[0] - center[0]
    delta_y = ray_origin[1] - center[1]
    delta_z = ray_origin[2] - center[2]

    d_dot_a = ray_direction[0] * axis[0] + ray_direction[1] * axis[1] + ray_direction[2] * axis[2]
    delta_dot_a = delta_x * axis[0] + delta_y * axis[1] + delta_z * axis[2]

    d_perp_x = ray_direction[0] - d_dot_a * axis[0]
    d_perp_y = ray_direction[1] - d_dot_a * axis[1]
    d_perp_z = ray_direction[2] - d_dot_a * axis[2]

    delta_perp_x = delta_x - delta_dot_a * axis[0]
    delta_perp_y = delta_y - delta_dot_a * axis[1]
    delta_perp_z = delta_z - delta_dot_a * axis[2]

    closest_t = t_max
    hit_found = False
    out_nx, out_ny, out_nz = 0.0, 0.0, 0.0
    out_u, out_v = 0.0, 0.0

    # --- Lateral surface (quadratic) ---
    a = d_perp_x * d_perp_x + d_perp_y * d_perp_y + d_perp_z * d_perp_z
    half_b = delta_perp_x * d_perp_x + delta_perp_y * d_perp_y + delta_perp_z * d_perp_z
    c = (
        delta_perp_x * delta_perp_x
        + delta_perp_y * delta_perp_y
        + delta_perp_z * delta_perp_z
        - radius * radius
    )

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
                    axis_point_x = center[0] + h * axis[0]
                    axis_point_y = center[1] + h * axis[1]
                    axis_point_z = center[2] + h * axis[2]
                    px = ray_origin[0] + root * ray_direction[0]
                    py = ray_origin[1] + root * ray_direction[1]
                    pz = ray_origin[2] + root * ray_direction[2]
                    nx = (px - axis_point_x) / radius
                    ny = (py - axis_point_y) / radius
                    nz = (pz - axis_point_z) / radius
                    local_x = nx * u_axis[0] + ny * u_axis[1] + nz * u_axis[2]
                    local_z = nx * v_axis[0] + ny * v_axis[1] + nz * v_axis[2]
                    u = (math.atan2(local_z, local_x) + math.pi) / (2.0 * math.pi)
                    v = (h + half_height) / height
                    closest_t = root
                    out_nx, out_ny, out_nz = nx, ny, nz
                    out_u, out_v = u, v
                    hit_found = True

    # --- Cap disks (top and bottom) ---
    if abs(d_dot_a) > EPSILON:
        for cap_sign in (-1.0, 1.0):
            cap_h = cap_sign * half_height
            t_cap = (cap_h - delta_dot_a) / d_dot_a
            if t_cap < t_min or t_cap > closest_t:
                continue
            cap_center_x = center[0] + cap_h * axis[0]
            cap_center_y = center[1] + cap_h * axis[1]
            cap_center_z = center[2] + cap_h * axis[2]
            px = ray_origin[0] + t_cap * ray_direction[0]
            py = ray_origin[1] + t_cap * ray_direction[1]
            pz = ray_origin[2] + t_cap * ray_direction[2]
            ox = px - cap_center_x
            oy = py - cap_center_y
            oz = pz - cap_center_z
            if ox * ox + oy * oy + oz * oz <= radius * radius:
                nx = cap_sign * axis[0]
                ny = cap_sign * axis[1]
                nz = cap_sign * axis[2]
                local_x = (ox * u_axis[0] + oy * u_axis[1] + oz * u_axis[2]) / radius
                local_z = (ox * v_axis[0] + oy * v_axis[1] + oz * v_axis[2]) / radius
                u = (local_x + 1.0) * 0.5
                v = (local_z + 1.0) * 0.5
                closest_t = t_cap
                out_nx, out_ny, out_nz = nx, ny, nz
                out_u, out_v = u, v
                hit_found = True

    if not hit_found:
        return (-1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    return (closest_t, out_nx, out_ny, out_nz, out_u, out_v)


# ---------------------------------------------------------------------------
# Color / material helpers
# ---------------------------------------------------------------------------


@njit(cache=True)
def linear_to_srgb_value(linear_value: float) -> float:
    """Convert a single linear component to sRGB.

    Applies the official piecewise sRGB transfer function with a
    linear segment below the threshold and a gamma curve above.

    Parameters
    ----------
    linear_value : float
        Linear light intensity in [0, 1].

    Returns
    -------
    float
        sRGB-encoded value in [0, 1].
    """
    clamped = max(0.0, min(linear_value, 1.0))
    if clamped <= 0.0031308:
        return 12.92 * clamped
    return 1.055 * (clamped ** (1.0 / 2.4)) - 0.055


@njit(cache=True)
def schlick_reflectance(cosine: float, refraction_ratio: float) -> float:
    """Schlick's approximation for Fresnel reflectance.

    Parameters
    ----------
    cosine : float
        Cosine of the angle between the ray and the surface normal.
    refraction_ratio : float
        Ratio of refractive indices.

    Returns
    -------
    float
        Approximate reflectance probability in [0, 1].
    """
    r0 = (1.0 - refraction_ratio) / (1.0 + refraction_ratio)
    r0 = r0 * r0
    return r0 + (1.0 - r0) * ((1.0 - cosine) ** 5)


# ---------------------------------------------------------------------------
# Light sampling (compiled from the shared code in raytracer.sampling)
# ---------------------------------------------------------------------------

power_heuristic = njit(cache=True)(sampling.power_heuristic)
area_pdf = njit(cache=True)(sampling.area_pdf)
sphere_sample_direction = njit(cache=True)(sampling.sphere_sample_direction)
sphere_direction_pdf = njit(cache=True)(sampling.sphere_direction_pdf)
triangle_area = njit(cache=True)(sampling.triangle_area)
triangle_sample_direction = njit(cache=True)(sampling.triangle_sample_direction)
cube_visible_area = njit(cache=True)(sampling.cube_visible_area)
cube_sample_direction = njit(cache=True)(sampling.cube_sample_direction)


# ---------------------------------------------------------------------------
# Texture coordinates (compiled from the shared code in raytracer.uv)
# ---------------------------------------------------------------------------

cube_uv = njit(cache=True)(uv.cube_uv)
plane_uv = njit(cache=True)(uv.plane_uv)


# ---------------------------------------------------------------------------
# Interpolated normals (compiled from the shared code in raytracer.shading)
# ---------------------------------------------------------------------------

smooth_normal = njit(cache=True)(shading.smooth_normal)
keep_on_side = njit(cache=True)(shading.keep_on_side)
diffuse_pdf = njit(cache=True)(shading.diffuse_pdf)
