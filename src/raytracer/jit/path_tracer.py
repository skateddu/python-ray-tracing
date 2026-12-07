"""Fully compiled path tracer: the whole render loop runs in native code.

The kernels in ``raytracer.jit.kernels`` speed up single math operations, but
every call still crosses the Python/native boundary. Here the complete path
(BVH traversal, shading, bounces) is one ``@njit`` call tree working on the
arrays built by ``raytracer.jit.scene``, parallelized over rows with ``prange``.
The physics mirrors ``renderer.ray_color`` and ``materials``; recursion becomes
a loop that multiplies the attenuations along the path.

Vectors are tuples of floats here, not arrays: tuples live in registers, while
every small array is a heap allocation. With many threads those allocations
share cache lines and slow each other down.

Numba's disk cache only tracks changes to the file defining a function. After
editing ``kernels.py``, ``sampling.py``, ``shading.py`` or ``uv.py``, clear
``__pycache__`` so this module is recompiled too.
"""

import math
from typing import NamedTuple

import numba
from numba import njit, prange
import numpy as np
from tqdm import tqdm

from raytracer.base import Hittable
from raytracer.camera import Camera
from raytracer.config import RENDER_SETTINGS, SKY_SETTINGS
from raytracer.jit.kernels import (
    aabb_hit_check,
    area_pdf,
    cube_intersect,
    cube_sample_direction,
    cube_uv,
    cube_visible_area,
    cylinder_intersect,
    diffuse_pdf,
    dot,
    keep_on_side,
    linear_to_srgb_value,
    plane_intersect_t,
    plane_uv,
    power_heuristic,
    schlick_reflectance,
    smooth_normal,
    sphere_direction_pdf,
    sphere_intersect_t,
    sphere_sample_direction,
    triangle_area,
    triangle_intersect,
    triangle_sample_direction,
)
from raytracer.jit.scene import (
    MATERIAL_DIELECTRIC,
    MATERIAL_LAMBERTIAN,
    MATERIAL_LIGHT,
    MATERIAL_NONE,
    SHAPE_CUBE,
    SHAPE_PLANE,
    SHAPE_SPHERE,
    SHAPE_TRIANGLE,
    TEXTURE_CHECKER,
    TEXTURE_SOLID,
    SceneData,
    compile_scene,
)
from raytracer.vec3 import EPSILON, Vec3

Vector = tuple[float, float, float]

T_MIN = RENDER_SETTINGS.ray_t_min

# Median splits halve the shape count, so the tree depth stays far below this
STACK_SIZE = 64

# Rows per thread in each compiled call; the progress bar updates in between
ROWS_PER_THREAD = 8


class CameraData(NamedTuple):
    """Camera vectors used to generate primary rays.

    Attributes
    ----------
    origin : Vec3
        Camera position.
    lower_left : Vec3
        Lower-left corner of the focus plane.
    horizontal, vertical : Vec3
        Full extents of the focus plane.
    right, up : Vec3
        Unit vectors spanning the lens.
    lens_radius : float
        Lens radius (0 = no depth of field).
    """

    origin: Vec3
    lower_left: Vec3
    horizontal: Vec3
    vertical: Vec3
    right: Vec3
    up: Vec3
    lens_radius: float


# ---------------------------------------------------------------------------
# Vector helpers
# ---------------------------------------------------------------------------


@njit(cache=True)
def add_scaled(a: Vector, b: Vector, factor: float) -> Vector:
    """Return ``a + factor * b``."""
    return (a[0] + factor * b[0], a[1] + factor * b[1], a[2] + factor * b[2])


@njit(cache=True)
def point_at(origin: Vector, direction: Vector, t: float) -> Vector:
    """Return the point ``origin + t * direction`` of a ray."""
    return add_scaled(origin, direction, t)


@njit(cache=True)
def multiply(a: Vector, b: Vector) -> Vector:
    """Return the component-wise product."""
    return (a[0] * b[0], a[1] * b[1], a[2] * b[2])


@njit(cache=True)
def unit(v: Vector) -> Vector:
    """Return the vector scaled to length one."""
    inverse_length = 1.0 / math.sqrt(dot(v, v))
    return (v[0] * inverse_length, v[1] * inverse_length, v[2] * inverse_length)


@njit(cache=True)
def mirror(v: Vector, normal: Vector) -> Vector:
    """Reflect a vector around a unit normal."""
    return add_scaled(v, normal, -2.0 * dot(v, normal))


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


@njit(cache=True)
def intersect_shape(
    scene: SceneData, shape: int, origin: Vector, direction: Vector, t_max: float
) -> float:
    """Return the nearest hit distance for one shape, or ``-1.0`` on miss."""
    kind = scene.shape_kind[shape]
    p = scene.shape_params[shape]
    if kind == SHAPE_SPHERE:
        return sphere_intersect_t(origin, direction, p[0:3], p[3], T_MIN, t_max)
    if kind == SHAPE_PLANE:
        return plane_intersect_t(origin, direction, p[0:3], p[3:6], T_MIN, t_max)
    if kind == SHAPE_TRIANGLE:
        return triangle_intersect(origin, direction, p[0:3], p[3:6], p[6:9], T_MIN, t_max)[0]
    if kind == SHAPE_CUBE:
        return cube_intersect(origin, direction, p[0:3], p[3:6], T_MIN, t_max)[0]
    return cylinder_intersect(
        origin, direction, p[0:3], p[3:6], p[6:9], p[9:12], p[12], p[13], p[14], T_MIN, t_max
    )[0]


@njit(cache=True)
def closest_hit(
    scene: SceneData, origin: Vector, direction: Vector, stack: np.ndarray
) -> tuple[int, float]:
    """Find the closest shape along a ray.

    ``stack`` is scratch space for the traversal (``STACK_SIZE`` integers),
    reused across rays to avoid allocating it each time.

    Returns
    -------
    tuple[int, float]
        ``(shape, t)``, with ``shape == -1`` if nothing was hit.
    """
    closest_shape = -1
    closest_t = np.inf

    if scene.bounded_count > 0:
        stack[0] = 0
        stack_size = 1
        while stack_size > 0:
            stack_size -= 1
            node = stack[stack_size]
            if not aabb_hit_check(
                scene.node_min[node], scene.node_max[node], origin, direction, T_MIN, closest_t
            ):
                continue

            first = scene.node_first[node]
            count = scene.node_count[node]
            if count > 0:
                for shape in range(first, first + count):
                    t = intersect_shape(scene, shape, origin, direction, closest_t)
                    if t >= 0.0:
                        closest_shape = shape
                        closest_t = t
                continue

            # Push the far child first, so the near one is visited next
            right = scene.node_right[node]
            if direction[scene.node_axis[node]] >= 0.0:
                near, far = first, right
            else:
                near, far = right, first
            stack[stack_size] = far
            stack[stack_size + 1] = near
            stack_size += 2

    for shape in range(scene.bounded_count, len(scene.shape_kind)):
        t = intersect_shape(scene, shape, origin, direction, closest_t)
        if t >= 0.0:
            closest_shape = shape
            closest_t = t

    return closest_shape, closest_t


@njit(cache=True)
def surface_at(
    scene: SceneData, shape: int, t: float, origin: Vector, direction: Vector
) -> tuple[Vector, Vector, float, float]:
    """Compute outward normals and texture coordinates of a hit.

    Returns
    -------
    tuple[Vector, Vector, float, float]
        ``(geometric_normal, shading_normal, u, v)``. The two normals differ
        only on smooth triangles.
    """
    kind = scene.shape_kind[shape]
    p = scene.shape_params[shape]

    if kind == SHAPE_SPHERE:
        x, y, z = point_at(origin, direction, t)
        nx, ny, nz = (x - p[0]) / p[3], (y - p[1]) / p[3], (z - p[2]) / p[3]
        theta = math.acos(max(-1.0, min(1.0, -ny)))
        phi = math.atan2(-nz, nx) + math.pi
        normal = (nx, ny, nz)
        return normal, normal, phi / (2.0 * math.pi), theta / math.pi

    if kind == SHAPE_PLANE:
        point = point_at(origin, direction, t)
        u, v = plane_uv(point, p[0:3], p[6:9], p[9:12], p[12])
        normal = (p[3], p[4], p[5])
        return normal, normal, u, v

    if kind == SHAPE_TRIANGLE:
        _, b1, b2 = triangle_intersect(origin, direction, p[0:3], p[3:6], p[6:9], T_MIN, np.inf)
        b0 = 1.0 - b1 - b2
        u = b0 * p[12] + b1 * p[14] + b2 * p[16]
        v = b0 * p[13] + b1 * p[15] + b2 * p[17]
        normal = (p[9], p[10], p[11])
        if p[18] == 0.0 and p[19] == 0.0 and p[20] == 0.0:
            return normal, normal, u, v  # flat shading
        shading_normal = smooth_normal(p[18:21], p[21:24], p[24:27], b1, b2, normal, direction)
        return normal, shading_normal, u, v

    if kind == SHAPE_CUBE:
        _, axis = cube_intersect(origin, direction, p[0:3], p[3:6], T_MIN, np.inf)
        hit_coordinate = origin[axis] + t * direction[axis]
        is_max_face = hit_coordinate > 0.5 * (p[axis] + p[3 + axis])
        side = 1.0 if is_max_face else -1.0
        normal = (
            side if axis == 0 else 0.0,
            side if axis == 1 else 0.0,
            side if axis == 2 else 0.0,
        )
        u, v = cube_uv(point_at(origin, direction, t), p[0:3], p[3:6], axis, side)
        return normal, normal, u, v

    _, nx, ny, nz, u, v = cylinder_intersect(
        origin, direction, p[0:3], p[3:6], p[6:9], p[9:12], p[12], p[13], p[14], T_MIN, np.inf
    )
    normal = (nx, ny, nz)
    return normal, normal, u, v


# ---------------------------------------------------------------------------
# Shading
# ---------------------------------------------------------------------------


@njit(cache=True)
def texture_value(scene: SceneData, texture: int, u: float, v: float, point: Vector) -> Vector:
    """Evaluate a texture, following nested checkers down to a color."""
    while scene.texture_kind[texture] == TEXTURE_CHECKER:
        scale = scene.texture_scale[texture]
        sines = (
            math.sin(scale * point[0]) * math.sin(scale * point[1]) * math.sin(scale * point[2])
        )
        texture = scene.texture_info[texture, 1 if sines < 0.0 else 0]

    if scene.texture_kind[texture] == TEXTURE_SOLID:
        color = scene.texture_color[texture]
        return (color[0], color[1], color[2])

    info = scene.texture_info[texture]
    offset, width, height = info[0], info[1], info[2]
    col = min(int(max(0.0, min(u, 1.0)) * width), width - 1)
    row = min(int((1.0 - max(0.0, min(v, 1.0))) * height), height - 1)
    texel = scene.texels[offset + row * width + col]
    return (float(texel[0]), float(texel[1]), float(texel[2]))


@njit(cache=True)
def random_in_unit_sphere() -> Vector:
    """Sample a point inside the unit sphere by rejection."""
    while True:
        x = np.random.uniform(-1.0, 1.0)
        y = np.random.uniform(-1.0, 1.0)
        z = np.random.uniform(-1.0, 1.0)
        if x * x + y * y + z * z < 1.0:
            return (x, y, z)


@njit(cache=True)
def scatter_diffuse(normal: Vector) -> Vector:
    """Choose a cosine-distributed direction around the normal."""
    direction = add_scaled(normal, unit(random_in_unit_sphere()), 1.0)
    if max(abs(direction[0]), abs(direction[1]), abs(direction[2])) < EPSILON:
        return normal
    return direction


@njit(cache=True)
def scatter_dielectric(
    direction: Vector,
    normal: Vector,
    geometric_normal: Vector,
    is_front_face: bool,
    index_of_refraction: float,
) -> Vector:
    """Reflect or refract a ray at a glass surface (Snell + Schlick)."""
    ratio = 1.0 / index_of_refraction if is_front_face else index_of_refraction
    unit_direction = unit(direction)
    cos_theta = min(-dot(unit_direction, normal), 1.0)
    sin_theta = math.sqrt(1.0 - cos_theta * cos_theta)
    if ratio * sin_theta > 1.0 or schlick_reflectance(cos_theta, ratio) > np.random.random():
        return keep_on_side(mirror(unit_direction, normal), geometric_normal, 1.0)

    x, y, z = add_scaled(unit_direction, normal, cos_theta)
    perpendicular = (ratio * x, ratio * y, ratio * z)
    parallel = -math.sqrt(abs(1.0 - dot(perpendicular, perpendicular)))
    refracted = add_scaled(perpendicular, normal, parallel)
    return keep_on_side(refracted, geometric_normal, -1.0)


@njit(cache=True)
def sample_light_direction(scene: SceneData, shape: int, origin: Vector) -> Vector:
    """Choose a random direction from a point toward a light."""
    kind = scene.shape_kind[shape]
    p = scene.shape_params[shape]
    r1, r2 = np.random.random(), np.random.random()
    if kind == SHAPE_SPHERE:
        return sphere_sample_direction(origin, p[0:3], p[3], r1, r2)
    if kind == SHAPE_TRIANGLE:
        return triangle_sample_direction(origin, p[0:3], p[3:6], p[6:9], r1, r2)
    return cube_sample_direction(origin, p[0:3], p[3:6], r1, r2, np.random.random())


@njit(cache=True)
def light_direction_pdf(
    scene: SceneData, shape: int, t: float, normal: Vector, origin: Vector, direction: Vector
) -> float:
    """Return the density of choosing a light and a direction that hits it."""
    kind = scene.shape_kind[shape]
    p = scene.shape_params[shape]
    if kind == SHAPE_SPHERE:
        pdf = sphere_direction_pdf(origin, p[0:3], p[3])
    elif kind == SHAPE_TRIANGLE:
        pdf = area_pdf(direction, t, normal, triangle_area(p[0:3], p[3:6], p[6:9]))
    else:
        pdf = area_pdf(direction, t, normal, cube_visible_area(origin, p[0:3], p[3:6]))
    return pdf / len(scene.light_shapes)


@njit(cache=True)
def direct_light(
    scene: SceneData, point: Vector, normal: Vector, geometric_normal: Vector, stack: np.ndarray
) -> Vector:
    """Estimate the light reaching a white diffuse surface from one random light."""
    black = (0.0, 0.0, 0.0)
    light = scene.light_shapes[int(np.random.random() * len(scene.light_shapes))]
    direction = sample_light_direction(scene, light, point)
    scatter_pdf = diffuse_pdf(direction, normal, geometric_normal)
    if scatter_pdf <= 0.0:
        return black

    shape, t = closest_hit(scene, point, direction, stack)
    if shape != light:
        return black  # in shadow

    light_normal, _, u, v = surface_at(scene, light, t, point, direction)
    light_pdf = light_direction_pdf(scene, light, t, light_normal, point, direction)
    if light_pdf <= 0.0:
        return black

    texture = scene.material_texture[scene.shape_material[light]]
    emission = texture_value(scene, texture, u, v, point_at(point, direction, t))
    weight = scatter_pdf * power_heuristic(light_pdf, scatter_pdf) / light_pdf
    return (emission[0] * weight, emission[1] * weight, emission[2] * weight)


@njit(cache=True)
def trace_path(
    scene: SceneData,
    ray_origin: Vector,
    ray_direction: Vector,
    max_depth: int,
    sky_bottom: Vec3,
    sky_top: Vec3,
    stack: np.ndarray,
) -> Vector:
    """Follow one path through the scene and return its linear RGB color."""
    origin = (ray_origin[0], ray_origin[1], ray_origin[2])
    direction = (ray_direction[0], ray_direction[1], ray_direction[2])
    throughput = (1.0, 1.0, 1.0)
    radiance = (0.0, 0.0, 0.0)  # light collected so far
    # Density of the last bounce if lights were sampled there too, otherwise 0
    scatter_pdf = 0.0

    for bounce in range(max_depth):
        shape, t = closest_hit(scene, origin, direction, stack)
        if shape < 0:
            blend = 0.5 * (unit(direction)[1] + 1.0)
            sky = (
                (1.0 - blend) * sky_bottom[0] + blend * sky_top[0],
                (1.0 - blend) * sky_bottom[1] + blend * sky_top[1],
                (1.0 - blend) * sky_bottom[2] + blend * sky_top[2],
            )
            return add_scaled(radiance, multiply(throughput, sky), 1.0)

        point = point_at(origin, direction, t)
        geometric_normal, normal, u, v = surface_at(scene, shape, t, origin, direction)
        is_front_face = dot(direction, geometric_normal) < 0.0
        if not is_front_face:
            geometric_normal = (
                -geometric_normal[0],
                -geometric_normal[1],
                -geometric_normal[2],
            )
            normal = (-normal[0], -normal[1], -normal[2])

        material = scene.shape_material[shape]
        kind = scene.material_kind[material]
        if kind == MATERIAL_NONE:
            # No material: show the normal for debugging
            color = (0.5 * (normal[0] + 1.0), 0.5 * (normal[1] + 1.0), 0.5 * (normal[2] + 1.0))
            return add_scaled(radiance, multiply(throughput, color), 1.0)

        if kind == MATERIAL_DIELECTRIC:
            direction = scatter_dielectric(
                direction,
                normal,
                geometric_normal,
                is_front_face,
                scene.material_param[material],
            )
            origin = point
            scatter_pdf = 0.0
            continue

        color = texture_value(scene, scene.material_texture[material], u, v, point)
        if kind == MATERIAL_LIGHT:
            weight = 1.0
            if scatter_pdf > 0.0 and scene.shape_is_light[shape]:
                light_pdf = light_direction_pdf(
                    scene, shape, t, geometric_normal, origin, direction
                )
                weight = power_heuristic(scatter_pdf, light_pdf)
            return add_scaled(radiance, multiply(throughput, color), weight)

        throughput = multiply(throughput, color)
        scatter_pdf = 0.0
        if kind == MATERIAL_LAMBERTIAN:
            direction = keep_on_side(scatter_diffuse(normal), geometric_normal, 1.0)
            # The light counts as the next vertex, so it must fit in max_depth
            if len(scene.light_shapes) > 0 and bounce + 1 < max_depth:
                incoming = direct_light(scene, point, normal, geometric_normal, stack)
                radiance = add_scaled(radiance, multiply(throughput, incoming), 1.0)
                scatter_pdf = diffuse_pdf(direction, normal, geometric_normal)
        else:  # MATERIAL_METAL
            direction = keep_on_side(mirror(unit(direction), normal), geometric_normal, 1.0)
            fuzz = scene.material_param[material]
            if fuzz > 0.0:
                direction = add_scaled(direction, random_in_unit_sphere(), fuzz)
            if dot(direction, geometric_normal) <= 0.0:
                break  # absorbed

        origin = point

    return radiance


# ---------------------------------------------------------------------------
# Render loop
# ---------------------------------------------------------------------------


@njit(cache=True)
def primary_ray(
    camera: CameraData, viewport_u: float, viewport_v: float
) -> tuple[Vector, Vector]:
    """Generate the ``(origin, direction)`` of a camera ray."""
    origin = (camera.origin[0], camera.origin[1], camera.origin[2])
    if camera.lens_radius > 0.0:
        while True:
            x = np.random.uniform(-1.0, 1.0)
            y = np.random.uniform(-1.0, 1.0)
            if x * x + y * y < 1.0:
                break
        origin = add_scaled(origin, camera.right, camera.lens_radius * x)
        origin = add_scaled(origin, camera.up, camera.lens_radius * y)
    target = add_scaled(camera.lower_left, camera.horizontal, viewport_u)
    target = add_scaled(target, camera.vertical, viewport_v)
    return origin, add_scaled(target, origin, -1.0)


@njit(cache=True)
def render_row(
    pixels: np.ndarray,
    row: int,
    seed: int,
    image_height: int,
    samples_per_pixel: int,
    max_depth: int,
    scene: SceneData,
    camera: CameraData,
    sky_bottom: Vec3,
    sky_top: Vec3,
) -> None:
    """Render one row into ``pixels``, shape (image_width, 3) and dtype uint8."""
    np.random.seed(seed)  # seeds the state of the current thread only
    stack = np.empty(STACK_SIZE, dtype=np.int64)
    image_width = len(pixels)
    for col in range(image_width):
        total = (0.0, 0.0, 0.0)
        for _ in range(samples_per_pixel):
            viewport_u = (col + np.random.random()) / image_width
            viewport_v = (image_height - 1 - row + np.random.random()) / image_height
            origin, direction = primary_ray(camera, viewport_u, viewport_v)
            color = trace_path(scene, origin, direction, max_depth, sky_bottom, sky_top, stack)
            total = add_scaled(total, color, 1.0)
        for channel in range(3):
            value = linear_to_srgb_value(total[channel] / samples_per_pixel)
            pixels[col, channel] = int(value * 255.999)


@njit(cache=True, parallel=True)
def render_rows(
    image: np.ndarray,
    row_start: int,
    row_end: int,
    row_seeds: np.ndarray,
    samples_per_pixel: int,
    max_depth: int,
    scene: SceneData,
    camera: CameraData,
    sky_bottom: Vec3,
    sky_top: Vec3,
) -> None:
    """Render rows ``[row_start, row_end)`` of ``image`` in parallel threads."""
    for row in prange(row_start, row_end):
        render_row(
            image[row],
            row,
            row_seeds[row],
            len(image),
            samples_per_pixel,
            max_depth,
            scene,
            camera,
            sky_bottom,
            sky_top,
        )


def render_compiled(
    camera: Camera,
    world: Hittable,
    image_width: int,
    image_height: int,
    samples_per_pixel: int,
    max_depth: int,
    rng: np.random.Generator,
    threads: int | None = None,
    light_sampling: bool = True,
) -> np.ndarray:
    """Render a scene with the compiled path tracer.

    Parameters
    ----------
    camera : Camera
        The camera to render from.
    world : Hittable
        Scene geometry, made of built-in types only.
    image_width : int
        Output image width in pixels.
    image_height : int
        Output image height in pixels.
    samples_per_pixel : int
        Number of anti-aliasing samples per pixel.
    max_depth : int
        Maximum ray bounce depth.
    rng : np.random.Generator
        Source of the per-row seeds; the image does not depend on ``threads``.
    threads : int | None
        Number of threads, capped to what Numba allows. None uses all of them.
    light_sampling : bool
        Whether to sample lights directly at diffuse bounces.

    Returns
    -------
    np.ndarray
        Image array with shape (image_height, image_width, 3) and dtype uint8.

    Raises
    ------
    TypeError
        If the scene or camera uses custom types.
    """
    if type(camera) is not Camera:
        raise TypeError(
            f"{type(camera).__name__!r} is not supported by the compiled backend; "
            "use backend='python' for custom types"
        )

    scene = compile_scene(world, light_sampling=light_sampling)
    camera_data = CameraData(
        origin=camera._origin.astype(np.float64),
        lower_left=camera._viewport_lower_left,
        horizontal=camera._horizontal_span,
        vertical=camera._vertical_span,
        right=camera._basis_right,
        up=camera._basis_up,
        lens_radius=float(camera._lens_radius),
    )
    base_seed = int(rng.integers(0, 2**63))
    row_seeds = np.random.SeedSequence(base_seed).generate_state(image_height)
    image = np.zeros((image_height, image_width, 3), dtype=np.uint8)

    max_threads = numba.config.NUMBA_NUM_THREADS
    thread_count = max_threads if threads is None else max(1, min(threads, max_threads))
    batch_size = thread_count * ROWS_PER_THREAD

    previous_threads = numba.get_num_threads()
    numba.set_num_threads(thread_count)
    try:
        with (
            numba.parallel_chunksize(1),  # hand out single rows: their cost varies a lot
            tqdm(total=image_height, desc="Rendering", unit="row") as progress,
        ):
            for row_start in range(0, image_height, batch_size):
                row_end = min(row_start + batch_size, image_height)
                render_rows(
                    image,
                    row_start,
                    row_end,
                    row_seeds,
                    samples_per_pixel,
                    max_depth,
                    scene,
                    camera_data,
                    SKY_SETTINGS.color_bottom,
                    SKY_SETTINGS.color_top,
                )
                progress.update(row_end - row_start)
    finally:
        numba.set_num_threads(previous_threads)

    return image
