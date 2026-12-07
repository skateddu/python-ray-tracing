"""Fully compiled path tracer: the whole render loop runs in native code.

The kernels in ``raytracer.jit.kernels`` speed up single math operations, but
every call still crosses the Python/native boundary. Here the complete path
(BVH traversal, shading, bounces) is one ``@njit`` call tree working on the
arrays built by ``raytracer.jit.scene``, parallelized over rows with ``prange``.
The physics mirrors ``renderer.ray_color`` and ``materials``; recursion becomes
a loop that multiplies the attenuations along the path.

Numba's disk cache only tracks changes to the file defining a function. After
editing ``kernels.py``, clear ``__pycache__`` so this module is recompiled too.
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
    cube_intersect,
    cylinder_intersect,
    dot,
    linear_to_srgb_value,
    normalize,
    plane_intersect_t,
    reflect,
    refract,
    schlick_reflectance,
    sphere_intersect_t,
    triangle_intersect,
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
# Geometry
# ---------------------------------------------------------------------------


@njit(cache=True)
def intersect_shape(
    scene: SceneData, shape: int, origin: Vec3, direction: Vec3, t_max: float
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
def closest_hit(scene: SceneData, origin: Vec3, direction: Vec3) -> tuple[int, float]:
    """Find the closest shape along a ray.

    Returns
    -------
    tuple[int, float]
        ``(shape, t)``, with ``shape == -1`` if nothing was hit.
    """
    closest_shape = -1
    closest_t = np.inf

    if scene.bounded_count > 0:
        stack = np.empty(STACK_SIZE, dtype=np.int64)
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
    scene: SceneData, shape: int, t: float, origin: Vec3, direction: Vec3
) -> tuple[Vec3, float, float]:
    """Compute outward normal and texture coordinates of a hit.

    Returns
    -------
    tuple[Vec3, float, float]
        ``(outward_normal, u, v)``.
    """
    kind = scene.shape_kind[shape]
    p = scene.shape_params[shape]

    if kind == SHAPE_SPHERE:
        normal = (origin + t * direction - p[0:3]) / p[3]
        theta = math.acos(max(-1.0, min(1.0, -normal[1])))
        phi = math.atan2(-normal[2], normal[0]) + math.pi
        return normal, phi / (2.0 * math.pi), theta / math.pi

    if kind == SHAPE_PLANE:
        return p[3:6].copy(), 0.0, 0.0

    if kind == SHAPE_TRIANGLE:
        _, b1, b2 = triangle_intersect(origin, direction, p[0:3], p[3:6], p[6:9], T_MIN, np.inf)
        b0 = 1.0 - b1 - b2
        u = b0 * p[12] + b1 * p[14] + b2 * p[16]
        v = b0 * p[13] + b1 * p[15] + b2 * p[17]
        return p[9:12].copy(), u, v

    normal = np.zeros(3)
    if kind == SHAPE_CUBE:
        _, axis = cube_intersect(origin, direction, p[0:3], p[3:6], T_MIN, np.inf)
        hit_coordinate = origin[axis] + t * direction[axis]
        is_max_face = hit_coordinate > 0.5 * (p[axis] + p[3 + axis])
        normal[axis] = 1.0 if is_max_face else -1.0
        return normal, 0.0, 0.0

    _, nx, ny, nz, u, v = cylinder_intersect(
        origin, direction, p[0:3], p[3:6], p[6:9], p[9:12], p[12], p[13], p[14], T_MIN, np.inf
    )
    normal[0], normal[1], normal[2] = nx, ny, nz
    return normal, u, v


# ---------------------------------------------------------------------------
# Shading
# ---------------------------------------------------------------------------


@njit(cache=True)
def texture_value(scene: SceneData, texture: int, u: float, v: float, point: Vec3) -> Vec3:
    """Evaluate a texture, following nested checkers down to a color."""
    while scene.texture_kind[texture] == TEXTURE_CHECKER:
        scale = scene.texture_scale[texture]
        sines = (
            math.sin(scale * point[0]) * math.sin(scale * point[1]) * math.sin(scale * point[2])
        )
        texture = scene.texture_info[texture, 1 if sines < 0.0 else 0]

    if scene.texture_kind[texture] == TEXTURE_SOLID:
        return scene.texture_color[texture].copy()

    info = scene.texture_info[texture]
    offset, width, height = info[0], info[1], info[2]
    col = int(max(0.0, min(u, 1.0)) * (width - 1))
    row = int((1.0 - max(0.0, min(v, 1.0))) * (height - 1))
    return scene.texels[offset + row * width + col].astype(np.float64)


@njit(cache=True)
def random_in_unit_sphere() -> Vec3:
    """Sample a point inside the unit sphere by rejection."""
    point = np.empty(3)
    while True:
        for i in range(3):
            point[i] = np.random.uniform(-1.0, 1.0)
        if dot(point, point) < 1.0:
            return point


@njit(cache=True)
def scatter_dielectric(
    direction: Vec3, normal: Vec3, is_front_face: bool, index_of_refraction: float
) -> Vec3:
    """Reflect or refract a ray at a glass surface (Snell + Schlick)."""
    ratio = 1.0 / index_of_refraction if is_front_face else index_of_refraction
    unit_direction = normalize(direction)
    cos_theta = min(-dot(unit_direction, normal), 1.0)
    sin_theta = math.sqrt(1.0 - cos_theta * cos_theta)
    if ratio * sin_theta > 1.0 or schlick_reflectance(cos_theta, ratio) > np.random.random():
        return reflect(unit_direction, normal)
    return refract(unit_direction, normal, ratio)


@njit(cache=True)
def trace_path(
    scene: SceneData,
    origin: Vec3,
    direction: Vec3,
    max_depth: int,
    sky_bottom: Vec3,
    sky_top: Vec3,
) -> Vec3:
    """Follow one path through the scene and return its linear RGB color."""
    throughput = np.ones(3)

    for _ in range(max_depth):
        shape, t = closest_hit(scene, origin, direction)
        if shape < 0:
            blend = 0.5 * (normalize(direction)[1] + 1.0)
            return throughput * ((1.0 - blend) * sky_bottom + blend * sky_top)

        point = origin + t * direction
        normal, u, v = surface_at(scene, shape, t, origin, direction)
        is_front_face = dot(direction, normal) < 0.0
        if not is_front_face:
            normal = -normal

        material = scene.shape_material[shape]
        kind = scene.material_kind[material]
        if kind == MATERIAL_NONE:
            # No material: show the normal for debugging
            return throughput * (0.5 * (normal + 1.0))

        if kind == MATERIAL_DIELECTRIC:
            direction = scatter_dielectric(
                direction, normal, is_front_face, scene.material_param[material]
            )
            origin = point
            continue

        color = texture_value(scene, scene.material_texture[material], u, v, point)
        if kind == MATERIAL_LIGHT:
            return throughput * color

        if kind == MATERIAL_LAMBERTIAN:
            direction = normal + normalize(random_in_unit_sphere())
            if np.abs(direction).max() < EPSILON:
                direction = normal
        else:  # MATERIAL_METAL
            direction = reflect(normalize(direction), normal)
            fuzz = scene.material_param[material]
            if fuzz > 0.0:
                direction = direction + fuzz * random_in_unit_sphere()
            if dot(direction, normal) <= 0.0:
                break  # absorbed

        throughput = throughput * color
        origin = point

    return np.zeros(3)


# ---------------------------------------------------------------------------
# Render loop
# ---------------------------------------------------------------------------


@njit(cache=True)
def primary_ray(camera: CameraData, viewport_u: float, viewport_v: float) -> tuple[Vec3, Vec3]:
    """Generate the ``(origin, direction)`` of a camera ray."""
    origin = camera.origin.copy()
    if camera.lens_radius > 0.0:
        while True:
            x = np.random.uniform(-1.0, 1.0)
            y = np.random.uniform(-1.0, 1.0)
            if x * x + y * y < 1.0:
                break
        origin = origin + camera.lens_radius * (x * camera.right + y * camera.up)
    target = camera.lower_left + viewport_u * camera.horizontal + viewport_v * camera.vertical
    return origin, target - origin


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
    image_width = len(pixels)
    for col in range(image_width):
        total = np.zeros(3)
        for _ in range(samples_per_pixel):
            viewport_u = (col + np.random.random()) / image_width
            viewport_v = (image_height - 1 - row + np.random.random()) / image_height
            origin, direction = primary_ray(camera, viewport_u, viewport_v)
            total += trace_path(scene, origin, direction, max_depth, sky_bottom, sky_top)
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

    scene = compile_scene(world)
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
