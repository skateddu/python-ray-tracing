"""Main render loop: ray generation, recursive shading, and image assembly."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import logging

import numpy as np
from tqdm import tqdm

from raytracer.base import Hittable
from raytracer.camera import Camera
from raytracer.color import to_rgb8, to_srgb
from raytracer.config import COLOR_BLACK, RENDER_SETTINGS, SKY_SETTINGS
from raytracer.ray import Ray
from raytracer.vec3 import Vec3, normalize, vec3

logger = logging.getLogger(name=__name__)


def ray_color(
    ray: Ray, world: Hittable, remaining_depth: int, rng: np.random.Generator | None = None
) -> Vec3:
    """Compute the color for a single ray by tracing it into the scene.

    This function implements the three OptiX-equivalent programs:
    - Closest Hit: material scatter (delegated to materials)
    - Miss: sky gradient background

    Parameters
    ----------
    ray : Ray
        The ray to trace.
    world : Hittable
        Scene geometry.
    remaining_depth : int
        Remaining bounce depth (0 = stop recursion).
    rng : np.random.Generator | None
        Random number generator for material scattering.

    Returns
    -------
    Vec3
        Linear RGB color in [0, 1] range.
    """
    if remaining_depth <= 0:
        return COLOR_BLACK

    hit_record = world.hit(ray=ray, t_min=RENDER_SETTINGS.ray_t_min, t_max=float("inf"))

    if hit_record is not None:
        material = hit_record.material
        if material is None:
            # Hit object without material: render normal for debugging
            normal_color = 0.5 * (hit_record.normal + vec3(x=1.0, y=1.0, z=1.0))
            return normal_color

        # Material scatter: ray bounces
        scatter_result = material.scatter(ray_in=ray, record=hit_record, rng=rng)
        if scatter_result is not None:
            attenuation, scattered_ray = scatter_result
            recursive_color = ray_color(
                ray=scattered_ray,
                world=world,
                remaining_depth=remaining_depth - 1,
                rng=rng,
            )
            return attenuation * recursive_color
        # No scatter: return emission (light source or absorbed ray)
        return material.emitted(u=hit_record.u, v=hit_record.v, point=hit_record.point)

    # Miss program: sky gradient (white at horizon, blue at top)
    unit_direction = normalize(v=ray.direction)
    sky_blend_factor = 0.5 * (unit_direction[1] + 1.0)
    sky_color = (
        1.0 - sky_blend_factor
    ) * SKY_SETTINGS.color_bottom + sky_blend_factor * SKY_SETTINGS.color_top
    return sky_color


def _sample_pixel(
    row: int,
    col: int,
    image_width: int,
    image_height: int,
    samples_per_pixel: int,
    camera: Camera,
    world: Hittable,
    max_depth: int,
    rng: np.random.Generator,
) -> tuple[int, int, int]:
    """Compute the RGB8 color for a single pixel.

    Parameters
    ----------
    row : int
        Pixel row index.
    col : int
        Pixel column index.
    image_width : int
        Total image width in pixels.
    image_height : int
        Total image height in pixels.
    samples_per_pixel : int
        Number of anti-aliasing samples per pixel.
    camera : Camera
        Camera for ray generation.
    world : Hittable
        Scene geometry.
    max_depth : int
        Maximum ray bounce depth.
    rng : np.random.Generator
        Random number generator for sampling.

    Returns
    -------
    tuple[int, int, int]
        RGB8 color (red, green, blue) for the pixel.
    """
    accumulated_color = vec3(x=0.0, y=0.0, z=0.0)

    for _ in range(samples_per_pixel):
        viewport_u = (col + rng.random()) / (image_width - 1)
        viewport_v = (image_height - 1 - row + rng.random()) / (image_height - 1)
        sample_ray = camera.get_ray(viewport_u, viewport_v, rng)
        accumulated_color += ray_color(
            ray=sample_ray,
            world=world,
            remaining_depth=max_depth,
            rng=rng,
        )

    averaged_color = accumulated_color / samples_per_pixel
    srgb_color = to_srgb(linear_color=averaged_color)
    red, green, blue = to_rgb8(color=srgb_color)
    return red, green, blue


def _render_row_chunk(
    row_start: int,
    row_end: int,
    camera: Camera,
    world: Hittable,
    image_width: int,
    image_height: int,
    samples_per_pixel: int,
    max_depth: int,
    seed: np.random.SeedSequence,
) -> tuple[int, np.ndarray]:
    """Render a contiguous range of rows in a worker process.

    Parameters
    ----------
    row_start : int
        First row index (inclusive) to render.
    row_end : int
        Last row index (exclusive) to render.
    camera : Camera
        Camera for ray generation.
    world : Hittable
        Scene geometry.
    image_width : int
        Total image width in pixels.
    image_height : int
        Total image height in pixels.
    samples_per_pixel : int
        Number of anti-aliasing samples per pixel.
    max_depth : int
        Maximum ray bounce depth.
    seed : np.random.SeedSequence
        Seed sequence for this chunk's random generator, statistically
        independent from every other chunk's seed.

    Returns
    -------
    tuple[int, np.ndarray]
        ``(row_start, chunk)`` where ``chunk`` has shape
        ``(row_end - row_start, image_width, 3)`` and dtype uint8.
    """
    rng = np.random.default_rng(seed)
    chunk = np.zeros((row_end - row_start, image_width, 3), dtype=np.uint8)

    for row in range(row_start, row_end):
        for col in range(image_width):
            red, green, blue = _sample_pixel(
                row=row,
                col=col,
                image_width=image_width,
                image_height=image_height,
                samples_per_pixel=samples_per_pixel,
                camera=camera,
                world=world,
                max_depth=max_depth,
                rng=rng,
            )
            chunk[row - row_start, col] = [red, green, blue]

    return row_start, chunk


def render(
    camera: Camera,
    world: Hittable,
    image_width: int,
    image_height: int,
    samples_per_pixel: int = 10,
    max_depth: int = 50,
    rng: np.random.Generator | None = None,
    workers: int = 1,
) -> np.ndarray:
    """Render a scene to an RGB uint8 image array.

    Parameters
    ----------
    camera : Camera
        The camera to render from.
    world : Hittable
        Scene geometry.
    image_width : int
        Output image width in pixels.
    image_height : int
        Output image height in pixels.
    samples_per_pixel : int
        Number of anti-aliasing samples per pixel.
    max_depth : int
        Maximum ray bounce depth.
    rng : np.random.Generator | None
        Random number generator for sampling.
    workers : int
        Number of worker processes. 1 (default) renders sequentially in the
        current process. Values greater than 1 split the image into that
        many row chunks and render them in parallel via
        ``ProcessPoolExecutor`` — each chunk gets its own statistically
        independent random stream, derived from ``rng``.

    Returns
    -------
    np.ndarray
        Image array with shape (image_height, image_width, 3) and dtype uint8.
    """
    if rng is None:
        rng = np.random.default_rng()

    image = np.zeros((image_height, image_width, 3), dtype=np.uint8)

    logger.info(
        "Rendering %dx%d, %d spp, max depth %d, %d worker(s)",
        image_width,
        image_height,
        samples_per_pixel,
        max_depth,
        workers,
    )

    if workers <= 1:
        total_pixels = image_height * image_width
        with tqdm(total=total_pixels, desc="Rendering", unit="px") as progress:
            for row in range(image_height):
                for col in range(image_width):
                    red, green, blue = _sample_pixel(
                        row=row,
                        col=col,
                        image_width=image_width,
                        image_height=image_height,
                        samples_per_pixel=samples_per_pixel,
                        camera=camera,
                        world=world,
                        max_depth=max_depth,
                        rng=rng,
                    )
                    image[row, col] = [red, green, blue]
                    progress.update(1)

        return image

    row_chunks = [
        chunk for chunk in np.array_split(np.arange(image_height), workers) if len(chunk)
    ]
    base_seed = int(rng.integers(0, 2**63))
    child_seeds = np.random.SeedSequence(base_seed).spawn(len(row_chunks))

    with (
        tqdm(total=len(row_chunks), desc="Rendering", unit="chunk") as progress,
        ProcessPoolExecutor(max_workers=workers) as executor,
    ):
        futures = [
            executor.submit(
                _render_row_chunk,
                row_start=int(chunk[0]),
                row_end=int(chunk[-1]) + 1,
                camera=camera,
                world=world,
                image_width=image_width,
                image_height=image_height,
                samples_per_pixel=samples_per_pixel,
                max_depth=max_depth,
                seed=seed,
            )
            for chunk, seed in zip(row_chunks, child_seeds)
        ]
        for future in as_completed(futures):
            row_start, rendered_chunk = future.result()
            image[row_start : row_start + rendered_chunk.shape[0]] = rendered_chunk
            progress.update(1)

    return image
