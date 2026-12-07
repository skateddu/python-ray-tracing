"""Main render loop: ray generation, recursive shading, and image assembly."""

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import logging
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from typing import Literal, get_args

import numpy as np
from tqdm import tqdm

from raytracer.base import Hittable, Material
from raytracer.camera import Camera
from raytracer.color import to_rgb8, to_srgb
from raytracer.config import COLOR_BLACK, RENDER_SETTINGS, SKY_SETTINGS
from raytracer.hit import HitRecord
from raytracer.lights import LightSampler
from raytracer.ray import Ray
from raytracer.sampling import power_heuristic
from raytracer.vec3 import Vec3, normalize, vec3

logger = logging.getLogger(name=__name__)

Backend = Literal["python", "compiled"]


def _direct_light(
    record: HitRecord,
    material: Material,
    world: Hittable,
    lights: LightSampler,
    rng: np.random.Generator,
) -> Vec3:
    """Estimate the light reaching a surface directly from one random light.

    Parameters
    ----------
    record : HitRecord
        Surface point being lit.
    material : Material
        Material of the surface, with an evaluable ``scattering_pdf``.
    world : Hittable
        Scene geometry, which may cast shadows.
    lights : LightSampler
        Lights of the scene.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    Vec3
        Incoming light, to be multiplied by the surface attenuation.
    """
    light, direction = lights.sample(origin=record.point, rng=rng)
    if not direction.any():
        return COLOR_BLACK
    scatter_pdf = material.scattering_pdf(record=record, direction=direction)
    if not scatter_pdf:
        return COLOR_BLACK

    shadow_ray = Ray(origin=record.point, direction=direction)
    light_record = world.hit(ray=shadow_ray, t_min=RENDER_SETTINGS.ray_t_min, t_max=float("inf"))
    if light_record is None or light_record.shape is not light:
        return COLOR_BLACK  # in shadow

    light_pdf = lights.pdf(ray=shadow_ray, record=light_record)
    if light_pdf <= 0.0:
        return COLOR_BLACK
    emission = light_record.material.emitted(
        u=light_record.u, v=light_record.v, point=light_record.point
    )
    return emission * (scatter_pdf * power_heuristic(light_pdf, scatter_pdf) / light_pdf)


def ray_color(
    ray: Ray,
    world: Hittable,
    remaining_depth: int,
    rng: np.random.Generator | None = None,
    lights: LightSampler | None = None,
    scatter_pdf: float | None = None,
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
    lights : LightSampler | None
        Lights to sample directly at diffuse bounces, or None to rely only on
        rays hitting them by chance. The expected color is the same.
    scatter_pdf : float | None
        Density with which the previous bounce chose this ray, if lights were
        sampled there too. Hitting a light then counts only in part, because
        the direct sample already accounts for the rest.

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
            incoming_light = COLOR_BLACK
            next_scatter_pdf = None
            # The light counts as the next hit, so it must fit in the remaining depth
            if lights is not None and lights.lights and remaining_depth > 1:
                next_scatter_pdf = material.scattering_pdf(
                    record=hit_record, direction=scattered_ray.direction
                )
                if next_scatter_pdf is not None:
                    if rng is None:
                        rng = np.random.default_rng()
                    incoming_light = _direct_light(
                        record=hit_record, material=material, world=world, lights=lights, rng=rng
                    )
            recursive_color = ray_color(
                ray=scattered_ray,
                world=world,
                remaining_depth=remaining_depth - 1,
                rng=rng,
                lights=lights,
                scatter_pdf=next_scatter_pdf,
            )
            return attenuation * (incoming_light + recursive_color)
        # No scatter: return emission (light source or absorbed ray)
        emission = material.emitted(u=hit_record.u, v=hit_record.v, point=hit_record.point)
        if lights is not None and scatter_pdf:
            light_pdf = lights.pdf(ray=ray, record=hit_record)
            emission = emission * power_heuristic(scatter_pdf, light_pdf)
        return emission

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
    lights: LightSampler | None = None,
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
    lights : LightSampler | None
        Lights to sample directly, if any.

    Returns
    -------
    tuple[int, int, int]
        RGB8 color (red, green, blue) for the pixel.
    """
    accumulated_color = vec3(x=0.0, y=0.0, z=0.0)

    for _ in range(samples_per_pixel):
        viewport_u = (col + rng.random()) / image_width
        viewport_v = (image_height - 1 - row + rng.random()) / image_height
        sample_ray = camera.get_ray(viewport_u, viewport_v, rng)
        accumulated_color += ray_color(
            ray=sample_ray,
            world=world,
            remaining_depth=max_depth,
            rng=rng,
            lights=lights,
        )

    averaged_color = accumulated_color / samples_per_pixel
    srgb_color = to_srgb(linear_color=averaged_color)
    red, green, blue = to_rgb8(color=srgb_color)
    return red, green, blue


def _render_row(
    row: int,
    seed: np.random.SeedSequence,
    camera: Camera,
    world: Hittable,
    image_width: int,
    image_height: int,
    samples_per_pixel: int,
    max_depth: int,
    lights: LightSampler | None = None,
) -> np.ndarray:
    """Render a single image row with its own random stream.

    Parameters
    ----------
    row : int
        Row index to render.
    seed : np.random.SeedSequence
        Seed sequence for this row's random generator, statistically
        independent from every other row's seed.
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
    lights : LightSampler | None
        Lights to sample directly, if any.

    Returns
    -------
    np.ndarray
        Row pixels with shape (image_width, 3) and dtype uint8.
    """
    rng = np.random.default_rng(seed)
    pixels = np.zeros((image_width, 3), dtype=np.uint8)
    for col in range(image_width):
        pixels[col] = _sample_pixel(
            row=row,
            col=col,
            image_width=image_width,
            image_height=image_height,
            samples_per_pixel=samples_per_pixel,
            camera=camera,
            world=world,
            max_depth=max_depth,
            rng=rng,
            lights=lights,
        )
    return pixels


# Row renderer bound to the current scene, set once in each worker process
_worker_render_row: Callable[..., np.ndarray] | None = None


def _init_worker(scene_path: Path) -> None:
    """Load the scene-bound row renderer once per worker.

    The scene goes through a file because large ``initargs`` make process
    startup sequential with the "spawn" method: the parent blocks writing
    them until each child has booted and read them.
    """
    global _worker_render_row
    _worker_render_row = pickle.loads(scene_path.read_bytes())


def _render_row_in_worker(row: int, seed: np.random.SeedSequence) -> tuple[int, np.ndarray]:
    """Render one row in a worker process and return it with its index."""
    assert _worker_render_row is not None
    return row, _worker_render_row(row=row, seed=seed)


def render(
    camera: Camera,
    world: Hittable,
    image_width: int,
    image_height: int,
    samples_per_pixel: int = 10,
    max_depth: int = 50,
    rng: np.random.Generator | None = None,
    workers: int | None = None,
    backend: Backend = "python",
    light_sampling: bool = True,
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
    workers : int | None
        Degree of parallelism. With the "python" backend, the number of worker
        processes: 1 (default) renders sequentially in the current process,
        larger values distribute rows dynamically via ``ProcessPoolExecutor``.
        With the "compiled" backend, the number of threads (default: all
        cores). Each row has its own random stream derived from ``rng``, so
        the same seed gives the same image for any number of workers.
    backend : Backend
        "python" (default) traces rays through the scene objects. "compiled"
        converts the scene to arrays and runs the whole loop in native code:
        much faster, but limited to the built-in shapes, materials and
        textures. The two use different random streams, so their images
        match only up to sampling noise.
    light_sampling : bool
        Aim rays at the lights at each diffuse bounce (default), instead of
        waiting to hit them by chance. It reduces noise without changing the
        expected image, and has no effect on scenes without emissive spheres,
        cubes or triangles.

    Returns
    -------
    np.ndarray
        Image array with shape (image_height, image_width, 3) and dtype uint8.
    """
    if backend not in get_args(Backend):
        raise ValueError(f"Unknown backend {backend!r}, expected one of {get_args(Backend)}")
    if rng is None:
        rng = np.random.default_rng()

    if backend == "compiled":
        # Imported on demand: the python backend should not pay for loading Numba
        from raytracer.jit.path_tracer import render_compiled

        logger.info(
            "Rendering %dx%d, %d spp, max depth %d, compiled backend",
            image_width,
            image_height,
            samples_per_pixel,
            max_depth,
        )
        return render_compiled(
            camera=camera,
            world=world,
            image_width=image_width,
            image_height=image_height,
            samples_per_pixel=samples_per_pixel,
            max_depth=max_depth,
            rng=rng,
            threads=workers,
            light_sampling=light_sampling,
        )

    if workers is None:
        workers = 1
    image = np.zeros((image_height, image_width, 3), dtype=np.uint8)

    logger.info(
        "Rendering %dx%d, %d spp, max depth %d, %d worker(s)",
        image_width,
        image_height,
        samples_per_pixel,
        max_depth,
        workers,
    )

    # One random stream per row: the image depends on the seed, not on `workers`
    base_seed = int(rng.integers(0, 2**63))
    row_seeds = np.random.SeedSequence(base_seed).spawn(image_height)
    render_row = partial(
        _render_row,
        camera=camera,
        world=world,
        image_width=image_width,
        image_height=image_height,
        samples_per_pixel=samples_per_pixel,
        max_depth=max_depth,
        lights=LightSampler(world) if light_sampling else None,
    )

    with tqdm(total=image_height, desc="Rendering", unit="row") as progress:
        if workers <= 1:
            for row, seed in enumerate(row_seeds):
                image[row] = render_row(row=row, seed=seed)
                progress.update(1)
            return image

        with TemporaryDirectory(prefix="raytracer-") as temp_dir:
            scene_path = Path(temp_dir) / "scene.pkl"
            scene_path.write_bytes(pickle.dumps(render_row))

            with ProcessPoolExecutor(
                max_workers=min(workers, image_height),
                initializer=_init_worker,
                initargs=(scene_path,),
            ) as executor:
                futures = [
                    executor.submit(_render_row_in_worker, row=row, seed=seed)
                    for row, seed in enumerate(row_seeds)
                ]
                for future in as_completed(futures):
                    row, pixels = future.result()
                    image[row] = pixels
                    progress.update(1)

    return image
