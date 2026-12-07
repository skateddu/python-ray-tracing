"""Random spheres scene in the style of Ray Tracing in One Weekend finale."""

import numpy as np

from raytracer.camera import Camera
from raytracer.hit import HittableList
from raytracer.materials import Dielectric, Lambertian, Metal
from raytracer.shapes.sphere import Sphere
from raytracer.vec3 import length, vec3


def build_scene(
    rng: np.random.Generator | None = None,
) -> tuple[Camera, HittableList]:
    """Build a scene with many random small spheres and three showcase spheres.

    Parameters
    ----------
    rng : np.random.Generator | None
        Random number generator for reproducible scene generation.

    Returns
    -------
    tuple[Camera, HittableList]
        Camera and world geometry.
    """
    if rng is None:
        rng = np.random.default_rng(seed=42)

    world = HittableList()

    # Ground
    ground = Lambertian(albedo=vec3(x=0.5, y=0.5, z=0.5))
    world.add(Sphere(center=vec3(x=0, y=-1000, z=0), radius=1000.0, material=ground))

    # Random small spheres
    for a in range(-11, 11):
        for b in range(-11, 11):
            material_choice = rng.random()
            center = vec3(
                x=a + 0.9 * rng.random(),
                y=0.2,
                z=b + 0.9 * rng.random(),
            )

            # Skip spheres too close to the three showcase spheres
            if length(v=center - vec3(x=4, y=0.2, z=0)) < 0.9:
                continue

            if material_choice < 0.8:
                # Diffuse
                albedo = vec3(
                    x=rng.random() * rng.random(),
                    y=rng.random() * rng.random(),
                    z=rng.random() * rng.random(),
                )
                material = Lambertian(albedo=albedo)
            elif material_choice < 0.95:
                # Metal
                albedo = vec3(
                    x=0.5 + 0.5 * rng.random(),
                    y=0.5 + 0.5 * rng.random(),
                    z=0.5 + 0.5 * rng.random(),
                )
                fuzz = 0.5 * rng.random()
                material = Metal(albedo=albedo, fuzz=fuzz)
            else:
                # Glass
                material = Dielectric(index_of_refraction=1.5)

            world.add(Sphere(center=center, radius=0.2, material=material))

    # Three showcase spheres
    world.add(
        Sphere(
            center=vec3(x=0, y=1, z=0),
            radius=1.0,
            material=Dielectric(index_of_refraction=1.5),
        )
    )
    world.add(
        Sphere(
            center=vec3(x=-4, y=1, z=0),
            radius=1.0,
            material=Lambertian(albedo=vec3(x=0.4, y=0.2, z=0.1)),
        )
    )
    world.add(
        Sphere(
            center=vec3(x=4, y=1, z=0),
            radius=1.0,
            material=Metal(albedo=vec3(x=0.7, y=0.6, z=0.5), fuzz=0.0),
        )
    )

    camera = Camera(
        lookfrom=vec3(x=13, y=2, z=3),
        lookat=vec3(x=0, y=0, z=0),
        vup=vec3(x=0, y=1, z=0),
        vertical_fov=20.0,
        aspect_ratio=16.0 / 9.0,
        aperture=0.1,
        focus_distance=10.0,
    )

    return camera, world
