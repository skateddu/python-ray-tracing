"""Cornell box scene with colored walls, a ceiling light panel, and two cubes."""

from raytracer.camera import Camera
from raytracer.hit import HittableList
from raytracer.materials import DiffuseLight, Lambertian, Metal
from raytracer.shapes.cube import Cube
from raytracer.shapes.plane import Plane
from raytracer.vec3 import vec3


def build_scene() -> tuple[Camera, HittableList]:
    """Build a Cornell box with two inner cubes.

    Returns
    -------
    tuple[Camera, HittableList]
        Camera and world geometry.
    """
    white = Lambertian(albedo=vec3(x=0.73, y=0.73, z=0.73))
    red = Lambertian(albedo=vec3(x=0.65, y=0.05, z=0.05))
    green = Lambertian(albedo=vec3(x=0.12, y=0.45, z=0.15))
    light_material = DiffuseLight(emit_color=vec3(x=7.0, y=7.0, z=7.0))
    metal = Metal(albedo=vec3(x=0.8, y=0.8, z=0.8), fuzz=0.0)

    world = HittableList()

    # Walls
    # Back wall (z = -5)
    world.add(Plane(point=vec3(x=0, y=0, z=-5), normal=vec3(x=0, y=0, z=1), material=white))
    # Floor (y = -1)
    world.add(Plane(point=vec3(x=0, y=-1, z=0), normal=vec3(x=0, y=1, z=0), material=white))
    # Ceiling (y = 3)
    world.add(Plane(point=vec3(x=0, y=3, z=0), normal=vec3(x=0, y=-1, z=0), material=white))
    # Left wall (x = -2) — red
    world.add(Plane(point=vec3(x=-2, y=0, z=0), normal=vec3(x=1, y=0, z=0), material=red))
    # Right wall (x = 2) — green
    world.add(Plane(point=vec3(x=2, y=0, z=0), normal=vec3(x=-1, y=0, z=0), material=green))

    # Light panel just below the ceiling, centered above the cubes
    world.add(
        Cube(
            minimum=vec3(x=-1, y=2.98, z=-3.5),
            maximum=vec3(x=1, y=3, z=-1.5),
            material=light_material,
        )
    )

    # Two cubes inside the box
    world.add(
        Cube(
            minimum=vec3(x=-1.2, y=-1, z=-3.5),
            maximum=vec3(x=-0.2, y=0.5, z=-2.5),
            material=white,
        )
    )
    world.add(
        Cube(
            minimum=vec3(x=0.3, y=-1, z=-2.5),
            maximum=vec3(x=1.3, y=-0.0, z=-1.5),
            material=metal,
        )
    )

    camera = Camera(
        lookfrom=vec3(x=0, y=1, z=3),
        lookat=vec3(x=0, y=0.5, z=-3),
        vup=vec3(x=0, y=1, z=0),
        vertical_fov=50.0,
        aspect_ratio=1.0,
    )

    return camera, world
