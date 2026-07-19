"""Three spheres showcasing Lambertian, Metal, and Dielectric materials."""

from raytracer.camera import Camera
from raytracer.hit import HittableList
from raytracer.materials import Dielectric, Lambertian, Metal
from raytracer.shapes.sphere import Sphere
from raytracer.textures import CheckerTexture
from raytracer.vec3 import vec3


def build_scene() -> tuple[Camera, HittableList]:
    """Build a scene with three material-demo spheres on a checker ground.

    Returns
    -------
    tuple[Camera, HittableList]
        Camera and world geometry.
    """
    checker = CheckerTexture(
        even=vec3(x=0.2, y=0.3, z=0.1),
        odd=vec3(x=0.9, y=0.9, z=0.9),
        scale=10.0,
    )
    ground = Lambertian(albedo=checker)
    diffuse = Lambertian(albedo=vec3(x=0.1, y=0.2, z=0.5))
    glass = Dielectric(index_of_refraction=1.5)
    metal = Metal(albedo=vec3(x=0.8, y=0.6, z=0.2), fuzz=0.0)

    world = HittableList()
    world.add(Sphere(center=vec3(x=0, y=-100.5, z=-1), radius=100.0, material=ground))
    world.add(Sphere(center=vec3(x=0, y=0, z=-1.2), radius=0.5, material=diffuse))
    world.add(Sphere(center=vec3(x=-1, y=0, z=-1), radius=0.5, material=glass))
    world.add(Sphere(center=vec3(x=-1, y=0, z=-1), radius=-0.45, material=glass))
    world.add(Sphere(center=vec3(x=1, y=0, z=-1), radius=0.5, material=metal))

    camera = Camera(
        lookfrom=vec3(x=-2, y=2, z=1),
        lookat=vec3(x=0, y=0, z=-1),
        vup=vec3(x=0, y=1, z=0),
        vertical_fov=20.0,
        aspect_ratio=16.0 / 9.0,
    )

    return camera, world
