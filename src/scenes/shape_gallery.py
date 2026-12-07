"""Gallery scene showcasing all five primitive shapes."""

from raytracer.camera import Camera
from raytracer.hit import HittableList
from raytracer.materials import Dielectric, Lambertian, Metal
from raytracer.shapes.cube import Cube
from raytracer.shapes.cylinder import Cylinder
from raytracer.shapes.plane import Plane
from raytracer.shapes.sphere import Sphere
from raytracer.shapes.triangle import Triangle
from raytracer.vec3 import vec3


def build_scene() -> tuple[Camera, HittableList]:
    """Build a scene with one instance of each geometric primitive.

    Shapes from left to right: sphere (glass), cylinder (gold metal),
    cube (red diffuse), tetrahedron (blue diffuse), all on a gray ground plane.

    Returns
    -------
    tuple[Camera, HittableList]
        Camera and world geometry.
    """
    ground = Lambertian(albedo=vec3(x=0.5, y=0.5, z=0.5))
    red = Lambertian(albedo=vec3(x=0.85, y=0.15, z=0.1))
    blue = Lambertian(albedo=vec3(x=0.1, y=0.2, z=0.7))
    glass = Dielectric(index_of_refraction=1.5)
    gold = Metal(albedo=vec3(x=0.8, y=0.6, z=0.2), fuzz=0.0)

    world = HittableList()

    # Ground plane
    world.add(Plane(
        point=vec3(x=0, y=0, z=0),
        normal=vec3(x=0, y=1, z=0),
        material=ground,
    ))

    # Sphere — glass, far left
    world.add(Sphere(
        center=vec3(x=-2.0, y=0.5, z=-1.0),
        radius=0.5,
        material=glass,
    ))

    # Cylinder — gold metal, center-left
    world.add(Cylinder(
        center=vec3(x=-0.5, y=0.5, z=-1.0),
        axis=vec3(x=0, y=1, z=0),
        radius=0.35,
        height=1.0,
        material=gold,
    ))

    # Cube — red diffuse, center-right
    world.add(Cube(
        minimum=vec3(x=0.7, y=0.0, z=-1.4),
        maximum=vec3(x=1.5, y=0.8, z=-0.6),
        material=red,
    ))

    # Tetrahedron — blue diffuse, far right (4 triangular faces)
    b0 = vec3(x=2.2, y=0.0, z=-0.5)
    b1 = vec3(x=3.2, y=0.0, z=-1.5)
    b2 = vec3(x=2.7, y=0.0, z=-0.2)
    apex = vec3(x=2.7, y=1.1, z=-0.8)

    world.add(Triangle(v0=b0, v1=b1, v2=apex, material=blue)) # back face
    world.add(Triangle(v0=b1, v1=b2, v2=apex, material=blue)) # right face
    world.add(Triangle(v0=b2, v1=b0, v2=apex, material=blue)) # left face
    world.add(Triangle(v0=b0, v1=b2, v2=b1, material=blue)) # base

    camera = Camera(
        lookfrom=vec3(x=0.5, y=2.5, z=4.0),
        lookat=vec3(x=0.5, y=0.3, z=-1.0),
        vup=vec3(x=0, y=1, z=0),
        vertical_fov=30.0,
        aspect_ratio=16.0 / 9.0,
    )

    return camera, world
