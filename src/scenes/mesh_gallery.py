"""Mesh scene: the same OBJ model with flat faces, smooth shading, and as polished metal."""

import math
from pathlib import Path
import tempfile

from raytracer.camera import Camera
from raytracer.hit import HittableList
from raytracer.materials import DiffuseLight, Lambertian, Metal
from raytracer.shapes.mesh import TriangleMesh
from raytracer.shapes.plane import Plane
from raytracer.shapes.sphere import Sphere
from raytracer.textures import CheckerTexture
from raytracer.vec3 import cross, normalize, vec3

TORUS_RADIUS = 0.6
WINDING_RADIUS = 0.27
TUBE_RADIUS = 0.15
GROUND_Y = -0.84


def trefoil_knot_obj(segments: int = 48, sides: int = 8) -> str:
    """Generate a trefoil knot with vertex normals in Wavefront OBJ format.

    The knot is a tube around a closed curve that winds around a torus, twice
    along the ring and three times through the hole.

    Parameters
    ----------
    segments : int
        Number of subdivisions along the curve.
    sides : int
        Number of subdivisions around the tube.

    Returns
    -------
    str
        Contents of the OBJ file, centered on the origin and facing the z axis.
    """
    lines = ["# Trefoil knot"]
    for i in range(segments):
        t = 2.0 * math.pi * i / segments
        ring = 2.0 * t + 0.5 * math.pi  # one lobe points up, the knot stands on the others
        winding = 3.0 * t

        # The curve lies on the torus, so the torus normal is perpendicular to it
        outward = vec3(x=math.cos(ring), y=math.sin(ring), z=0.0)
        along_ring = vec3(x=-math.sin(ring), y=math.cos(ring), z=0.0)
        axis = vec3(x=0.0, y=0.0, z=1.0)
        torus_normal = math.cos(winding) * outward + math.sin(winding) * axis
        center = TORUS_RADIUS * outward + WINDING_RADIUS * torus_normal
        distance = TORUS_RADIUS + WINDING_RADIUS * math.cos(winding)
        around_winding = math.cos(winding) * axis - math.sin(winding) * outward
        tangent = 2.0 * distance * along_ring + 3.0 * WINDING_RADIUS * around_winding
        side_direction = normalize(v=cross(a=tangent, b=torus_normal))

        for j in range(sides):
            angle = 2.0 * math.pi * j / sides
            normal = math.cos(angle) * torus_normal + math.sin(angle) * side_direction
            for keyword, vector in (("v", center + TUBE_RADIUS * normal), ("vn", normal)):
                lines.append(f"{keyword} {vector[0]:.6f} {vector[1]:.6f} {vector[2]:.6f}")

    for i in range(segments):
        for j in range(sides):
            this_ring, next_ring = i * sides, (i + 1) % segments * sides
            next_j = (j + 1) % sides
            # Counterclockwise from outside; OBJ indices start at 1
            corners = (this_ring + j, this_ring + next_j, next_ring + next_j, next_ring + j)
            lines.append("f " + " ".join(f"{index + 1}//{index + 1}" for index in corners))

    return "\n".join(lines) + "\n"


def build_scene() -> tuple[Camera, HittableList]:
    """Build a scene with three copies of one mesh.

    From left to right: flat faces, smooth shading from the vertex normals in
    the file, and smooth gold metal, on a checkered ground.

    Returns
    -------
    tuple[Camera, HittableList]
        Camera and world geometry.
    """
    clay = Lambertian(albedo=vec3(x=0.6, y=0.12, z=0.08))
    gold = Metal(albedo=vec3(x=0.9, y=0.7, z=0.3), fuzz=0.02)
    checker = CheckerTexture(
        even=vec3(x=0.25, y=0.3, z=0.35),
        odd=vec3(x=0.6, y=0.6, z=0.6),
        scale=3.0,
    )

    world = HittableList()
    world.add(
        Plane(
            point=vec3(x=0, y=GROUND_Y, z=0),
            normal=vec3(x=0, y=1, z=0),
            material=Lambertian(albedo=checker),
        )
    )
    world.add(
        Sphere(
            center=vec3(x=-3, y=4, z=4),
            radius=1.0,
            material=DiffuseLight(emit_color=vec3(x=20.0, y=18.5, z=16.5)),
        )
    )

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "trefoil_knot.obj"
        path.write_text(trefoil_knot_obj())
        for x, material, smooth in ((-2.2, clay, False), (0.0, clay, True), (2.2, gold, True)):
            world.add(
                TriangleMesh(path, material=material, offset=vec3(x=x, y=0, z=0), smooth=smooth)
            )

    camera = Camera(
        lookfrom=vec3(x=0, y=2.2, z=7.2),
        lookat=vec3(x=0, y=0.0, z=0),
        vup=vec3(x=0, y=1, z=0),
        vertical_fov=30.0,
        aspect_ratio=16.0 / 9.0,
    )

    return camera, world
