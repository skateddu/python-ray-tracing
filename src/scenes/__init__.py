"""Demo scenes for the ray tracer."""

from collections.abc import Callable

from raytracer.camera import Camera
from raytracer.hit import HittableList
from scenes.cornell_box import build_scene as cornell_box
from scenes.mesh_gallery import build_scene as mesh_gallery
from scenes.random_spheres import build_scene as random_spheres
from scenes.shape_gallery import build_scene as shape_gallery
from scenes.three_spheres import build_scene as three_spheres

SceneBuilder = Callable[[], tuple[Camera, HittableList]]

SCENE_REGISTRY: dict[str, SceneBuilder] = {
    "shape_gallery": shape_gallery,
    "three_spheres": three_spheres,
    "cornell_box": cornell_box,
    "random_spheres": random_spheres,
    "mesh_gallery": mesh_gallery,
}
