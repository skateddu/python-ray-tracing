"""Convert an object-based scene into flat NumPy arrays for the compiled backend.

Numba cannot traverse a tree of Python objects, so shapes, materials, textures
and the BVH are stored as "structure of arrays" tables that refer to each other
by index. Only the built-in types are supported: custom subclasses could
override behavior the compiled code knows nothing about.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from raytracer.base import Hittable, Material
from raytracer.lights import collect_shapes, is_sampled_light
from raytracer.materials import Dielectric, DiffuseLight, Lambertian, Metal
from raytracer.shapes.cube import Cube
from raytracer.shapes.cylinder import Cylinder
from raytracer.shapes.plane import Plane
from raytracer.shapes.sphere import Sphere
from raytracer.shapes.triangle import Triangle
from raytracer.textures import CheckerTexture, ImageTexture, SolidColor, Texture
from raytracer.vec3 import EPSILON

SHAPE_SPHERE, SHAPE_PLANE, SHAPE_TRIANGLE, SHAPE_CUBE, SHAPE_CYLINDER = range(5)
(
    MATERIAL_NONE,
    MATERIAL_LAMBERTIAN,
    MATERIAL_METAL,
    MATERIAL_DIELECTRIC,
    MATERIAL_LIGHT,
) = range(5)
TEXTURE_SOLID, TEXTURE_CHECKER, TEXTURE_IMAGE = range(3)

SHAPE_PARAM_COUNT = 27
LEAF_SIZE = 2

# Barycentric coordinates double as UVs when a triangle has none
_BARYCENTRIC_UVS = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))


class SceneData(NamedTuple):
    """Scene tables consumed by the compiled path tracer.

    Attributes
    ----------
    shape_kind : np.ndarray
        ``SHAPE_*`` constant per shape. BVH leaves refer to contiguous ranges
        of shapes; unbounded shapes come last.
    shape_params : np.ndarray
        Geometry per shape, shape (n, SHAPE_PARAM_COUNT). Columns in use:
        sphere ``center(3) radius``;
        plane ``point(3) normal(3) u_axis(3) v_axis(3) tile_size``;
        triangle ``v0(3) v1(3) v2(3) normal(3) uv0(2) uv1(2) uv2(2) n0(3) n1(3) n2(3)``,
        where the vertex normals ``n0``, ``n1``, ``n2`` are zero for flat shading;
        cube ``min(3) max(3)``;
        cylinder ``center(3) axis(3) u_axis(3) v_axis(3) radius half_height height``.
    shape_material : np.ndarray
        Material index per shape.
    shape_is_light : np.ndarray
        True for shapes listed in ``light_shapes``.
    light_shapes : np.ndarray
        Indices of the lights to sample directly (empty disables sampling).
    bounded_count : int
        Number of shapes in the BVH; the remaining ones are tested linearly.
    node_min, node_max : np.ndarray
        Bounding box corners per BVH node, shape (m, 3). Node 0 is the root.
    node_count : np.ndarray
        Number of shapes in a leaf, 0 for interior nodes.
    node_first : np.ndarray
        First shape index of a leaf, or left child of an interior node.
    node_right : np.ndarray
        Right child of an interior node.
    node_axis : np.ndarray
        Split axis of an interior node (the left child has smaller coordinates).
    material_kind : np.ndarray
        ``MATERIAL_*`` constant per material.
    material_param : np.ndarray
        Fuzz (metal) or index of refraction (dielectric).
    material_texture : np.ndarray
        Texture index per material, -1 if it has none.
    texture_kind : np.ndarray
        ``TEXTURE_*`` constant per texture.
    texture_color : np.ndarray
        Color of solid textures, shape (k, 3).
    texture_scale : np.ndarray
        Spatial frequency of checker textures.
    texture_info : np.ndarray
        Shape (k, 3): ``(even, odd, 0)`` texture indices for checkers,
        ``(offset, width, height)`` into ``texels`` for images.
    texels : np.ndarray
        Linear RGB pixels of all images, shape (p, 3).
    """

    shape_kind: np.ndarray
    shape_params: np.ndarray
    shape_material: np.ndarray
    shape_is_light: np.ndarray
    light_shapes: np.ndarray
    bounded_count: int
    node_min: np.ndarray
    node_max: np.ndarray
    node_count: np.ndarray
    node_first: np.ndarray
    node_right: np.ndarray
    node_axis: np.ndarray
    material_kind: np.ndarray
    material_param: np.ndarray
    material_texture: np.ndarray
    texture_kind: np.ndarray
    texture_color: np.ndarray
    texture_scale: np.ndarray
    texture_info: np.ndarray
    texels: np.ndarray


def _unsupported(obj: object) -> TypeError:
    """Build the error for types the compiled code cannot represent."""
    return TypeError(
        f"{type(obj).__name__!r} is not supported by the compiled backend; "
        "use backend='python' for custom types"
    )


def _float_table(rows: list[np.ndarray], columns: int) -> np.ndarray:
    """Stack rows into a float64 table that keeps its column count when empty."""
    return np.array(rows, dtype=np.float64).reshape(-1, columns)


def _encode_shape(shape: Hittable) -> tuple[int, np.ndarray]:
    """Return the ``SHAPE_*`` constant and geometry parameters of a shape."""
    if type(shape) is Sphere:
        kind, values = SHAPE_SPHERE, (shape.center, shape.radius)
    elif type(shape) is Plane:
        kind = SHAPE_PLANE
        values = (shape.point, shape.normal, shape._u_axis, shape._v_axis, shape.tile_size)
    elif type(shape) is Triangle:
        uvs = shape.uvs if shape.uvs is not None else _BARYCENTRIC_UVS
        kind = SHAPE_TRIANGLE
        normals = shape.normals if shape.normals is not None else (np.zeros(3),) * 3
        values = (shape.v0, shape.v1, shape.v2, shape._face_normal, *uvs, *normals)
    elif type(shape) is Cube:
        kind, values = SHAPE_CUBE, (shape.minimum, shape.maximum)
    elif type(shape) is Cylinder:
        kind = SHAPE_CYLINDER
        values = (
            shape.center,
            shape.axis,
            shape._u_axis,
            shape._v_axis,
            shape.radius,
            shape._half_height,
            shape.height,
        )
    else:
        raise _unsupported(shape)

    params = np.zeros(SHAPE_PARAM_COUNT, dtype=np.float64)
    flat = np.hstack(values)
    params[: len(flat)] = flat
    return kind, params


class _BVHBuilder:
    """Build flat BVH arrays with a median split along the longest axis."""

    def __init__(self, box_min: np.ndarray, box_max: np.ndarray) -> None:
        """Build the tree over boxes with corners of shape (n, 3)."""
        self._box_min = box_min
        self._box_max = box_max
        self._centers = 0.5 * (box_min + box_max)
        self.order = np.arange(len(box_min))
        self.node_min: list[np.ndarray] = []
        self.node_max: list[np.ndarray] = []
        self.links: list[tuple[int, int, int, int]] = []  # count, first, right, axis
        if len(box_min):
            self._build(start=0, end=len(box_min))

    def _build(self, start: int, end: int) -> int:
        """Build the subtree over ``order[start:end]`` and return its node index."""
        indices = self.order[start:end]
        node_min = self._box_min[indices].min(axis=0)
        node_max = self._box_max[indices].max(axis=0)

        node = len(self.links)
        self.node_min.append(node_min)
        self.node_max.append(node_max)
        self.links.append((end - start, start, -1, 0))
        if end - start <= LEAF_SIZE:
            return node

        axis = int(np.argmax(node_max - node_min))
        sorting = np.argsort(self._centers[indices, axis], kind="stable")
        self.order[start:end] = indices[sorting]
        middle = (start + end) // 2
        left = self._build(start=start, end=middle)
        right = self._build(start=middle, end=end)
        self.links[node] = (0, left, right, axis)
        return node


class _SurfaceTables:
    """Accumulate material and texture rows, storing shared objects only once."""

    def __init__(self) -> None:
        """Start with empty tables."""
        self.materials: list[tuple[int, float, int]] = []  # kind, param, texture
        self.texture_kinds: list[int] = []
        self.texture_colors: list[np.ndarray] = []
        self.texture_scales: list[float] = []
        self.texture_infos: list[tuple[int, int, int]] = []
        self.images: list[np.ndarray] = []
        self._texel_count = 0
        self._material_index: dict[int, int] = {}
        self._texture_index: dict[int, int] = {}

    def add_material(self, material: Material | None) -> int:
        """Return the index of a material, adding it if needed."""
        key = id(material)
        if key not in self._material_index:
            row = self._encode_material(material)
            self._material_index[key] = len(self.materials)
            self.materials.append(row)
        return self._material_index[key]

    def _encode_material(self, material: Material | None) -> tuple[int, float, int]:
        """Return the ``(kind, param, texture)`` row of a material."""
        if material is None:
            return (MATERIAL_NONE, 0.0, -1)
        if type(material) is Lambertian:
            return (MATERIAL_LAMBERTIAN, 0.0, self.add_texture(material.texture))
        if type(material) is Metal:
            return (MATERIAL_METAL, material.fuzz, self.add_texture(material.texture))
        if type(material) is Dielectric:
            return (MATERIAL_DIELECTRIC, material.index_of_refraction, -1)
        if type(material) is DiffuseLight:
            return (MATERIAL_LIGHT, 0.0, self.add_texture(material.texture))
        raise _unsupported(material)

    def add_texture(self, texture: Texture) -> int:
        """Return the index of a texture, adding it (and its children) if needed."""
        key = id(texture)
        if key in self._texture_index:
            return self._texture_index[key]

        kind, color, scale, info = TEXTURE_SOLID, np.zeros(3), 0.0, (0, 0, 0)
        if type(texture) is SolidColor:
            color = texture.color
        elif type(texture) is CheckerTexture:
            kind, scale = TEXTURE_CHECKER, texture.scale
            info = (self.add_texture(texture.even), self.add_texture(texture.odd), 0)
        elif type(texture) is ImageTexture:
            kind = TEXTURE_IMAGE
            info = (self._texel_count, texture.width, texture.height)
            self.images.append(texture.image_data.reshape(-1, 3))
            self._texel_count += texture.width * texture.height
        else:
            raise _unsupported(texture)

        index = len(self.texture_kinds)
        self._texture_index[key] = index
        self.texture_kinds.append(kind)
        self.texture_colors.append(color)
        self.texture_scales.append(scale)
        self.texture_infos.append(info)
        return index


def compile_scene(world: Hittable, light_sampling: bool = True) -> SceneData:
    """Convert a scene into flat arrays, building a new BVH over its shapes.

    Parameters
    ----------
    world : Hittable
        Scene geometry: any nesting of lists, BVHs, meshes and built-in shapes.
    light_sampling : bool
        Whether to list the lights for direct sampling.

    Returns
    -------
    SceneData
        Tables for the compiled path tracer.

    Raises
    ------
    TypeError
        If the scene contains a custom shape, material or texture type.
    """
    shapes = collect_shapes(world)
    encoded = [_encode_shape(shape) for shape in shapes]

    boxes = [shape.bounding_box() for shape in shapes]
    bounded = [i for i, box in enumerate(boxes) if box is not None]
    unbounded = [i for i, box in enumerate(boxes) if box is None]
    # Padding keeps zero-thickness boxes (e.g. a flat cube) hittable
    builder = _BVHBuilder(
        box_min=_float_table([boxes[i].minimum for i in bounded], columns=3) - EPSILON,
        box_max=_float_table([boxes[i].maximum for i in bounded], columns=3) + EPSILON,
    )
    order = [bounded[i] for i in builder.order] + unbounded

    tables = _SurfaceTables()
    shape_material = [tables.add_material(shapes[i].material) for i in order]
    shape_is_light = np.array(
        [light_sampling and is_sampled_light(shapes[i]) for i in order], dtype=np.bool_
    )
    links = np.array(builder.links, dtype=np.int64).reshape(-1, 4)
    images = [np.zeros((0, 3), dtype=np.float32), *tables.images]

    return SceneData(
        shape_kind=np.array([encoded[i][0] for i in order], dtype=np.int64),
        shape_params=_float_table([encoded[i][1] for i in order], columns=SHAPE_PARAM_COUNT),
        shape_material=np.array(shape_material, dtype=np.int64),
        shape_is_light=shape_is_light,
        light_shapes=np.flatnonzero(shape_is_light).astype(np.int64),
        bounded_count=len(bounded),
        node_min=_float_table(builder.node_min, columns=3),
        node_max=_float_table(builder.node_max, columns=3),
        node_count=links[:, 0].copy(),
        node_first=links[:, 1].copy(),
        node_right=links[:, 2].copy(),
        node_axis=links[:, 3].copy(),
        material_kind=np.array([row[0] for row in tables.materials], dtype=np.int64),
        material_param=np.array([row[1] for row in tables.materials], dtype=np.float64),
        material_texture=np.array([row[2] for row in tables.materials], dtype=np.int64),
        texture_kind=np.array(tables.texture_kinds, dtype=np.int64),
        texture_color=_float_table(tables.texture_colors, columns=3),
        texture_scale=np.array(tables.texture_scales, dtype=np.float64),
        texture_info=np.array(tables.texture_infos, dtype=np.int64).reshape(-1, 3),
        texels=np.concatenate(images).astype(np.float32),
    )
