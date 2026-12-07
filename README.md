# Python Ray Tracing

![Python](https://img.shields.io/badge/python-≥3.10-blue?logo=python&logoColor=white)
![License](https://img.shields.io/github/license/skateddu/python-ray-tracing)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
![GitHub last commit](https://img.shields.io/github/last-commit/skateddu/python-ray-tracing)

Educational ray tracer written in Python + NumPy + Numba, inspired by the NVIDIA article ["Writing Ray Tracing Applications in Python Using Numba for PyOptix"](https://developer.nvidia.com/blog/writing-ray-tracing-apps-in-python-using-numba-for-pyoptix/) and Peter Shirley's [_Ray Tracing in One Weekend_](https://raytracing.github.io/books/RayTracingInOneWeekend.html).

![Example render](assets/demo.png)

## Features

- **Shapes**: sphere, infinite plane, triangle (Moller-Trumbore), axis-aligned cube (slab method), finite cylinder (quadratic + disk caps), triangle mesh (OBJ loader with smooth shading from vertex normals)
- **Textures**: solid color, 3D checker pattern, image texture (UV-mapped on every shape, tiled on planes with `Plane(..., tile_size=...)`)
- **Materials**: Lambertian (diffuse), Metal (specular + fuzz), Dielectric (glass with Snell + Schlick), DiffuseLight (emissive) — accept `Vec3` or `Texture`
- **Camera**: configurable FOV, aspect ratio, look-at, depth of field (thin-lens model)
- **Rendering**: recursive path tracing with emission, multi-sample antialiasing, sky gradient background
- **Light sampling**: next event estimation with multiple importance sampling for emissive spheres, cubes and triangles
- **Acceleration**: Bounding Volume Hierarchy (BVH) with longest-axis split
- **Numba JIT**: `@njit` kernels for vec3 math, intersections, and color conversion (1.4-2x speedup)
- **Compiled backend**: the whole path tracer in native multi-threaded code (hundreds of times faster)
- **Output**: PNG (Pillow) and PPM formats
- **CLI**: render any scene from the command line, with JSON logging option

## Project Structure

```
python-ray-tracing/
├── src/raytracer/
│   ├── vec3.py              # Vec3 operations on NumPy arrays
│   ├── ray.py               # Ray(origin, direction) dataclass
│   ├── camera.py            # Camera with FOV, DOF, look-at, aspect_ratio
│   ├── config.py            # Centralized settings (dataclasses)
│   ├── aabb.py              # AABB bounding box (slab test)
│   ├── base.py              # ABCs: Hittable, Material
│   ├── hit.py               # HitRecord (+ factory), HittableList
│   ├── materials.py         # Lambertian, Metal, Dielectric
│   ├── renderer.py          # Recursive ray_color + render loop
│   ├── lights.py            # LightSampler: finds and samples the lights of a scene
│   ├── shading.py           # Interpolated normals, shared with the @njit kernels
│   ├── sampling.py          # Light sampling math, shared with the @njit kernels
│   ├── bvh.py               # Bounding Volume Hierarchy
│   ├── color.py             # Gamma correction, sRGB conversion
│   ├── utils.py             # PNG/PPM output
│   ├── logger.py            # Centralized logging + JSONFormatter
│   ├── textures.py          # SolidColor, CheckerTexture, ImageTexture
│   ├── uv.py                # Cube and plane UVs, shared with the @njit kernels
│   ├── cli.py               # CLI entry point (argparse)
│   ├── __main__.py          # `python -m raytracer` entry point
│   ├── shapes/
│   │   ├── __init__.py      # Re-exports all shapes
│   │   ├── sphere.py        # Ray-sphere intersection
│   │   ├── plane.py         # Infinite plane
│   │   ├── triangle.py      # Moller-Trumbore (single-pass t+uv)
│   │   ├── cube.py          # Axis-aligned box (slab method)
│   │   ├── cylinder.py      # Finite cylinder (quadratic + disk caps)
│   │   └── mesh.py          # OBJ loader + TriangleMesh with BVH
│   └── jit/
│       ├── __init__.py      # NUMBA_ACTIVE flag + select() dispatcher
│       ├── kernels.py       # @njit kernels
│       ├── scene.py         # Scene objects -> flat arrays (compiled backend)
│       └── path_tracer.py   # Fully compiled render loop (compiled backend)
├── src/scenes/              # Demo scene builders
│   ├── shape_gallery.py     # All primitives: sphere, cylinder, cube, tetrahedron, plane
│   ├── three_spheres.py     # Diffuse, metal, glass on checker ground
│   ├── cornell_box.py       # Cornell box with two cubes + ceiling light panel
│   ├── random_spheres.py    # 400+ spheres (RTIOW finale)
│   └── mesh_gallery.py      # OBJ mesh: flat, smooth and metal
├── tests/                   # Unit tests (pytest)
├── notebooks/               # Interactive tutorial
├── assets/                  # Static resources (README images)
├── pyproject.toml
└── LICENSE                  # MIT
```

## Dependencies

| Package | Description | Link |
|---------|-------------|------|
| [NumPy](https://numpy.org/) | N-dimensional arrays for Vec3 math and image buffers | [Docs](https://numpy.org/doc/stable/) |
| [Numba](https://numba.pydata.org/) | JIT compiler — `@njit` kernels for hot-path acceleration | [Docs](https://numba.readthedocs.io/) |
| [Pillow](https://python-pillow.org/) | PNG image output and texture loading | [Docs](https://pillow.readthedocs.io/) |
| [tqdm](https://tqdm.github.io/) | Progress bar for the render loop | [GitHub](https://github.com/tqdm/tqdm) |

To run the notebook use `uv sync --extra notebook` (adds [ipykernel](https://ipykernel.readthedocs.io/) and [Matplotlib](https://matplotlib.org/)).

## Installation

Requires Python >= 3.10 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/skateddu/python-ray-tracing.git
cd python-ray-tracing
uv sync
```

## Quick Start

### CLI

`uv sync` installs a `raytracer` console command; `python -m raytracer` works identically.

```bash
# List available scenes
uv run raytracer list-scenes

# Render a scene
uv run raytracer render --scene three_spheres

# Use the readable Python render loop instead of the compiled one (much slower)
uv run raytracer render --scene three_spheres --backend python

# Python render loop with Numba kernels (1.4-2x faster)
uv run raytracer --numba render --scene three_spheres --backend python

# JSON log output
uv run raytracer --json-log render --scene shape_gallery

# Full options
uv run raytracer render \
    --scene random_spheres \
    --width 800 \
    --spp 100 \
    --depth 50 \
    --output data/my_render.png
```

### CLI Options

| Option       | Default              | Description                        |
|--------------|----------------------|------------------------------------|
| `--scene`    | `three_spheres`      | Scene name (use `list-scenes`)     |
| `--width`    | `480`                | Image width in pixels              |
| `--spp`      | `25`                 | Samples per pixel (antialiasing)   |
| `--depth`    | `15`                 | Max ray bounce depth               |
| `--output`   | `data/<scene>.png`   | Output file path (`.ppm` writes PPM, otherwise PNG) |
| `--no-bvh`   | BVH enabled          | Disable BVH acceleration (requires `--backend python`) |
| `--numba`    | disabled             | Numba kernels for `--backend python` (before `render`) |
| `--backend`  | `compiled`           | `compiled` (native code) or `python` (scene objects) |
| `--workers`  | all cores / `1`      | Threads (`compiled`) or worker processes (`python`) |
| `--seed`     | random               | Random seed for reproducible renders |
| `--no-light-sampling` | enabled     | Find lights only by chance (noisier) |
| `--json-log` | plain text            | Structured JSON log output         |

### Python API

```python
from raytracer.bvh import BVHNode
from raytracer.utils import save_png
from raytracer.renderer import render
from scenes import SCENE_REGISTRY

# Build a scene
camera, world = SCENE_REGISTRY["three_spheres"]()
world = BVHNode(objects=world.objects)

# Render
image = render(camera=camera, world=world, image_width=480, image_height=270, samples_per_pixel=25)
save_png(image_array=image, path="data/my_render.png")
```

## Available Scenes

| Scene           | Description                                              |
|-----------------|----------------------------------------------------------|
| `shape_gallery` | All primitives: sphere, cylinder, cube, tetrahedron, plane |
| `three_spheres` | Three material types on checker ground: diffuse, metal, glass |
| `cornell_box`   | Cornell box with colored walls, ceiling light panel, and two cubes (try `--spp 500`) |
| `random_spheres`| 400+ random spheres (RTIOW finale scene, uses DOF)      |
| `mesh_gallery`  | One OBJ mesh three times: flat faces, smooth shading, gold metal (try `--spp 200`) |

## Architecture

The ray tracer maps to the standard GPU ray tracing pipeline, implemented on CPU:

```mermaid
graph LR
    A[Camera] -->|generate rays| B[Renderer]
    B -->|traverse| C[BVH]
    C -->|intersect| D[Shapes]
    D -->|closest hit| E[Materials]
    E -->|scatter| B
    B -->|miss| F[Sky Gradient]
    B -->|max depth| G[Black]
    B -->|final color| H[sRGB + PNG]
```

| GPU Concept (OptiX)       | CPU Implementation               | Module            |
|---------------------------|----------------------------------|-------------------|
| Ray Generation Program    | Camera + render loop             | `renderer.py`     |
| Closest Hit Program       | Material scatter                 | `materials.py`    |
| Miss Program              | Sky gradient                     | `renderer.py`     |
| Acceleration Structure    | BVH with AABB                    | `bvh.py`          |
| Shader Binding Table      | Material-geometry via HitRecord  | `hit.py`          |
| Numba JIT (CPU)           | `@njit` kernels + `select()`, compiled backend | `jit/` |

## Numba Acceleration

The `--numba` flag (or `RAYTRACER_USE_NUMBA=1` environment variable) replaces hot-path functions of the `python` backend with `@njit`-compiled versions:

- **Vec3 math**: `dot`, `cross`, `normalize`, `reflect`, `refract`, `length`, `length_squared`
- **Intersection kernels**: `sphere_intersect_t`, `triangle_intersect`, `aabb_hit_check`, `plane_intersect_t`, `cube_intersect`, `cylinder_intersect`
- **Color**: `linear_to_srgb_value`, `schlick_reflectance`

The first run compiles the kernels (a few seconds of overhead). Subsequent runs use the disk cache (`cache=True`).

## Meshes

`TriangleMesh` loads Wavefront OBJ files. If the file contains vertex normals (`vn`), they are interpolated across each triangle, so curved surfaces look smooth instead of faceted. Only the shading changes: the outline keeps the shape of the actual triangles.

```python
from raytracer.materials import Metal
from raytracer.shapes import TriangleMesh
from raytracer.vec3 import vec3

metal = Metal(albedo=vec3(0.8, 0.8, 0.8))
mesh = TriangleMesh("model.obj", material=metal)
faceted = TriangleMesh("model.obj", material=metal, smooth=False)
```

Files without normals are rendered with flat faces. The `mesh_gallery` scene shows both versions side by side.

## Compiled Backend

With `--numba` only the individual math functions are compiled: recursion, BVH traversal and scene objects stay in Python, and so does most of the time. The compiled backend converts the scene to flat NumPy arrays and runs the complete loop in native code, parallelized over rows with `prange`.

It is the default on the command line. In the Python API the default is still `python`, which also accepts custom types: use `render(..., backend="compiled")`.

Render times at 8 spp and depth 15 (160x90, Cornell box 160x160) on a 24-thread Windows PC:

| Scene            | `--numba` | `compiled`, 1 thread | `compiled`, 24 threads |
|------------------|-----------|----------------------|------------------------|
| `shape_gallery`  | 2.7 s     | 0.048 s              | 0.005 s                |
| `three_spheres`  | 6.5 s     | 0.10 s               | 0.009 s                |
| `cornell_box`    | 65 s      | 1.6 s                | 0.11 s                 |
| `random_spheres` | 10.6 s    | 0.10 s               | 0.016 s                |

- The first run also compiles the code (about 7 seconds), then uses the disk cache.
- All built-in shapes, materials and textures are supported. Custom subclasses raise a `TypeError`: use the `python` backend for those.
- The two backends use different random streams, so with the same seed their images match up to sampling noise, not pixel by pixel.
- `--numba` has no effect on this backend, which is always compiled, and prints a warning.

## Light Sampling

A randomly scattered ray rarely hits a small light, which makes the image very noisy. So at each diffuse bounce the renderer also aims a ray at a random point of a random light (*next event estimation*). The two ways of reaching a light are combined with *multiple importance sampling*: each is weighted by how likely it was to find that direction, so nothing is counted twice and the expected image does not change.

Error on the Cornell box with the compiled backend (RMS on 8-bit values, against a 4000 spp render, 120x120):

| Samples per pixel | By chance only  | With light sampling |
|-------------------|-----------------|---------------------|
| 25                | 48.9 (0.08 s)   | 8.7 (0.21 s)        |
| 100               | 21.7 (0.31 s)   | 4.6 (0.74 s)        |
| 400               | 10.4 (1.30 s)   | 2.4 (3.11 s)        |

Emissive spheres, cubes, triangles and meshes are sampled. Emissive planes and cylinders still work, but are found only by chance. Scenes without lights are unaffected. Use `--no-light-sampling` or `render(..., light_sampling=False)` to compare.

## Parallel Rendering

This section describes the `python` backend; the `compiled` one uses threads, on all cores by default.

The `--workers N` flag renders image rows in parallel over `N` worker processes (`concurrent.futures.ProcessPoolExecutor`). Rows are handed out dynamically, so expensive regions don't leave other workers idle. Each row has its own statistically independent random stream, so a given `--seed` produces the same image for any number of workers. It composes with `--numba`: Numba speeds up the work done *per core*, `--workers` scales *across cores* — the two multiply.

```bash
uv run raytracer render --backend python --scene random_spheres --width 800 --spp 100 --workers 4
uv run raytracer --numba render --backend python --scene random_spheres --width 800 --spp 100 --workers 4
```

Default is `--workers 1` (sequential). Each worker process pays a fixed startup cost (new interpreter, reimporting numpy/numba/PIL), so for small or fast renders that overhead can outweigh the benefit — `--workers` is an explicit opt-in, not an automatic default.

## Testing

```bash
# Run all tests
uv run pytest

# Run a specific test file
uv run pytest tests/test_shapes.py -v

# Run tests matching a pattern
uv run pytest -k "sphere" -v
```

## References

- NVIDIA: [Writing Ray Tracing Applications in Python Using Numba for PyOptix](https://developer.nvidia.com/blog/writing-ray-tracing-apps-in-python-using-numba-for-pyoptix/)
- Peter Shirley: [Ray Tracing in One Weekend](https://raytracing.github.io/books/RayTracingInOneWeekend.html)
- Moller-Trumbore: [Fast, Minimum Storage Ray-Triangle Intersection](https://en.wikipedia.org/wiki/M%C3%B6ller%E2%80%93Trumbore_intersection_algorithm)
- Schlick: [An Inexpensive BDRF Model for Physically based Rendering](https://en.wikipedia.org/wiki/Schlick%27s_approximation)
