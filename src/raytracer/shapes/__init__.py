"""Geometric shapes for ray intersection testing."""

from raytracer.shapes.cube import Cube
from raytracer.shapes.cylinder import Cylinder
from raytracer.shapes.mesh import TriangleMesh
from raytracer.shapes.plane import Plane
from raytracer.shapes.sphere import Sphere
from raytracer.shapes.triangle import Triangle

__all__ = ["Cube", "Cylinder", "Plane", "Sphere", "Triangle", "TriangleMesh"]
