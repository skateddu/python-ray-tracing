"""Tests for BVH acceleration structure and AABB."""

import pytest

from raytracer.base import AABB
from raytracer.bvh import BVHNode
from raytracer.hit import HittableList
from raytracer.ray import Ray
from raytracer.shapes.cube import Cube
from raytracer.shapes.plane import Plane
from raytracer.shapes.sphere import Sphere
from raytracer.vec3 import vec3


class TestAABB:
    def test_ray_hits_box(self) -> None:
        box = AABB(minimum=vec3(-1, -1, -1), maximum=vec3(1, 1, 1))
        ray = Ray(origin=vec3(0, 0, 5), direction=vec3(0, 0, -1))
        assert box.hit(ray, 0.001, float("inf")) is True

    def test_ray_misses_box(self) -> None:
        box = AABB(minimum=vec3(-1, -1, -1), maximum=vec3(1, 1, 1))
        ray = Ray(origin=vec3(5, 5, 5), direction=vec3(0, 0, -1))
        assert box.hit(ray, 0.001, float("inf")) is False

    def test_surrounding_box(self) -> None:
        box_a = AABB(minimum=vec3(-1, -1, -1), maximum=vec3(0, 0, 0))
        box_b = AABB(minimum=vec3(0, 0, 0), maximum=vec3(2, 3, 4))
        combined = AABB.surrounding_box(box_a=box_a, box_b=box_b)
        assert combined.minimum[0] == pytest.approx(-1.0)
        assert combined.maximum[1] == pytest.approx(3.0)
        assert combined.maximum[2] == pytest.approx(4.0)

    def test_ray_parallel_to_slab_inside(self) -> None:
        box = AABB(minimum=vec3(-1, -1, -1), maximum=vec3(1, 1, 1))
        ray = Ray(origin=vec3(0, 0, 0), direction=vec3(1, 0, 0))
        assert box.hit(ray, 0.001, float("inf")) is True

    def test_ray_parallel_to_slab_outside(self) -> None:
        box = AABB(minimum=vec3(-1, -1, -1), maximum=vec3(1, 1, 1))
        ray = Ray(origin=vec3(0, 5, 0), direction=vec3(1, 0, 0))
        assert box.hit(ray, 0.001, float("inf")) is False


class TestBVHNode:
    def test_bvh_finds_closest_hit(self) -> None:
        near = Sphere(center=vec3(0, 0, -1), radius=0.5)
        far = Sphere(center=vec3(0, 0, -5), radius=0.5)
        bvh = BVHNode(objects=[far, near])
        ray = Ray(origin=vec3(0, 0, 0), direction=vec3(0, 0, -1))
        record = bvh.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.t == pytest.approx(0.5)

    def test_bvh_miss_returns_none(self) -> None:
        s = Sphere(center=vec3(0, 0, -5), radius=0.5)
        bvh = BVHNode(objects=[s])
        ray = Ray(origin=vec3(0, 0, 0), direction=vec3(0, 1, 0))
        assert bvh.hit(ray, 0.001, float("inf")) is None

    def test_bvh_many_spheres(self) -> None:
        spheres = [
            Sphere(center=vec3(x=i * 2.0, y=0, z=-5), radius=0.5)
            for i in range(20)
        ]
        bvh = BVHNode(objects=spheres)
        # Hit the first sphere
        ray = Ray(origin=vec3(0, 0, 0), direction=vec3(0, 0, -1))
        record = bvh.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.t == pytest.approx(4.5)

    def test_bvh_handles_unbounded_objects(self) -> None:
        plane = Plane(point=vec3(0, -1, 0), normal=vec3(0, 1, 0))
        sphere = Sphere(center=vec3(0, 0, -2), radius=0.5)
        bvh = BVHNode(objects=[plane, sphere])
        # Ray going down should hit the plane
        ray = Ray(origin=vec3(0, 0, 0), direction=vec3(0, -1, 0))
        record = bvh.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.t == pytest.approx(1.0)

    def test_bvh_mixed_bounded_unbounded(self) -> None:
        plane = Plane(point=vec3(0, -1, 0), normal=vec3(0, 1, 0))
        sphere = Sphere(center=vec3(0, 0, -2), radius=0.5)
        bvh = BVHNode(objects=[plane, sphere])
        # Ray toward sphere should hit sphere (closer than plane)
        ray = Ray(origin=vec3(0, 0, 0), direction=vec3(0, 0, -1))
        record = bvh.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.t == pytest.approx(1.5)

    def test_bvh_with_cubes(self) -> None:
        c1 = Cube(minimum=vec3(-1, -1, -3), maximum=vec3(0, 0, -2))
        c2 = Cube(minimum=vec3(1, -1, -3), maximum=vec3(2, 0, -2))
        bvh = BVHNode(objects=[c1, c2])
        ray = Ray(origin=vec3(-0.5, -0.5, 0), direction=vec3(0, 0, -1))
        record = bvh.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.t == pytest.approx(2.0)

    def test_bvh_has_bounding_box(self) -> None:
        s1 = Sphere(center=vec3(-2, 0, 0), radius=1.0)
        s2 = Sphere(center=vec3(2, 0, 0), radius=1.0)
        bvh = BVHNode(objects=[s1, s2])
        box = bvh.bounding_box()
        assert box is not None
        assert box.minimum[0] == pytest.approx(-3.0)
        assert box.maximum[0] == pytest.approx(3.0)

    def test_bvh_only_unbounded_returns_none_box(self) -> None:
        p1 = Plane(point=vec3(0, 0, 0), normal=vec3(0, 1, 0))
        p2 = Plane(point=vec3(0, 5, 0), normal=vec3(0, -1, 0))
        bvh = BVHNode(objects=[p1, p2])
        assert bvh.bounding_box() is None

    @pytest.mark.parametrize("container", [HittableList, BVHNode])
    def test_nested_container_with_plane_is_not_culled(self, container) -> None:
        plane = Plane(point=vec3(0, -1, 0), normal=vec3(0, 1, 0))
        nested = container([plane, Sphere(center=vec3(0, 0, -5), radius=0.5)])
        assert nested.bounding_box() is None

        bvh = BVHNode(objects=[nested, Sphere(center=vec3(9, 0, -5), radius=0.5)])
        ray = Ray(origin=vec3(0, 0, 0), direction=vec3(0, -1, 0))
        record = bvh.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.t == pytest.approx(1.0)
