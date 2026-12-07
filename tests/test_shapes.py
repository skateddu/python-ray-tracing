"""Tests for geometric shapes and hit detection."""

import numpy as np
import pytest

from raytracer.hit import HittableList
from raytracer.ray import Ray
from raytracer.shapes.cube import Cube
from raytracer.shapes.cylinder import Cylinder
from raytracer.shapes.plane import Plane
from raytracer.shapes.sphere import Sphere
from raytracer.shapes.triangle import Triangle
from raytracer.vec3 import length, normalize, vec3


class TestSphereHit:
    def test_ray_hits_sphere_front(self) -> None:
        sphere = Sphere(center=vec3(0, 0, -1), radius=0.5)
        ray = Ray(origin=vec3(0, 0, 0), direction=vec3(0, 0, -1))
        record = sphere.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.t == pytest.approx(0.5)
        np.testing.assert_array_almost_equal(record.point, [0, 0, -0.5])

    def test_ray_hits_sphere_normal_points_outward(self) -> None:
        sphere = Sphere(center=vec3(0, 0, -1), radius=0.5)
        ray = Ray(origin=vec3(0, 0, 0), direction=vec3(0, 0, -1))
        record = sphere.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.is_front_face is True
        np.testing.assert_array_almost_equal(record.normal, [0, 0, 1])

    def test_ray_misses_sphere(self) -> None:
        sphere = Sphere(center=vec3(0, 0, -1), radius=0.5)
        ray = Ray(origin=vec3(0, 0, 0), direction=vec3(0, 1, 0))
        record = sphere.hit(ray, 0.001, float("inf"))
        assert record is None

    def test_ray_inside_sphere_hits_far_side(self) -> None:
        sphere = Sphere(center=vec3(0, 0, 0), radius=1.0)
        ray = Ray(origin=vec3(0, 0, 0), direction=vec3(0, 0, -1))
        record = sphere.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.t == pytest.approx(1.0)
        assert record.is_front_face is False

    def test_sphere_behind_ray_is_missed(self) -> None:
        sphere = Sphere(center=vec3(0, 0, 1), radius=0.5)
        ray = Ray(origin=vec3(0, 0, 0), direction=vec3(0, 0, -1))
        record = sphere.hit(ray, 0.001, float("inf"))
        assert record is None

    def test_hit_outside_t_range_returns_none(self) -> None:
        sphere = Sphere(center=vec3(0, 0, -1), radius=0.5)
        ray = Ray(origin=vec3(0, 0, 0), direction=vec3(0, 0, -1))
        record = sphere.hit(ray, 0.001, 0.3)
        assert record is None

    def test_sphere_stores_material(self) -> None:
        sentinel_material = object()
        sphere = Sphere(center=vec3(0, 0, -1), radius=0.5, material=sentinel_material)
        ray = Ray(origin=vec3(0, 0, 0), direction=vec3(0, 0, -1))
        record = sphere.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.material is sentinel_material

    def test_sphere_normal_is_unit_length(self) -> None:
        sphere = Sphere(center=vec3(1, 2, 3), radius=2.0)
        ray = Ray(origin=vec3(1, 2, 10), direction=vec3(0, 0, -1))
        record = sphere.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert length(record.normal) == pytest.approx(1.0)


class TestPlaneHit:
    def test_ray_hits_horizontal_plane(self) -> None:
        plane = Plane(point=vec3(0, 0, 0), normal=vec3(0, 1, 0))
        ray = Ray(origin=vec3(0, 1, 0), direction=vec3(0, -1, 0))
        record = plane.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.t == pytest.approx(1.0)
        np.testing.assert_array_almost_equal(record.point, [0, 0, 0])

    def test_ray_parallel_to_plane_misses(self) -> None:
        plane = Plane(point=vec3(0, 0, 0), normal=vec3(0, 1, 0))
        ray = Ray(origin=vec3(0, 1, 0), direction=vec3(1, 0, 0))
        assert plane.hit(ray, 0.001, float("inf")) is None

    def test_ray_away_from_plane_misses(self) -> None:
        plane = Plane(point=vec3(0, 0, 0), normal=vec3(0, 1, 0))
        ray = Ray(origin=vec3(0, 1, 0), direction=vec3(0, 1, 0))
        assert plane.hit(ray, 0.001, float("inf")) is None

    def test_plane_normal_faces_against_ray(self) -> None:
        plane = Plane(point=vec3(0, 0, 0), normal=vec3(0, 1, 0))
        ray = Ray(origin=vec3(0, 1, 0), direction=vec3(0, -1, 0))
        record = plane.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.is_front_face is True
        np.testing.assert_array_almost_equal(record.normal, [0, 1, 0])

    def test_plane_hit_from_behind(self) -> None:
        plane = Plane(point=vec3(0, 0, 0), normal=vec3(0, 1, 0))
        ray = Ray(origin=vec3(0, -1, 0), direction=vec3(0, 1, 0))
        record = plane.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.is_front_face is False

    def test_plane_stores_material(self) -> None:
        sentinel = object()
        plane = Plane(point=vec3(0, 0, 0), normal=vec3(0, 1, 0), material=sentinel)
        ray = Ray(origin=vec3(0, 1, 0), direction=vec3(0, -1, 0))
        record = plane.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.material is sentinel


class TestTriangleHit:
    def test_ray_hits_triangle_center(self) -> None:
        triangle = Triangle(
            v0=vec3(-1, 0, 0), v1=vec3(1, 0, 0), v2=vec3(0, 1, 0)
        )
        ray = Ray(origin=vec3(0, 0.3, 1), direction=vec3(0, 0, -1))
        record = triangle.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.t == pytest.approx(1.0)

    def test_ray_misses_triangle(self) -> None:
        triangle = Triangle(
            v0=vec3(-1, 0, 0), v1=vec3(1, 0, 0), v2=vec3(0, 1, 0)
        )
        ray = Ray(origin=vec3(5, 5, 1), direction=vec3(0, 0, -1))
        assert triangle.hit(ray, 0.001, float("inf")) is None

    def test_ray_parallel_to_triangle_misses(self) -> None:
        triangle = Triangle(
            v0=vec3(-1, 0, 0), v1=vec3(1, 0, 0), v2=vec3(0, 1, 0)
        )
        ray = Ray(origin=vec3(0, 0, 0), direction=vec3(1, 0, 0))
        assert triangle.hit(ray, 0.001, float("inf")) is None

    def test_triangle_normal_is_unit_length(self) -> None:
        triangle = Triangle(
            v0=vec3(-1, 0, 0), v1=vec3(1, 0, 0), v2=vec3(0, 1, 0)
        )
        ray = Ray(origin=vec3(0, 0.3, 1), direction=vec3(0, 0, -1))
        record = triangle.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert length(record.normal) == pytest.approx(1.0)

    def test_triangle_stores_material(self) -> None:
        sentinel = object()
        triangle = Triangle(
            v0=vec3(-1, 0, 0), v1=vec3(1, 0, 0), v2=vec3(0, 1, 0),
            material=sentinel,
        )
        ray = Ray(origin=vec3(0, 0.3, 1), direction=vec3(0, 0, -1))
        record = triangle.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.material is sentinel

    def test_hit_outside_t_range_returns_none(self) -> None:
        triangle = Triangle(
            v0=vec3(-1, 0, 0), v1=vec3(1, 0, 0), v2=vec3(0, 1, 0)
        )
        ray = Ray(origin=vec3(0, 0.3, 1), direction=vec3(0, 0, -1))
        assert triangle.hit(ray, 0.001, 0.5) is None


class TestCubeHit:
    def test_ray_hits_cube_front_face(self) -> None:
        cube = Cube(minimum=vec3(-1, -1, -1), maximum=vec3(1, 1, 1))
        ray = Ray(origin=vec3(0, 0, 5), direction=vec3(0, 0, -1))
        record = cube.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.t == pytest.approx(4.0)
        np.testing.assert_array_almost_equal(record.point, [0, 0, 1])

    def test_ray_hits_cube_side_face(self) -> None:
        cube = Cube(minimum=vec3(-1, -1, -1), maximum=vec3(1, 1, 1))
        ray = Ray(origin=vec3(5, 0, 0), direction=vec3(-1, 0, 0))
        record = cube.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.t == pytest.approx(4.0)
        np.testing.assert_array_almost_equal(record.normal, [1, 0, 0])

    def test_ray_misses_cube(self) -> None:
        cube = Cube(minimum=vec3(-1, -1, -1), maximum=vec3(1, 1, 1))
        ray = Ray(origin=vec3(0, 5, 0), direction=vec3(1, 0, 0))
        assert cube.hit(ray, 0.001, float("inf")) is None

    def test_ray_inside_cube_hits_exit(self) -> None:
        cube = Cube(minimum=vec3(-1, -1, -1), maximum=vec3(1, 1, 1))
        ray = Ray(origin=vec3(0, 0, 0), direction=vec3(0, 0, -1))
        record = cube.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.t == pytest.approx(1.0)

    def test_cube_stores_material(self) -> None:
        sentinel = object()
        cube = Cube(
            minimum=vec3(-1, -1, -1), maximum=vec3(1, 1, 1), material=sentinel
        )
        ray = Ray(origin=vec3(0, 0, 5), direction=vec3(0, 0, -1))
        record = cube.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.material is sentinel

    def test_hit_outside_t_range_returns_none(self) -> None:
        cube = Cube(minimum=vec3(-1, -1, -1), maximum=vec3(1, 1, 1))
        ray = Ray(origin=vec3(0, 0, 5), direction=vec3(0, 0, -1))
        assert cube.hit(ray, 0.001, 2.0) is None

    def test_diagonal_ray_hits_cube(self) -> None:
        cube = Cube(minimum=vec3(-1, -1, -1), maximum=vec3(1, 1, 1))
        direction = normalize(vec3(-1, -1, -1))
        ray = Ray(origin=vec3(5, 5, 5), direction=direction)
        record = cube.hit(ray, 0.001, float("inf"))
        assert record is not None


class TestCubeHitFromInside:
    @pytest.mark.parametrize("axis", [0, 1, 2])
    @pytest.mark.parametrize("sign", [-1.0, 1.0])
    def test_exit_hit_is_back_face(self, axis: int, sign: float) -> None:
        cube = Cube(minimum=vec3(1, 1, 1), maximum=vec3(3, 3, 3))
        direction = vec3(0, 0, 0)
        direction[axis] = sign
        record = cube.hit(Ray(origin=vec3(2, 2, 2), direction=direction), 0.001, float("inf"))
        assert record is not None
        assert record.t == pytest.approx(1.0)
        assert record.is_front_face is False
        # The stored normal always opposes the incoming ray
        np.testing.assert_array_almost_equal(record.normal, -direction)

    @pytest.mark.parametrize("axis", [0, 1, 2])
    @pytest.mark.parametrize("sign", [-1.0, 1.0])
    def test_entry_hit_is_front_face(self, axis: int, sign: float) -> None:
        cube = Cube(minimum=vec3(1, 1, 1), maximum=vec3(3, 3, 3))
        direction = vec3(0, 0, 0)
        direction[axis] = sign
        origin = vec3(2, 2, 2) - 5.0 * direction
        record = cube.hit(Ray(origin=origin, direction=direction), 0.001, float("inf"))
        assert record is not None
        assert record.is_front_face is True
        np.testing.assert_array_almost_equal(record.normal, -direction)


class TestCylinderHit:
    def test_ray_hits_lateral_surface(self) -> None:
        cyl = Cylinder(center=vec3(0, 0, 0), axis=vec3(0, 1, 0), radius=1.0, height=2.0)
        ray = Ray(origin=vec3(5, 0, 0), direction=vec3(-1, 0, 0))
        record = cyl.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.t == pytest.approx(4.0)
        np.testing.assert_array_almost_equal(record.point, [1, 0, 0])

    def test_ray_hits_top_cap(self) -> None:
        cyl = Cylinder(center=vec3(0, 0, 0), axis=vec3(0, 1, 0), radius=1.0, height=2.0)
        ray = Ray(origin=vec3(0, 5, 0), direction=vec3(0, -1, 0))
        record = cyl.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.t == pytest.approx(4.0)
        np.testing.assert_array_almost_equal(record.normal, [0, 1, 0])

    def test_ray_hits_bottom_cap(self) -> None:
        cyl = Cylinder(center=vec3(0, 0, 0), axis=vec3(0, 1, 0), radius=1.0, height=2.0)
        ray = Ray(origin=vec3(0, -5, 0), direction=vec3(0, 1, 0))
        record = cyl.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.t == pytest.approx(4.0)
        np.testing.assert_array_almost_equal(record.normal, [0, -1, 0])

    def test_ray_misses_cylinder(self) -> None:
        cyl = Cylinder(center=vec3(0, 0, 0), axis=vec3(0, 1, 0), radius=1.0, height=2.0)
        ray = Ray(origin=vec3(5, 0, 0), direction=vec3(0, 1, 0))
        assert cyl.hit(ray, 0.001, float("inf")) is None

    def test_ray_misses_above_cylinder(self) -> None:
        cyl = Cylinder(center=vec3(0, 0, 0), axis=vec3(0, 1, 0), radius=1.0, height=2.0)
        ray = Ray(origin=vec3(5, 3, 0), direction=vec3(-1, 0, 0))
        assert cyl.hit(ray, 0.001, float("inf")) is None

    def test_ray_parallel_to_axis_outside(self) -> None:
        cyl = Cylinder(center=vec3(0, 0, 0), axis=vec3(0, 1, 0), radius=1.0, height=2.0)
        ray = Ray(origin=vec3(2, -5, 0), direction=vec3(0, 1, 0))
        assert cyl.hit(ray, 0.001, float("inf")) is None

    def test_ray_inside_cylinder_hits_lateral(self) -> None:
        cyl = Cylinder(center=vec3(0, 0, 0), axis=vec3(0, 1, 0), radius=1.0, height=2.0)
        ray = Ray(origin=vec3(0, 0, 0), direction=vec3(1, 0, 0))
        record = cyl.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.t == pytest.approx(1.0)
        assert record.is_front_face is False

    def test_hit_outside_t_range_returns_none(self) -> None:
        cyl = Cylinder(center=vec3(0, 0, 0), axis=vec3(0, 1, 0), radius=1.0, height=2.0)
        ray = Ray(origin=vec3(5, 0, 0), direction=vec3(-1, 0, 0))
        assert cyl.hit(ray, 0.001, 2.0) is None

    def test_cylinder_stores_material(self) -> None:
        sentinel = object()
        cyl = Cylinder(
            center=vec3(0, 0, 0), axis=vec3(0, 1, 0),
            radius=1.0, height=2.0, material=sentinel,
        )
        ray = Ray(origin=vec3(5, 0, 0), direction=vec3(-1, 0, 0))
        record = cyl.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.material is sentinel

    def test_lateral_normal_is_unit_length(self) -> None:
        cyl = Cylinder(center=vec3(1, 2, 3), axis=vec3(0, 1, 0), radius=0.5, height=3.0)
        ray = Ray(origin=vec3(5, 2, 3), direction=vec3(-1, 0, 0))
        record = cyl.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert length(record.normal) == pytest.approx(1.0)

    def test_tilted_axis_lateral_hit(self) -> None:
        axis = normalize(vec3(1, 1, 0))
        cyl = Cylinder(center=vec3(0, 0, 0), axis=axis, radius=1.0, height=4.0)
        ray = Ray(origin=vec3(0, 0, 5), direction=vec3(0, 0, -1))
        record = cyl.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert length(record.normal) == pytest.approx(1.0)

    def test_bounding_box_encloses_cylinder(self) -> None:
        cyl = Cylinder(center=vec3(0, 0, 0), axis=vec3(0, 1, 0), radius=1.0, height=2.0)
        aabb = cyl.bounding_box()
        assert aabb is not None
        np.testing.assert_array_almost_equal(aabb.minimum, [-1, -1, -1])
        np.testing.assert_array_almost_equal(aabb.maximum, [1, 1, 1])


class TestHittableList:
    def test_empty_list_returns_none(self) -> None:
        world = HittableList()
        ray = Ray(origin=vec3(0, 0, 0), direction=vec3(0, 0, -1))
        assert world.hit(ray, 0.001, float("inf")) is None

    def test_finds_closest_hit(self) -> None:
        near_sphere = Sphere(center=vec3(0, 0, -1), radius=0.5)
        far_sphere = Sphere(center=vec3(0, 0, -3), radius=0.5)
        world = HittableList([near_sphere, far_sphere])
        ray = Ray(origin=vec3(0, 0, 0), direction=vec3(0, 0, -1))
        record = world.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.t == pytest.approx(0.5)

    def test_finds_closest_regardless_of_order(self) -> None:
        near_sphere = Sphere(center=vec3(0, 0, -1), radius=0.5)
        far_sphere = Sphere(center=vec3(0, 0, -3), radius=0.5)
        world = HittableList([far_sphere, near_sphere])
        ray = Ray(origin=vec3(0, 0, 0), direction=vec3(0, 0, -1))
        record = world.hit(ray, 0.001, float("inf"))
        assert record is not None
        assert record.t == pytest.approx(0.5)

    def test_add_appends_object(self) -> None:
        world = HittableList()
        sphere = Sphere(center=vec3(0, 0, -1), radius=0.5)
        world.add(sphere)
        assert len(world.objects) == 1

    def test_all_misses_returns_none(self) -> None:
        s1 = Sphere(center=vec3(10, 0, 0), radius=0.5)
        s2 = Sphere(center=vec3(-10, 0, 0), radius=0.5)
        world = HittableList([s1, s2])
        ray = Ray(origin=vec3(0, 0, 0), direction=vec3(0, 0, -1))
        assert world.hit(ray, 0.001, float("inf")) is None
