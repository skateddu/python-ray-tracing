"""Camera with configurable FOV, aspect ratio, position, and depth of field."""

import math

import numpy as np

from raytracer.ray import Ray
from raytracer.vec3 import Vec3, cross, normalize, random_in_unit_disk, vec3


class Camera:
    """Perspective camera for generating rays through a virtual viewport.

    Uses a thin-lens model for depth of field simulation.

    Parameters
    ----------
    lookfrom : Vec3
        Camera position in world space.
    lookat : Vec3
        Point the camera is aimed at.
    vup : Vec3
        World-space up direction (typically [0, 1, 0]).
    vertical_fov : float
        Vertical field of view in degrees.
    aspect_ratio : float
        Width / height ratio.
    aperture : float
        Lens diameter (0 = no DOF blur).
    focus_distance : float
        Distance from camera to the focus plane.
    """

    def __init__(
        self,
        lookfrom: Vec3,
        lookat: Vec3,
        vup: Vec3,
        vertical_fov: float,
        aspect_ratio: float,
        aperture: float = 0.0,
        focus_distance: float = 1.0,
    ) -> None:
        """Initialize camera geometry from position, orientation, and optics parameters."""
        self._aspect_ratio = aspect_ratio
        fov_radians = math.radians(vertical_fov)
        viewport_height = 2.0 * math.tan(fov_radians / 2.0)
        viewport_width = aspect_ratio * viewport_height

        # Camera basis vectors: w=back, u=right, v=up
        self._basis_back = normalize(v=lookfrom - lookat)
        self._basis_right = normalize(v=cross(a=vup, b=self._basis_back))
        self._basis_up = cross(a=self._basis_back, b=self._basis_right)

        self._origin = lookfrom
        self._horizontal_span = focus_distance * viewport_width * self._basis_right
        self._vertical_span = focus_distance * viewport_height * self._basis_up
        self._viewport_lower_left = (
            self._origin
            - self._horizontal_span / 2.0
            - self._vertical_span / 2.0
            - focus_distance * self._basis_back
        )
        self._lens_radius = aperture / 2.0

    @property
    def aspect_ratio(self) -> float:
        """Width / height ratio of the viewport."""
        return self._aspect_ratio

    def get_ray(
        self, viewport_u: float, viewport_v: float, rng: np.random.Generator | None = None
    ) -> Ray:
        """Generate a ray from the camera through viewport coordinates.

        Parameters
        ----------
        viewport_u : float
            Horizontal viewport coordinate in [0, 1].
        viewport_v : float
            Vertical viewport coordinate in [0, 1].
        rng : np.random.Generator | None
            Random generator for depth-of-field lens jitter.

        Returns
        -------
        Ray
            Ray from camera origin (with DOF offset) through the viewport point.
        """
        if self._lens_radius > 0.0:
            random_disk_point = self._lens_radius * random_in_unit_disk(rng=rng)
            lens_offset = (
                self._basis_right * random_disk_point[0]
                + self._basis_up * random_disk_point[1]
            )
        else:
            lens_offset = vec3(x=0.0, y=0.0, z=0.0)

        direction = (
            self._viewport_lower_left
            + viewport_u * self._horizontal_span
            + viewport_v * self._vertical_span
            - self._origin
            - lens_offset
        )
        return Ray(origin=self._origin + lens_offset, direction=direction)
