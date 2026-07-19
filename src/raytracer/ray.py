"""Ray primitive representing origin + direction for ray tracing."""

from dataclasses import dataclass

from raytracer.vec3 import Vec3


@dataclass
class Ray:
    """A ray defined by an origin point and a direction vector.

    Attributes
    ----------
    origin : Vec3
        Starting point of the ray.
    direction : Vec3
        Direction vector of the ray (not necessarily normalized).
    """

    origin: Vec3
    direction: Vec3

    def at(self, t: float) -> Vec3:
        """Compute the point along the ray at parameter t.

        Parameters
        ----------
        t : float
            Distance parameter along the ray.

        Returns
        -------
        Vec3
            Point at origin + t * direction.
        """
        return self.origin + t * self.direction
