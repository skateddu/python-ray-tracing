"""Vector3 operations on NumPy arrays for ray tracing computations."""

import numpy as np

from raytracer.jit import select

# Type alias for clarity
Vec3 = np.ndarray

EPSILON = 1e-8
"""Small threshold for floating-point near-zero comparisons."""


def vec3(x: float, y: float, z: float) -> Vec3:
    """Create a 3D vector as a NumPy float64 array.

    Parameters
    ----------
    x : float
        X component.
    y : float
        Y component.
    z : float
        Z component.

    Returns
    -------
    Vec3
        NumPy array of shape (3,) with dtype float64.
    """
    return np.array([x, y, z], dtype=np.float64)


def _length_squared_python(v: Vec3) -> float:
    """Return the squared length of a vector.

    Parameters
    ----------
    v : Vec3
        Input vector.

    Returns
    -------
    float
        Squared magnitude of the vector.
    """
    return float(np.dot(v, v))


length_squared = select("length_squared", _length_squared_python)


def _length_python(v: Vec3) -> float:
    """Return the length (magnitude) of a vector.

    Parameters
    ----------
    v : Vec3
        Input vector.

    Returns
    -------
    float
        Magnitude of the vector.
    """
    return float(np.sqrt(np.dot(v, v)))


length = select("length", _length_python)


def _normalize_python(v: Vec3) -> Vec3:
    """Return a unit vector in the same direction.

    Parameters
    ----------
    v : Vec3
        Input vector (must be non-zero).

    Returns
    -------
    Vec3
        Unit vector.
    """
    return v / np.sqrt(np.dot(v, v))


normalize = select("normalize", _normalize_python)


def _dot_python(a: Vec3, b: Vec3) -> float:
    """Compute the dot product of two vectors.

    Parameters
    ----------
    a : Vec3
        First vector.
    b : Vec3
        Second vector.

    Returns
    -------
    float
        Dot product.
    """
    return float(np.dot(a, b))


dot = select("dot", _dot_python)


def _cross_python(a: Vec3, b: Vec3) -> Vec3:
    """Compute the cross product of two vectors.

    Parameters
    ----------
    a : Vec3
        First vector.
    b : Vec3
        Second vector.

    Returns
    -------
    Vec3
        Cross product vector.
    """
    return np.cross(a, b)


cross = select("cross", _cross_python)


def _reflect_python(v: Vec3, n: Vec3) -> Vec3:
    """Reflect vector v around normal n.

    Parameters
    ----------
    v : Vec3
        Incident vector.
    n : Vec3
        Surface normal (must be unit vector).

    Returns
    -------
    Vec3
        Reflected vector.
    """
    return v - 2.0 * np.dot(a=v, b=n) * n


reflect = select("reflect", _reflect_python)


def _refract_python(uv: Vec3, n: Vec3, etai_over_etat: float) -> Vec3:
    """Refract a unit vector through a surface using Snell's law.

    Parameters
    ----------
    uv : Vec3
        Incident unit vector.
    n : Vec3
        Surface normal (must be unit vector).
    etai_over_etat : float
        Ratio of refractive indices (incident / transmitted).

    Returns
    -------
    Vec3
        Refracted vector.
    """
    cos_theta = min(float(np.dot(a=-uv, b=n)), 1.0)
    perpendicular_component = etai_over_etat * (uv + cos_theta * n)
    perpendicular_dot = np.dot(a=perpendicular_component, b=perpendicular_component)
    parallel_component = -np.sqrt(abs(1.0 - perpendicular_dot)) * n
    return perpendicular_component + parallel_component


refract = select("refract", _refract_python)


def random_in_unit_sphere(rng: np.random.Generator | None = None) -> Vec3:
    """Generate a random point inside the unit sphere using rejection sampling.

    Parameters
    ----------
    rng : np.random.Generator | None
        Random number generator. Uses default if None.

    Returns
    -------
    Vec3
        Random point with magnitude < 1.
    """
    if rng is None:
        rng = np.random.default_rng()
    while True:
        point = rng.uniform(low=-1.0, high=1.0, size=3)
        if np.dot(a=point, b=point) < 1.0:
            return point


def random_unit_vector(rng: np.random.Generator | None = None) -> Vec3:
    """Generate a random unit vector (uniformly distributed on the unit sphere).

    Parameters
    ----------
    rng : np.random.Generator | None
        Random number generator. Uses default if None.

    Returns
    -------
    Vec3
        Random unit vector.
    """
    return normalize(v=random_in_unit_sphere(rng))


def random_in_unit_disk(rng: np.random.Generator | None = None) -> Vec3:
    """Generate a random point inside the unit disk in the XY plane.

    Parameters
    ----------
    rng : np.random.Generator | None
        Random number generator. Uses default if None.

    Returns
    -------
    Vec3
        Random point with x^2 + y^2 < 1 and z = 0.
    """
    if rng is None:
        rng = np.random.default_rng()
    while True:
        point = vec3(x=rng.uniform(low=-1.0, high=1.0), y=rng.uniform(low=-1.0, high=1.0), z=0.0)
        if np.dot(a=point, b=point) < 1.0:
            return point


def is_near_zero(v: Vec3, epsilon: float = EPSILON) -> bool:
    """Check if a vector is close to zero in all components.

    Parameters
    ----------
    v : Vec3
        Input vector.
    epsilon : float
        Threshold for near-zero check.

    Returns
    -------
    bool
        True if all components are below epsilon.
    """
    return bool(np.all(np.abs(v) < epsilon))
