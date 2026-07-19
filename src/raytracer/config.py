"""Centralized configuration for the ray tracer."""

from dataclasses import dataclass, field

from raytracer.vec3 import Vec3, vec3


@dataclass(frozen=True)
class RenderSettings:
    """Default rendering parameters.

    Attributes
    ----------
    image_width : int
        Output image width in pixels.
    default_aspect_ratio : float
        Default width / height ratio.
    samples_per_pixel : int
        Number of anti-aliasing samples per pixel.
    max_depth : int
        Maximum ray bounce depth.
    ray_t_min : float
        Minimum valid t parameter to avoid shadow acne.
    """

    image_width: int = 480
    default_aspect_ratio: float = 16.0 / 9.0
    samples_per_pixel: int = 25
    max_depth: int = 15
    ray_t_min: float = 0.001

    @property
    def image_height(self) -> int:
        """Compute image height from width and aspect ratio."""
        return int(self.image_width / self.default_aspect_ratio)


@dataclass(frozen=True)
class SkySettings:
    """Sky gradient colors for the miss program.

    Attributes
    ----------
    color_top : Vec3
        Color at the top of the sky (blue).
    color_bottom : Vec3
        Color at the horizon (white).
    """

    color_top: Vec3 = field(default_factory=lambda: vec3(x=0.5, y=0.7, z=1.0))
    color_bottom: Vec3 = field(default_factory=lambda: vec3(x=1.0, y=1.0, z=1.0))


@dataclass(frozen=True)
class SrgbSettings:
    """sRGB transfer function constants (from NVIDIA article).

    Attributes
    ----------
    linear_threshold : float
        Threshold below which the linear segment is used.
    linear_scale : float
        Scale factor for the linear segment.
    gamma_exponent : float
        Exponent for the gamma curve segment.
    gamma_scale : float
        Scale factor for the gamma curve segment.
    gamma_offset : float
        Offset for the gamma curve segment.
    """

    linear_threshold: float = 0.0031308
    linear_scale: float = 12.92
    gamma_exponent: float = 1.0 / 2.4
    gamma_scale: float = 1.055
    gamma_offset: float = 0.055


# Singleton instances — import these directly
RENDER_SETTINGS = RenderSettings()
SKY_SETTINGS = SkySettings()
SRGB_SETTINGS = SrgbSettings()

# Shared constant — frozen to prevent accidental in-place mutation
COLOR_BLACK: Vec3 = vec3(x=0.0, y=0.0, z=0.0)
COLOR_BLACK.flags.writeable = False
