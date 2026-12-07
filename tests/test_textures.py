"""Tests for texture types."""

import numpy as np

from raytracer.color import to_srgb
from raytracer.textures import CheckerTexture, ImageTexture, SolidColor, wrap_texture
from raytracer.vec3 import vec3


class TestSolidColor:
    def test_value_returns_constant_color(self) -> None:
        color = vec3(0.5, 0.3, 0.1)
        texture = SolidColor(color=color)

        result = texture.value(u=0.0, v=0.0, point=vec3(0, 0, 0))
        np.testing.assert_array_equal(result, color)

    def test_value_ignores_coordinates(self) -> None:
        color = vec3(1.0, 0.0, 0.0)
        texture = SolidColor(color=color)

        result_a = texture.value(u=0.0, v=0.0, point=vec3(0, 0, 0))
        result_b = texture.value(u=1.0, v=1.0, point=vec3(100, 200, 300))
        np.testing.assert_array_equal(result_a, result_b)


class TestCheckerTexture:
    def test_alternates_between_even_and_odd(self) -> None:
        white = vec3(1, 1, 1)
        black = vec3(0, 0, 0)
        checker = CheckerTexture(even=white, odd=black, scale=1.0)

        # sin(1*x)*sin(1*y)*sin(1*z) at (1,1,1) = sin(1)^3 > 0 -> even
        result_even = checker.value(u=0, v=0, point=vec3(1, 1, 1))
        np.testing.assert_array_equal(result_even, white)

        # At (pi, 1, 1): sin(pi) ~ 0 -> boundary, test negative region
        result_odd = checker.value(u=0, v=0, point=vec3(4, 1, 1))
        # sin(4)*sin(1)*sin(1) = sin(4) * sin(1)^2
        # sin(4) ~ -0.757 -> negative -> odd
        np.testing.assert_array_equal(result_odd, black)

    def test_accepts_vec3_colors(self) -> None:
        checker = CheckerTexture(
            even=vec3(1, 0, 0), odd=vec3(0, 1, 0), scale=10.0
        )
        # Should not raise — Vec3 values are auto-wrapped in SolidColor
        result = checker.value(u=0, v=0, point=vec3(0.5, 0.5, 0.5))
        assert len(result) == 3

    def test_accepts_texture_objects(self) -> None:
        checker = CheckerTexture(
            even=SolidColor(color=vec3(1, 0, 0)),
            odd=SolidColor(color=vec3(0, 1, 0)),
            scale=10.0,
        )
        result = checker.value(u=0, v=0, point=vec3(0.5, 0.5, 0.5))
        assert len(result) == 3


class TestImageTexture:
    def test_loads_image_and_samples(self, tmp_path) -> None:
        # Create a 2x2 test image: red, green, blue, white
        from PIL import Image

        img = Image.new("RGB", (2, 2))
        img.putpixel((0, 0), (255, 0, 0))    # top-left: red
        img.putpixel((1, 0), (0, 255, 0))    # top-right: green
        img.putpixel((0, 1), (0, 0, 255))    # bottom-left: blue
        img.putpixel((1, 1), (255, 255, 255))  # bottom-right: white
        path = tmp_path / "test.png"
        img.save(path)

        texture = ImageTexture(path=path)
        assert texture.width == 2
        assert texture.height == 2

        # u=0, v=1 -> top-left (after v flip) -> red
        result = texture.value(u=0.0, v=1.0, point=vec3(0, 0, 0))
        np.testing.assert_array_almost_equal(result, [1.0, 0.0, 0.0])

        # u=1, v=1 -> top-right -> green
        result = texture.value(u=1.0, v=1.0, point=vec3(0, 0, 0))
        np.testing.assert_array_almost_equal(result, [0.0, 1.0, 0.0])

    def test_clamps_uv_out_of_range(self, tmp_path) -> None:
        from PIL import Image

        img = Image.new("RGB", (2, 2), (128, 128, 128))
        path = tmp_path / "gray.png"
        img.save(path)

        texture = ImageTexture(path=path)
        # Should not raise for out-of-range UV
        result = texture.value(u=-0.5, v=2.0, point=vec3(0, 0, 0))
        assert len(result) == 3


    def test_pixels_cover_equal_areas(self, tmp_path) -> None:
        from PIL import Image

        levels = np.array([[0, 60, 120], [180, 220, 255]], dtype=np.uint8)
        path = tmp_path / "levels.png"
        Image.fromarray(levels).save(path)

        texture = ImageTexture(path=path)
        for row in range(2):
            for col in range(3):
                for offset in (0.05, 0.95):
                    u, v = (col + offset) / 3.0, 1.0 - (row + offset) / 2.0
                    color = to_srgb(texture.value(u=u, v=v, point=vec3(0, 0, 0)))
                    np.testing.assert_allclose(color * 255.0, levels[row, col], atol=1e-3)

    def test_srgb_pixels_round_trip_through_output_encoding(self, tmp_path) -> None:
        from PIL import Image

        for level in (0, 5, 128, 255):  # 5 falls in the linear segment
            path = tmp_path / f"gray_{level}.png"
            Image.new("RGB", (1, 1), (level, level, level)).save(path)
            linear = ImageTexture(path=path).value(u=0.5, v=0.5, point=vec3(0, 0, 0))
            np.testing.assert_allclose(to_srgb(linear) * 255.0, level, atol=1e-3)


class TestWrapTexture:
    def test_wraps_vec3_in_solid_color(self) -> None:
        color = vec3(0.5, 0.5, 0.5)
        texture = wrap_texture(color)

        assert isinstance(texture, SolidColor)
        np.testing.assert_array_equal(
            texture.value(u=0, v=0, point=vec3(0, 0, 0)), color
        )

    def test_passes_through_texture_objects(self) -> None:
        original = SolidColor(color=vec3(1, 0, 0))
        result = wrap_texture(original)
        assert result is original

    def test_raises_type_error_for_invalid_input(self) -> None:
        import pytest

        with pytest.raises(TypeError, match="Expected Texture or Vec3"):
            wrap_texture("not a texture")  # type: ignore[arg-type]
