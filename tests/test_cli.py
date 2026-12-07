"""Tests for image output and the CLI render command."""

import numpy as np
from PIL import Image
import pytest

from raytracer.cli import main
from raytracer.utils import save_ppm


def test_save_ppm_round_trip(tmp_path) -> None:
    image = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    path = tmp_path / "image.ppm"
    save_ppm(image_array=image, path=path)
    assert path.read_text().startswith("P3\n3 2\n255\n")
    np.testing.assert_array_equal(np.asarray(Image.open(path)), image)


@pytest.mark.parametrize(
    ("filename", "magic"),
    [("out.ppm", b"P3"), ("out.PPM", b"P3"), ("out.png", b"\x89PNG")],
)
def test_render_output_format_follows_extension(tmp_path, monkeypatch, filename, magic) -> None:
    monkeypatch.chdir(tmp_path)
    main(["render", "--width", "4", "--spp", "1", "--depth", "2", "--output", filename])
    assert (tmp_path / filename).read_bytes().startswith(magic)


def test_render_one_pixel_wide_image(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    main(["render", "--width", "1", "--spp", "1", "--depth", "2", "--output", "tiny.png"])
    assert Image.open(tmp_path / "tiny.png").size == (1, 1)


def test_seed_makes_render_reproducible(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    for name, seed in (("a.png", "7"), ("b.png", "7"), ("c.png", "8")):
        main(["render", "--width", "8", "--spp", "1", "--seed", seed, "--output", name])
    first, same, different = ((tmp_path / f"{n}.png").read_bytes() for n in "abc")
    assert first == same
    assert first != different


def test_negative_seed_is_rejected(capsys) -> None:
    with pytest.raises(SystemExit):
        main(["render", "--seed", "-1"])
    assert "non-negative" in capsys.readouterr().err


def test_compiled_backend_renders(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    main(["render", "--backend", "compiled", "--width", "16", "--spp", "1", "--output", "c.png"])
    assert Image.open(tmp_path / "c.png").size == (16, 9)


def test_compiled_backend_rejects_no_bvh(capsys) -> None:
    with pytest.raises(SystemExit):
        main(["render", "--backend", "compiled", "--no-bvh"])
    assert "--no-bvh" in capsys.readouterr().err
