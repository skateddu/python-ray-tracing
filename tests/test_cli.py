"""Tests for image output and the CLI render command."""

import numpy as np
from PIL import Image
import pytest

from raytracer import cli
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


@pytest.mark.parametrize("backend", ["python", "compiled"])
def test_seed_makes_render_reproducible(tmp_path, monkeypatch, backend) -> None:
    monkeypatch.chdir(tmp_path)
    args = ["render", "--backend", backend, "--width", "8", "--spp", "1"]
    for name, seed in (("a.png", "7"), ("b.png", "7"), ("c.png", "8")):
        main([*args, "--seed", seed, "--output", name])
    first, same, different = ((tmp_path / f"{n}.png").read_bytes() for n in "abc")
    assert first == same
    assert first != different


def test_negative_seed_is_rejected(capsys) -> None:
    with pytest.raises(SystemExit):
        main(["render", "--seed", "-1"])
    assert "non-negative" in capsys.readouterr().err


def test_compiled_backend_is_the_default(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    args = ["render", "--width", "16", "--spp", "1", "--seed", "0"]
    main([*args, "--output", "default.png"])
    for backend in ("compiled", "python"):
        main([*args, "--backend", backend, "--output", f"{backend}.png"])
    default, compiled, python = (
        (tmp_path / f"{name}.png").read_bytes() for name in ("default", "compiled", "python")
    )
    assert default == compiled
    assert default != python


def test_no_bvh_requires_python_backend(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    args = ["render", "--no-bvh", "--width", "4", "--spp", "1", "--output", "out.png"]
    with pytest.raises(SystemExit):
        main(args)
    assert "--backend python" in capsys.readouterr().err
    main([*args, "--backend", "python"])
    assert (tmp_path / "out.png").exists()


@pytest.mark.parametrize(("backend", "warns"), [("compiled", True), ("python", False)])
def test_numba_flag_warns_if_it_has_no_effect(tmp_path, monkeypatch, backend, warns) -> None:
    monkeypatch.chdir(tmp_path)
    warnings = []
    monkeypatch.setattr(cli.logger, "warning", warnings.append)
    monkeypatch.setenv("RAYTRACER_USE_NUMBA", "0")  # restored after the test
    args = ["--numba", "render", "--backend", backend, "--width", "4", "--spp", "1"]
    main([*args, "--output", "out.png"])
    assert any("--numba" in message for message in warnings) == warns


def test_no_light_sampling_option_changes_lit_scenes(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    args = ["render", "--scene", "cornell_box", "--backend", "compiled", "--width", "16"]
    args += ["--spp", "2", "--seed", "0"]
    main([*args, "--output", "on.png"])
    main([*args, "--no-light-sampling", "--output", "off.png"])
    assert (tmp_path / "on.png").read_bytes() != (tmp_path / "off.png").read_bytes()
