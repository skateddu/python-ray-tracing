"""Command-line interface for the ray tracer."""

import argparse
import logging
import os
from pathlib import Path
import sys

from raytracer.logger import LOGGER_NAME, setup_logging
from raytracer.utils import save_png, save_ppm

logger = logging.getLogger(name=f"{LOGGER_NAME}.cli")

OUTPUT_DIR = Path("data")


def _seed(value: str) -> int:
    """Parse a non-negative random seed."""
    seed = int(value)
    if seed < 0:
        raise argparse.ArgumentTypeError("seed must be non-negative")
    return seed


def _build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the CLI.

    Returns
    -------
    argparse.ArgumentParser
        Configured parser.
    """
    from raytracer.config import RENDER_SETTINGS

    parser = argparse.ArgumentParser(
        prog="raytracer",
        description="Educational Python ray tracer",
    )
    parser.add_argument(
        "--json-log",
        action="store_true",
        default=False,
        help="Output logs in JSON format",
    )
    subparsers = parser.add_subparsers(dest="command")

    render_parser = subparsers.add_parser("render", help="Render a scene to PNG or PPM")
    render_parser.add_argument(
        "--scene",
        type=str,
        default="three_spheres",
        help="Scene name (default: three_spheres)",
    )
    render_parser.add_argument(
        "--width",
        type=int,
        default=RENDER_SETTINGS.image_width,
        help=f"Image width in pixels (default: {RENDER_SETTINGS.image_width})",
    )
    render_parser.add_argument(
        "--spp",
        type=int,
        default=RENDER_SETTINGS.samples_per_pixel,
        help=f"Samples per pixel (default: {RENDER_SETTINGS.samples_per_pixel})",
    )
    render_parser.add_argument(
        "--depth",
        type=int,
        default=RENDER_SETTINGS.max_depth,
        help=f"Max ray bounce depth (default: {RENDER_SETTINGS.max_depth})",
    )
    render_parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file path; a .ppm extension writes PPM (default: data/<scene>.png)",
    )
    render_parser.add_argument(
        "--no-bvh",
        action="store_true",
        default=False,
        help="Disable BVH acceleration (requires --backend python, default: BVH enabled)",
    )
    render_parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Threads (compiled backend, default: all) or processes (python, default: 1)",
    )
    render_parser.add_argument(
        "--backend",
        choices=["python", "compiled"],
        default="compiled",
        help="Render loop: fully compiled or readable Python objects (default: compiled)",
    )
    render_parser.add_argument(
        "--no-light-sampling",
        action="store_true",
        default=False,
        help="Find lights only by chance instead of aiming rays at them (noisier)",
    )
    render_parser.add_argument(
        "--seed",
        type=_seed,
        default=None,
        help="Random seed for reproducible renders (default: random)",
    )

    subparsers.add_parser("list-scenes", help="List available scenes")

    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point for the CLI.

    Parameters
    ----------
    argv : list[str] | None
        Command-line arguments (defaults to sys.argv[1:]).
    """
    args_list = sys.argv[1:] if argv is None else list(argv)

    use_numba = "--numba" in args_list
    if use_numba:
        os.environ["RAYTRACER_USE_NUMBA"] = "1"
        args_list = [arg for arg in args_list if arg != "--numba"]

    parser = _build_parser()
    args = parser.parse_args(args_list)

    if args.command == "render" and args.backend == "compiled" and args.no_bvh:
        parser.error("--no-bvh is not supported by the compiled backend, add --backend python")

    setup_logging(is_json=args.json_log)

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    from scenes import SCENE_REGISTRY

    registry = SCENE_REGISTRY

    if args.command == "list-scenes":
        logger.info("Available scenes: %s", ", ".join(registry.keys()))
        return

    if args.command == "render":
        if args.scene not in registry:
            logger.error("Unknown scene '%s'. Use 'list-scenes' to see options.", args.scene)
            sys.exit(1)

        import numpy as np

        from raytracer.bvh import BVHNode
        from raytracer.renderer import render

        camera, world = registry[args.scene]()

        if args.backend == "compiled":
            if use_numba:
                logger.warning("--numba only affects --backend python, ignoring it")
            logger.info("The first run also compiles the code, which takes a few seconds")
        elif not args.no_bvh:  # the compiled backend builds its own array-based BVH
            logger.info("Building BVH for %d objects...", len(world.objects))
            world = BVHNode(objects=world.objects)

        image_height = max(1, int(args.width / camera.aspect_ratio))

        image = render(
            camera=camera,
            world=world,
            image_width=args.width,
            image_height=image_height,
            samples_per_pixel=args.spp,
            max_depth=args.depth,
            rng=np.random.default_rng(args.seed),
            workers=args.workers,
            backend=args.backend,
            light_sampling=not args.no_light_sampling,
        )

        OUTPUT_DIR.mkdir(exist_ok=True)
        output_path = Path(args.output) if args.output else OUTPUT_DIR / f"{args.scene}.png"

        save_image = save_ppm if output_path.suffix.lower() == ".ppm" else save_png
        save_image(image_array=image, path=output_path)
        logger.info("Saved render to %s", output_path)


if __name__ == "__main__":
    main()
