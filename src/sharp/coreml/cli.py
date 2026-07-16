"""Lightweight command line entry point for native staged Core ML inference."""

from __future__ import annotations

import logging
from pathlib import Path

import click

from .runtime import CoreMLPackageSet, build_coreml_runner, run_coreml_prediction

LOGGER = logging.getLogger(__name__)

_IMAGE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".heic",
    ".heif",
    ".tif",
    ".tiff",
    ".bmp",
    ".webp",
}


@click.command(name="sharp-coreml")
@click.option(
    "-i",
    "--input-path",
    type=click.Path(path_type=Path, exists=True),
    required=True,
)
@click.option(
    "-o",
    "--output-path",
    type=click.Path(path_type=Path, file_okay=False),
    required=True,
)
@click.option(
    "-m",
    "--model-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=Path("output/coreml/SharpMobileFP16"),
    show_default=True,
)
@click.option(
    "--runner",
    type=click.Path(path_type=Path, dir_okay=False),
    default=None,
    help="Optional prebuilt native runner; otherwise it is built once automatically.",
)
@click.option(
    "--compute-units",
    type=click.Choice(("all", "cpu-gpu", "cpu-ne"), case_sensitive=False),
    default="cpu-gpu",
    show_default=True,
)
@click.option("-v", "--verbose", is_flag=True)
def main(
    input_path: Path,
    output_path: Path,
    model_dir: Path,
    runner: Path | None,
    compute_units: str,
    verbose: bool,
) -> None:
    """Run SHARP through native Core ML with one large model resident at a time."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if input_path.is_file():
        image_paths = [input_path] if input_path.suffix.lower() in _IMAGE_SUFFIXES else []
    else:
        image_paths = sorted(
            path
            for path in input_path.rglob("*")
            if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
        )
    if not image_paths:
        raise click.ClickException(f"No supported images found at {input_path}")

    try:
        packages = CoreMLPackageSet(model_dir).validate()
        runner_path = runner or build_coreml_runner()
        output_path.mkdir(parents=True, exist_ok=True)
        for image_path in image_paths:
            result = run_coreml_prediction(
                packages,
                image_path,
                output_path / f"{image_path.stem}.sharpbin",
                runner_path=runner_path,
                compute_units=compute_units,
            )
            LOGGER.info("Saved %s", result)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


if __name__ == "__main__":
    main()
