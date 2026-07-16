"""Launch the native staged Core ML runner without importing Core ML into Python."""

from __future__ import annotations

import json
import logging
import math
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path

LOGGER = logging.getLogger(__name__)

_PACKAGE_NAMES = (
    "SharpPyramid.mlpackage",
    "SharpPatchEncoder.mlpackage",
    "SharpImageEncoder.mlpackage",
    "SharpGaussianDecoder.mlpackage",
)


@dataclass(frozen=True)
class CoreMLPackageSet:
    """Validated paths for the four-stage SHARP Core ML pipeline."""

    root: Path

    def validate(self) -> CoreMLPackageSet:
        """Raise a useful error when export artifacts are incomplete."""
        missing = [name for name in _PACKAGE_NAMES if not (self.root / name).is_dir()]
        manifest = self.root / "SharpMobileManifest.json"
        if not manifest.is_file():
            missing.append(manifest.name)
        if missing:
            formatted = ", ".join(missing)
            raise FileNotFoundError(
                f"Core ML package directory {self.root} is incomplete; missing: {formatted}. "
                "Create it with tools/export_coreml.py --layout split --compression fp16."
            )
        try:
            contract = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid Core ML manifest at {manifest}: {exc}") from exc
        if contract.get("format_version") != 2:
            raise ValueError("Core ML runtime requires SharpMobileManifest format_version 2")
        if contract.get("overlap_preserved") is not True:
            raise ValueError("Core ML package does not declare the preserved overlap grid")
        if contract.get("tile_order") != {
            "high_resolution": 25,
            "middle_resolution": 9,
            "low_resolution": 1,
        }:
            raise ValueError("Core ML package does not use the required 25+9+1 tile order")
        return self


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def build_coreml_runner(
    package_root: Path | None = None,
    *,
    force: bool = False,
) -> Path:
    """Build the native Swift executable once and return its absolute path."""
    if platform.system() != "Darwin":
        raise RuntimeError("The native Core ML runtime is available only on macOS")
    if package_root is None:
        package_root = _project_root() / "macos" / "SharpCoreMLRunner"
    runner = package_root / ".build" / "release" / "sharp-coreml-runner"
    if not (package_root / "Package.swift").is_file():
        raise FileNotFoundError(f"Swift Core ML runner package was not found at {package_root}")
    sources = [package_root / "Package.swift", *(package_root / "Sources").rglob("*.swift")]
    newest_source = max(path.stat().st_mtime for path in sources)
    if runner.is_file() and not force and runner.stat().st_mtime >= newest_source:
        return runner

    LOGGER.info("Building the native Core ML runner once (release mode)")
    try:
        subprocess.run(
            [
                "swift",
                "build",
                "--package-path",
                str(package_root),
                "-c",
                "release",
                "--product",
                "sharp-coreml-runner",
            ],
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Failed to build the native Core ML runner: {exc}") from exc
    if not runner.is_file():
        raise RuntimeError(f"Swift build completed but the runner is missing at {runner}")
    return runner


def run_coreml_prediction(
    package_set: CoreMLPackageSet,
    input_path: Path,
    output_path: Path,
    *,
    runner_path: Path | None = None,
    compute_units: str = "cpu-gpu",
    focal_length_px: float | None = None,
) -> Path:
    """Run one image in a separate native process so all model memory is reclaimed."""
    if compute_units not in {"all", "cpu-gpu", "cpu-ne"}:
        raise ValueError(f"Unsupported Core ML compute units: {compute_units}")
    if focal_length_px is not None and (
        not math.isfinite(focal_length_px) or focal_length_px <= 0
    ):
        raise ValueError("focal_length_px must be finite and positive")
    package_set.validate()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if runner_path is None:
        runner_path = build_coreml_runner()
    elif not runner_path.is_file():
        raise FileNotFoundError(runner_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(runner_path),
        "--models",
        str(package_set.root),
        "--input",
        str(input_path),
        "--output",
        str(output_path),
        "--compute-units",
        compute_units,
    ]
    if focal_length_px is not None:
        command.extend(("--focal-px", format(focal_length_px, ".9g")))
    LOGGER.info("Running native staged Core ML inference for %s", input_path.name)
    try:
        subprocess.run(command, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Native Core ML inference failed: {exc}") from exc
    if not output_path.is_file():
        raise RuntimeError(f"Core ML runner completed without creating {output_path}")
    return output_path
