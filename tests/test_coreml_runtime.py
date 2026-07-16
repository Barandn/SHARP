"""Tests for the low-memory native Core ML launcher."""

from pathlib import Path
import json

import pytest

from sharp.coreml.runtime import CoreMLPackageSet, run_coreml_prediction


def _package_set(root: Path) -> CoreMLPackageSet:
    for name in (
        "SharpPyramid.mlpackage",
        "SharpPatchEncoder.mlpackage",
        "SharpImageEncoder.mlpackage",
        "SharpGaussianDecoder.mlpackage",
    ):
        (root / name).mkdir(parents=True)
    (root / "SharpMobileManifest.json").write_text(
        json.dumps(
            {
                "format_version": 2,
                "overlap_preserved": True,
                "tile_order": {
                    "high_resolution": 25,
                    "middle_resolution": 9,
                    "low_resolution": 1,
                },
            }
        ),
        encoding="utf-8",
    )
    return CoreMLPackageSet(root)


def test_package_set_reports_every_missing_stage(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="SharpPatchEncoder.mlpackage"):
        CoreMLPackageSet(tmp_path).validate()


def test_native_prediction_uses_one_isolated_runner_process(tmp_path, monkeypatch) -> None:
    packages = _package_set(tmp_path / "models")
    image = tmp_path / "image.jpg"
    image.write_bytes(b"test")
    runner = tmp_path / "sharp-coreml-runner"
    runner.write_bytes(b"binary")
    output = tmp_path / "out" / "scene.sharpbin"
    captured: list[list[str]] = []

    def fake_run(command, check):
        assert check is True
        captured.append(command)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"scene")

    monkeypatch.setattr("sharp.coreml.runtime.subprocess.run", fake_run)

    result = run_coreml_prediction(
        packages,
        image,
        output,
        runner_path=runner,
        compute_units="cpu-ne",
        focal_length_px=812.25,
    )

    assert result == output
    assert captured == [
        [
            str(runner),
            "--models",
            str(packages.root),
            "--input",
            str(image),
            "--output",
            str(output),
            "--compute-units",
            "cpu-ne",
            "--focal-px",
            "812.25",
        ]
    ]


@pytest.mark.parametrize("value", (0.0, -1.0, float("nan"), float("inf")))
def test_native_prediction_rejects_invalid_focal_override(
    tmp_path, value: float
) -> None:
    packages = _package_set(tmp_path / "models")
    image = tmp_path / "image.jpg"
    image.write_bytes(b"test")

    with pytest.raises(ValueError, match="focal_length_px"):
        run_coreml_prediction(packages, image, tmp_path / "out.sharpbin", focal_length_px=value)
