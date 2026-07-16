"""Tests for the lightweight Core ML web integration."""

from __future__ import annotations

import asyncio
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

from fastapi import UploadFile

import web.app as web_app


def test_web_import_does_not_initialize_torch() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import web.app; assert 'torch' not in sys.modules",
        ],
        cwd=web_app.PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_health_reports_coreml_without_loading_a_model(monkeypatch) -> None:
    monkeypatch.setattr(web_app, "_validate_runtime", lambda: object())

    result = web_app.health()

    assert result["ok"] is True
    assert result["backend"] == "coreml"
    assert result["compute_units"] == "cpu-gpu"
    assert result["model_loaded"] is False


def test_predict_routes_through_coreml_and_returns_viewer_ply(tmp_path, monkeypatch) -> None:
    uploads = tmp_path / "uploads"
    outputs = tmp_path / "outputs"
    uploads.mkdir()
    outputs.mkdir()
    monkeypatch.setattr(web_app, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(web_app, "OUTPUT_DIR", outputs)
    calls = []

    def fake_job(upload_path: Path, sharpbin_path: Path, ply_path: Path):
        calls.append((upload_path, sharpbin_path, ply_path))
        sharpbin_path.write_bytes(b"compact")
        ply_path.write_bytes(b"ply\n")
        return SimpleNamespace(
            width=640,
            height=480,
            focal_length_px=500.0,
            count=123,
        )

    monkeypatch.setattr(web_app, "_run_prediction_job", fake_job)
    upload = UploadFile(file=BytesIO(b"image bytes"), filename="photo.jpg")

    result = asyncio.run(web_app.predict(upload))

    assert len(calls) == 1
    assert calls[0][0].read_bytes() == b"image bytes"
    assert calls[0][1].suffix == ".sharpbin"
    assert calls[0][2].suffix == ".ply"
    assert result["backend"] == "coreml"
    assert result["num_gaussians"] == 123
    assert result["width"] == 640
    assert result["height"] == 480
    assert result["ply_url"].endswith(".ply")
    assert result["sharpbin_url"].endswith(".sharpbin")
    assert (outputs / f"{result['id']}_preview.jpg").is_file()


def test_prediction_jobs_are_single_flight(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(web_app, "_validate_runtime", lambda: object())
    state_lock = threading.Lock()
    active = 0
    maximum_active = 0

    def fake_coreml(packages, input_path, output_path, **kwargs):
        nonlocal active, maximum_active
        del packages, input_path, kwargs
        with state_lock:
            active += 1
            maximum_active = max(maximum_active, active)
        time.sleep(0.05)
        output_path.write_bytes(b"scene")
        with state_lock:
            active -= 1

    def fake_convert(input_path, output_path):
        del input_path
        output_path.write_bytes(b"ply\n")
        return SimpleNamespace(width=1, height=1, focal_length_px=1.0, count=1)

    monkeypatch.setattr(web_app, "run_coreml_prediction", fake_coreml)
    monkeypatch.setattr(web_app, "convert_sharpbin_to_ply", fake_convert)
    image = tmp_path / "image.jpg"
    image.write_bytes(b"image")

    threads = [
        threading.Thread(
            target=web_app._run_prediction_job,
            args=(image, tmp_path / f"scene-{index}.sharpbin", tmp_path / f"scene-{index}.ply"),
        )
        for index in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert maximum_active == 1
