"""Low-memory local web UI backed by the native staged Core ML runtime.

For licensing see accompanying LICENSE file.
Copyright (C) 2025 Apple Inc. All Rights Reserved.
"""

from __future__ import annotations

import asyncio
import logging
import os
import platform
import shutil
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from sharp.coreml.runtime import CoreMLPackageSet, run_coreml_prediction
from sharp.coreml.scene_ply import convert_sharpbin_to_ply

LOGGER = logging.getLogger("sharp.web")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
STATIC_DIR = ROOT / "static"
WORK_DIR = ROOT / "workspace"
UPLOAD_DIR = WORK_DIR / "uploads"
OUTPUT_DIR = WORK_DIR / "outputs"


def _project_path_from_env(name: str, default: str) -> Path:
    """Resolve a user override relative to the project, not the launch directory."""
    path = Path(os.environ.get(name, default)).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


COREML_MODEL_DIR = _project_path_from_env(
    "SHARP_COREML_MODEL_DIR",
    "output/coreml/SharpMobileFP16",
)
COREML_RUNNER = os.environ.get("SHARP_COREML_RUNNER")
COREML_RUNNER_PATH = (
    _project_path_from_env("SHARP_COREML_RUNNER", COREML_RUNNER) if COREML_RUNNER else None
)
COREML_COMPUTE_UNITS = os.environ.get("SHARP_COREML_COMPUTE_UNITS", "cpu-gpu").lower()
_VALID_COMPUTE_UNITS = {"all", "cpu-gpu", "cpu-ne"}
_IMAGE_SUFFIXES = {
    ".bmp",
    ".heic",
    ".heif",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}

for directory in (UPLOAD_DIR, OUTPUT_DIR):
    directory.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="SHARP Local Studio", description="Native Core ML SHARP studio")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# A second simultaneous Core ML job can nearly double unified-memory pressure.
# Keep inference and the following PLY compatibility conversion single-flight.
_prediction_lock = threading.Lock()


def _compute_label() -> str:
    return {
        "cpu-gpu": "CPU + Apple GPU",
        "cpu-ne": "CPU + Neural Engine",
        "all": "all compute units",
    }.get(COREML_COMPUTE_UNITS, COREML_COMPUTE_UNITS)


def _validate_runtime() -> CoreMLPackageSet:
    if platform.system() != "Darwin":
        raise RuntimeError("The native Core ML studio requires macOS")
    if COREML_COMPUTE_UNITS not in _VALID_COMPUTE_UNITS:
        raise ValueError(
            "SHARP_COREML_COMPUTE_UNITS must be one of: all, cpu-gpu, cpu-ne"
        )
    if COREML_RUNNER_PATH is not None and not COREML_RUNNER_PATH.is_file():
        raise FileNotFoundError(f"Core ML runner was not found at {COREML_RUNNER_PATH}")
    return CoreMLPackageSet(COREML_MODEL_DIR).validate()


def _run_prediction_job(
    upload_path: Path,
    sharpbin_path: Path,
    ply_path: Path,
):
    """Run isolated Core ML first, then perform the bounded-memory PLY conversion."""
    with _prediction_lock:
        packages = _validate_runtime()
        run_coreml_prediction(
            packages,
            upload_path,
            sharpbin_path,
            runner_path=COREML_RUNNER_PATH,
            compute_units=COREML_COMPUTE_UNITS,
        )
        # The native process has exited here, so its model/GPU memory is gone
        # before the browser-compatibility conversion starts.
        return convert_sharpbin_to_ply(sharpbin_path, ply_path)


@app.get("/")
def index() -> FileResponse:
    """Serve the studio UI."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    """Report Core ML readiness without compiling or loading any model."""
    runtime_error = None
    try:
        _validate_runtime()
        model_ready = True
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        model_ready = False
        runtime_error = str(exc)

    return {
        "ok": model_ready,
        "backend": "coreml",
        "device": f"Core ML · {_compute_label()}",
        "compute_units": COREML_COMPUTE_UNITS,
        "model_dir": str(COREML_MODEL_DIR),
        "model_ready": model_ready,
        # Models live only in the short-lived native child process.
        "model_loaded": False,
        "error": runtime_error,
    }


@app.post("/api/unload")
def unload() -> dict:
    """Compatibility endpoint; every native Core ML job already exits fully."""
    return {
        "ok": True,
        "unloaded": False,
        "model_loaded": False,
        "backend": "coreml",
    }


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    """Run native Core ML and return a browser-compatible Gaussian scene."""
    suffix = Path(file.filename or "image.jpg").suffix.lower()
    if suffix not in _IMAGE_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image type '{suffix}'. Use jpg, png, heic, or webp.",
        )

    job_id = uuid.uuid4().hex[:12]
    upload_path = UPLOAD_DIR / f"{job_id}{suffix}"
    sharpbin_path = OUTPUT_DIR / f"{job_id}.sharpbin"
    ply_path = OUTPUT_DIR / f"{job_id}.ply"
    preview_path = OUTPUT_DIR / f"{job_id}_preview{suffix}"

    try:
        with upload_path.open("wb") as handle:
            shutil.copyfileobj(file.file, handle)

        metadata = await asyncio.to_thread(
            _run_prediction_job,
            upload_path,
            sharpbin_path,
            ply_path,
        )
        shutil.copyfile(upload_path, preview_path)

        return {
            "id": job_id,
            "width": metadata.width,
            "height": metadata.height,
            "focal_px": metadata.focal_length_px,
            "num_gaussians": metadata.count,
            "backend": "coreml",
            "device": f"Core ML · {_compute_label()}",
            "ply_url": f"/api/results/{job_id}.ply",
            "sharpbin_url": f"/api/results/{job_id}.sharpbin",
            "preview_url": f"/api/results/{job_id}_preview{suffix}",
            "download_url": f"/api/results/{job_id}.ply?download=1",
            "compact_download_url": f"/api/results/{job_id}.sharpbin?download=1",
        }
    except Exception as exc:  # noqa: BLE001 - surface local inference errors to the UI
        LOGGER.exception("Core ML prediction failed for %s", job_id)
        for path in (upload_path, sharpbin_path, ply_path, preview_path):
            if path.exists():
                path.unlink()
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        await file.close()


@app.get("/api/results")
def list_results() -> dict:
    """List generated viewer-compatible results, newest first."""
    items = []
    for path in sorted(OUTPUT_DIR.glob("*.ply"), key=lambda p: p.stat().st_mtime, reverse=True):
        job_id = path.stem
        preview = next(OUTPUT_DIR.glob(f"{job_id}_preview.*"), None)
        compact = OUTPUT_DIR / f"{job_id}.sharpbin"
        item = {
            "id": job_id,
            "source": path.name,
            "ply_url": f"/api/results/{path.name}",
            "download_url": f"/api/results/{path.name}?download=1",
            "preview_url": f"/api/results/{preview.name}" if preview else None,
            "bytes": path.stat().st_size,
        }
        if compact.is_file():
            item.update(
                {
                    "sharpbin_url": f"/api/results/{compact.name}",
                    "compact_download_url": f"/api/results/{compact.name}?download=1",
                    "compact_bytes": compact.stat().st_size,
                    "backend": "coreml",
                }
            )
        items.append(item)
    return {"items": items, "latest": items[0] if items else None}


@app.get("/api/results/{filename}")
def get_result(filename: str, download: int = 0) -> FileResponse:
    """Serve generated scenes and image previews."""
    safe_name = Path(filename).name
    path = OUTPUT_DIR / safe_name
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="Result not found.")

    media_type = (
        "application/octet-stream" if path.suffix in {".ply", ".sharpbin"} else None
    )
    headers = {}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{safe_name}"'
    return FileResponse(path, media_type=media_type, headers=headers)
