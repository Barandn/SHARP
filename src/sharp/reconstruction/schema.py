"""Validated mobile capture manifest used by the world reconstructor."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path, PurePosixPath

import numpy as np


class ScanManifestError(ValueError):
    """Raised when capture metadata cannot define a metric camera observation."""


def _relative_file(value: object, label: str, *, required: bool = True) -> str | None:
    if value is None and not required:
        return None
    if not isinstance(value, str):
        raise ScanManifestError(f"{label} must be a relative path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ScanManifestError(f"Unsafe {label}: {value!r}")
    return value


def _matrix(values: object, size: int, label: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.size != size * size or not np.all(np.isfinite(array)):
        raise ScanManifestError(f"{label} must contain {size * size} finite values")
    return array.reshape((size, size), order="F")


@dataclass(frozen=True)
class ScanFrame:
    """One quality-gated RGB-D keyframe in the ARKit world coordinate system."""

    identifier: str
    image: str
    depth: str | None
    confidence: str | None
    timestamp: float
    image_width: int
    image_height: int
    depth_width: int
    depth_height: int
    intrinsics: np.ndarray
    camera_to_world: np.ndarray
    quality: float
    coverage_gain: float

    @property
    def focal_length_px(self) -> float:
        """Return the square-pixel focal used by SHARP."""
        return float((self.intrinsics[0, 0] + self.intrinsics[1, 1]) * 0.5)

    @property
    def camera_position(self) -> np.ndarray:
        """Return the ARKit camera origin in world coordinates."""
        return self.camera_to_world[:3, 3].copy()

    def resolve(self, root: Path, relative: str | None) -> Path | None:
        """Resolve a previously validated relative artifact path."""
        return None if relative is None else root / Path(*PurePosixPath(relative).parts)


@dataclass(frozen=True)
class ScanManifest:
    """A complete capture session with stable ARKit world poses."""

    session_id: str
    coordinate_system: str
    frames: tuple[ScanFrame, ...]

    @classmethod
    def load(cls, path: Path) -> ScanManifest:
        """Load and strictly validate ``manifest.json``."""
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ScanManifestError(f"Invalid scan manifest: {exc}") from exc
        if payload.get("formatVersion") != 1:
            raise ScanManifestError("Scan manifest formatVersion must be 1")
        session_id = payload.get("sessionID")
        if not isinstance(session_id, str) or not session_id:
            raise ScanManifestError("Scan manifest requires sessionID")
        coordinate_system = payload.get("coordinateSystem")
        expected = "arkit-right-handed-y-up-camera-minus-z"
        if coordinate_system != expected:
            raise ScanManifestError(f"coordinateSystem must be {expected!r}")
        raw_frames = payload.get("frames")
        if not isinstance(raw_frames, list) or not raw_frames:
            raise ScanManifestError("Scan manifest contains no keyframes")
        if len(raw_frames) > 512:
            raise ScanManifestError("Scan manifest exceeds the 512-keyframe safety limit")

        frames = tuple(_parse_frame(item, index) for index, item in enumerate(raw_frames))
        return cls(session_id=session_id, coordinate_system=coordinate_system, frames=frames)


def _parse_frame(payload: object, index: int) -> ScanFrame:
    if not isinstance(payload, dict):
        raise ScanManifestError(f"frames[{index}] must be an object")
    identifier = payload.get("id")
    if not isinstance(identifier, str) or not identifier:
        raise ScanManifestError(f"frames[{index}].id is required")
    image = _relative_file(payload.get("image"), f"frames[{index}].image")
    depth = _relative_file(payload.get("depth"), f"frames[{index}].depth", required=False)
    confidence = _relative_file(
        payload.get("confidence"), f"frames[{index}].confidence", required=False
    )
    dimensions = (
        int(payload.get("imageWidth", 0)),
        int(payload.get("imageHeight", 0)),
        int(payload.get("depthWidth", 0)),
        int(payload.get("depthHeight", 0)),
    )
    if dimensions[0] <= 0 or dimensions[1] <= 0:
        raise ScanManifestError(f"frames[{index}] has invalid image dimensions")
    if depth is not None and (dimensions[2] <= 0 or dimensions[3] <= 0):
        raise ScanManifestError(f"frames[{index}] has invalid depth dimensions")
    intrinsics = _matrix(payload.get("intrinsics"), 3, f"frames[{index}].intrinsics")
    if intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0 or abs(intrinsics[2, 2] - 1) > 1e-4:
        raise ScanManifestError(f"frames[{index}] has invalid camera intrinsics")
    transform = _matrix(payload.get("cameraToWorld"), 4, f"frames[{index}].cameraToWorld")
    if not np.allclose(transform[3], (0, 0, 0, 1), atol=1e-5):
        raise ScanManifestError(f"frames[{index}] camera transform is not affine")
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-3):
        raise ScanManifestError(f"frames[{index}] camera rotation is not orthonormal")
    determinant = float(np.linalg.det(rotation))
    if not math.isclose(determinant, 1.0, abs_tol=2e-3):
        raise ScanManifestError(f"frames[{index}] camera rotation is reflected")
    timestamp = float(payload.get("timestamp", -1))
    quality = float(payload.get("quality", 0))
    coverage_gain = float(payload.get("coverageGain", 0))
    if not math.isfinite(timestamp) or timestamp < 0:
        raise ScanManifestError(f"frames[{index}] has invalid timestamp")
    if not 0 <= quality <= 1 or not 0 <= coverage_gain <= 1:
        raise ScanManifestError(f"frames[{index}] quality metrics must be in [0, 1]")
    return ScanFrame(
        identifier=identifier,
        image=image,
        depth=depth,
        confidence=confidence,
        timestamp=timestamp,
        image_width=dimensions[0],
        image_height=dimensions[1],
        depth_width=dimensions[2],
        depth_height=dimensions[3],
        intrinsics=intrinsics,
        camera_to_world=transform,
        quality=quality,
        coverage_gain=coverage_gain,
    )


__all__ = ["ScanFrame", "ScanManifest", "ScanManifestError"]
