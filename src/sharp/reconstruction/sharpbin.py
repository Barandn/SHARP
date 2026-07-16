"""Streaming access to the compact SHARP covariance scene format."""

from __future__ import annotations

import math
import os
from pathlib import Path
import struct
import uuid

import numpy as np

from sharp.coreml.scene_ply import SharpBinMetadata, read_sharpbin_metadata

_HEADER = struct.Struct("<8sIIIIf")


def load_sharpbin(path: Path) -> tuple[SharpBinMetadata, np.ndarray, np.ndarray, np.ndarray]:
    """Load one inference result into owned arrays and release mmap handles."""
    path = Path(path)
    metadata = read_sharpbin_metadata(path)
    count = metadata.count
    means_offset = _HEADER.size
    covariance_offset = means_offset + count * 3 * 2
    rgba_offset = covariance_offset + count * 6 * 2
    means_map = np.memmap(path, "<f2", "r", offset=means_offset, shape=(count, 3))
    covariance_map = np.memmap(
        path, "<f2", "r", offset=covariance_offset, shape=(count, 6)
    )
    rgba_map = np.memmap(path, np.uint8, "r", offset=rgba_offset, shape=(count, 4))
    try:
        means = np.asarray(means_map, dtype=np.float32).copy()
        covariance = np.asarray(covariance_map, dtype=np.float32).copy()
        rgba = np.asarray(rgba_map, dtype=np.uint8).copy()
    finally:
        del means_map, covariance_map, rgba_map
    return metadata, means, covariance, rgba


def write_sharpbin(
    path: Path,
    *,
    image_width: int,
    image_height: int,
    focal_length_px: float,
    means: np.ndarray,
    covariance: np.ndarray,
    rgba: np.ndarray,
) -> SharpBinMetadata:
    """Atomically write verified fused Gaussians to ``SHARPM01``."""
    path = Path(path)
    means = np.asarray(means, dtype=np.float32)
    covariance = np.asarray(covariance, dtype=np.float32)
    rgba = np.asarray(rgba, dtype=np.uint8)
    count = len(means)
    if count == 0 or means.shape != (count, 3):
        raise ValueError("means must be a non-empty (N, 3) array")
    if covariance.shape != (count, 6) or rgba.shape != (count, 4):
        raise ValueError("covariance and rgba must use (N, 6)/(N, 4) layouts")
    if not np.all(np.isfinite(means)) or not np.all(np.isfinite(covariance)):
        raise ValueError("Fused Gaussian geometry contains non-finite values")
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Output image dimensions must be positive")
    if not math.isfinite(focal_length_px) or focal_length_px <= 0:
        raise ValueError("Output focal length must be finite and positive")
    metadata = SharpBinMetadata(count, image_height, image_width, focal_length_px)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(
                _HEADER.pack(
                    b"SHARPM01", 1, count, image_height, image_width, focal_length_px
                )
            )
            stream.write(np.asarray(means, dtype="<f2").tobytes(order="C"))
            stream.write(np.asarray(covariance, dtype="<f2").tobytes(order="C"))
            stream.write(np.ascontiguousarray(rgba).tobytes(order="C"))
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return metadata


__all__ = ["load_sharpbin", "write_sharpbin"]
