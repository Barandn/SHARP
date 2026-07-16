"""Metric RGB-D validation and coordinate transforms for SHARP Gaussians."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sharp.coreml.scene_ply import SharpBinMetadata
from .schema import ScanFrame

_OPENCV_TO_ARKIT = np.diag((1.0, -1.0, -1.0)).astype(np.float64)


@dataclass(frozen=True)
class DepthValidation:
    """Per-Gaussian physical evidence obtained from synchronized scene depth."""

    scale: float
    accepted: np.ndarray
    weights: np.ndarray
    residual_meters: np.ndarray
    valid_samples: int


def covariance_components_to_matrices(components: np.ndarray) -> np.ndarray:
    """Expand ``xx,xy,xz,yy,yz,zz`` covariance components."""
    components = np.asarray(components)
    if components.ndim != 2 or components.shape[1] != 6:
        raise ValueError("Covariance components must have shape (N, 6)")
    result = np.empty((len(components), 3, 3), dtype=np.float64)
    result[:, 0, 0] = components[:, 0]
    result[:, 0, 1] = result[:, 1, 0] = components[:, 1]
    result[:, 0, 2] = result[:, 2, 0] = components[:, 2]
    result[:, 1, 1] = components[:, 3]
    result[:, 1, 2] = result[:, 2, 1] = components[:, 4]
    result[:, 2, 2] = components[:, 5]
    return result


def covariance_matrices_to_components(matrices: np.ndarray) -> np.ndarray:
    """Pack symmetric covariance matrices into the mobile six-value layout."""
    matrices = np.asarray(matrices)
    if matrices.ndim != 3 or matrices.shape[1:] != (3, 3):
        raise ValueError("Covariance matrices must have shape (N, 3, 3)")
    return np.stack(
        (
            matrices[:, 0, 0],
            matrices[:, 0, 1],
            matrices[:, 0, 2],
            matrices[:, 1, 1],
            matrices[:, 1, 2],
            matrices[:, 2, 2],
        ),
        axis=1,
    )


def read_depth(frame: ScanFrame, root: object) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Read synchronized little-endian scene depth and confidence planes."""
    from pathlib import Path

    root = Path(root)
    depth_path = frame.resolve(root, frame.depth)
    if depth_path is None:
        return None, None
    expected = frame.depth_width * frame.depth_height
    depth = np.fromfile(depth_path, dtype="<f4")
    if depth.size != expected:
        raise ValueError(f"Depth plane {depth_path} has {depth.size} values; expected {expected}")
    depth = depth.reshape(frame.depth_height, frame.depth_width)
    confidence_path = frame.resolve(root, frame.confidence)
    if confidence_path is None:
        confidence = np.full(depth.shape, 2, dtype=np.uint8)
    else:
        confidence = np.fromfile(confidence_path, dtype=np.uint8)
        if confidence.size != expected:
            raise ValueError(
                f"Confidence plane {confidence_path} has {confidence.size} values; "
                f"expected {expected}"
            )
        confidence = confidence.reshape(depth.shape)
    return depth, confidence


def validate_against_depth(
    means_camera: np.ndarray,
    rgba: np.ndarray,
    metadata: SharpBinMetadata,
    depth: np.ndarray | None,
    confidence: np.ndarray | None,
    *,
    frame_quality: float,
    opacity_min: float = 0.06,
    minimum_samples: int = 128,
) -> DepthValidation:
    """Scale-check SHARP and retain only Gaussians supported by measured depth.

    SHARP is metric, so the estimated scale is only a bounded bias correction.
    A scale outside ``[0.75, 1.25]`` rejects the frame instead of silently
    deforming the room.
    """
    means = np.asarray(means_camera, dtype=np.float64)
    rgba = np.asarray(rgba)
    count = len(means)
    alpha = rgba[:, 3].astype(np.float64) / 255.0
    finite = np.all(np.isfinite(means), axis=1)
    base = finite & (means[:, 2] > 1e-3) & (alpha >= opacity_min)
    if depth is None:
        weights = alpha * float(frame_quality) * base
        return DepthValidation(1.0, base, weights.astype(np.float32), np.zeros(count), 0)

    height, width = depth.shape
    focal = metadata.focal_length_px
    z = means[:, 2]
    safe_z = np.where(base, z, 1.0)
    u_image = focal * means[:, 0] / safe_z + metadata.width * 0.5
    v_image = focal * means[:, 1] / safe_z + metadata.height * 0.5
    u = np.rint(u_image * width / metadata.width).astype(np.int64)
    v = np.rint(v_image * height / metadata.height).astype(np.int64)
    inside = base & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    sampled_depth = np.zeros(count, dtype=np.float64)
    sampled_confidence = np.zeros(count, dtype=np.uint8)
    indices = np.flatnonzero(inside)
    sampled_depth[indices] = depth[v[indices], u[indices]]
    if confidence is None:
        sampled_confidence[indices] = 2
    else:
        sampled_confidence[indices] = confidence[v[indices], u[indices]]
    measured = inside & np.isfinite(sampled_depth) & (sampled_depth > 0.08)
    scale_samples = measured & (sampled_confidence >= 1)
    sample_count = int(np.count_nonzero(scale_samples))
    if sample_count < minimum_samples:
        return DepthValidation(
            1.0,
            np.zeros(count, dtype=bool),
            np.zeros(count, dtype=np.float32),
            np.full(count, np.inf),
            sample_count,
        )
    ratios = sampled_depth[scale_samples] / z[scale_samples]
    lower, upper = np.quantile(ratios, (0.1, 0.9))
    trimmed = ratios[(ratios >= lower) & (ratios <= upper)]
    scale = float(np.median(trimmed))
    if not np.isfinite(scale) or not 0.75 <= scale <= 1.25:
        return DepthValidation(
            scale,
            np.zeros(count, dtype=bool),
            np.zeros(count, dtype=np.float32),
            np.full(count, np.inf),
            sample_count,
        )

    predicted = z * scale
    residual = np.abs(predicted - sampled_depth)
    tolerance = np.maximum(0.035, sampled_depth * 0.025)
    accepted = measured & (sampled_confidence >= 1) & (residual <= tolerance)
    normalized = residual / np.maximum(tolerance, 1e-6)
    confidence_weight = np.choose(
        np.minimum(sampled_confidence, 2), (0.0, 0.65, 1.0)
    )
    weights = (
        accepted
        * alpha
        * float(frame_quality)
        * confidence_weight
        * np.exp(-0.5 * normalized * normalized)
    )
    return DepthValidation(
        scale,
        accepted,
        weights.astype(np.float32),
        residual.astype(np.float32),
        sample_count,
    )


def camera_gaussians_to_world(
    means: np.ndarray,
    covariance_components: np.ndarray,
    camera_to_world: np.ndarray,
    *,
    scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform OpenCV SHARP geometry into the ARKit world frame."""
    transform = np.asarray(camera_to_world, dtype=np.float64)
    rotation = transform[:3, :3] @ _OPENCV_TO_ARKIT
    linear = rotation * float(scale)
    translated = np.asarray(means, dtype=np.float64) @ linear.T + transform[:3, 3]
    covariance = covariance_components_to_matrices(covariance_components)
    transformed = linear @ covariance @ linear.T
    return translated.astype(np.float32), covariance_matrices_to_components(transformed).astype(
        np.float32
    )


def world_gaussians_to_reference_camera(
    means: np.ndarray,
    covariance_components: np.ndarray,
    reference_camera_to_world: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Express the fused ARKit map in first-frame OpenCV coordinates for PLY viewers."""
    transform = np.asarray(reference_camera_to_world, dtype=np.float64)
    world_to_camera = _OPENCV_TO_ARKIT @ transform[:3, :3].T
    centered = np.asarray(means, dtype=np.float64) - transform[:3, 3]
    camera_means = centered @ world_to_camera.T
    covariance = covariance_components_to_matrices(covariance_components)
    camera_covariance = world_to_camera @ covariance @ world_to_camera.T
    return camera_means.astype(np.float32), covariance_matrices_to_components(
        camera_covariance
    ).astype(np.float32)


def view_direction_bits(points_world: np.ndarray, camera_position: np.ndarray) -> np.ndarray:
    """Quantize camera-to-surface directions into 32 spherical evidence bins."""
    direction = np.asarray(camera_position)[None, :] - np.asarray(points_world)
    norm = np.linalg.norm(direction, axis=1)
    direction /= np.maximum(norm[:, None], 1e-8)
    azimuth = np.arctan2(direction[:, 2], direction[:, 0])
    elevation = np.arcsin(np.clip(direction[:, 1], -1.0, 1.0))
    azimuth_bin = np.floor((azimuth + np.pi) * (8.0 / (2.0 * np.pi))).astype(np.int64) % 8
    elevation_bin = np.clip(np.floor((elevation + np.pi / 2) * (4.0 / np.pi)), 0, 3).astype(
        np.int64
    )
    index = elevation_bin * 8 + azimuth_bin
    return np.left_shift(np.uint64(1), index.astype(np.uint64))


__all__ = [
    "DepthValidation",
    "camera_gaussians_to_world",
    "covariance_components_to_matrices",
    "covariance_matrices_to_components",
    "read_depth",
    "validate_against_depth",
    "view_direction_bits",
    "world_gaussians_to_reference_camera",
]
