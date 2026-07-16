"""Tests for the low-memory Core ML scene to PLY bridge."""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
import pytest
from plyfile import PlyData
from sharp.coreml.scene_ply import (
    _rotation_matrices_to_wxyz,
    convert_sharpbin_to_ply,
    read_sharpbin_metadata,
)

_HEADER = struct.Struct("<8sIIIIf")
_SH0_COEFFICIENT = math.sqrt(1.0 / (4.0 * math.pi))


def _covariance_components(matrices: np.ndarray) -> np.ndarray:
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


def _write_scene(
    path: Path,
    means: np.ndarray,
    covariances: np.ndarray,
    rgba: np.ndarray,
    *,
    height: int = 480,
    width: int = 640,
    focal: float = 700.5,
) -> None:
    count = len(means)
    with path.open("wb") as stream:
        stream.write(_HEADER.pack(b"SHARPM01", 1, count, height, width, focal))
        stream.write(np.asarray(means, dtype="<f2").tobytes())
        stream.write(np.asarray(_covariance_components(covariances), dtype="<f2").tobytes())
        stream.write(np.asarray(rgba, dtype=np.uint8).tobytes())


def _rotation_z(angle: float) -> np.ndarray:
    cosine = math.cos(angle)
    sine = math.sin(angle)
    return np.asarray(
        ((cosine, -sine, 0.0), (sine, cosine, 0.0), (0.0, 0.0, 1.0)),
        dtype=np.float64,
    )


def _rotation_x(angle: float) -> np.ndarray:
    cosine = math.cos(angle)
    sine = math.sin(angle)
    return np.asarray(
        ((1.0, 0.0, 0.0), (0.0, cosine, -sine), (0.0, sine, cosine)),
        dtype=np.float64,
    )


def _rotation_y(angle: float) -> np.ndarray:
    cosine = math.cos(angle)
    sine = math.sin(angle)
    return np.asarray(
        ((cosine, 0.0, sine), (0.0, 1.0, 0.0), (-sine, 0.0, cosine)),
        dtype=np.float64,
    )


def _rotation_matrices_from_wxyz(quaternions: np.ndarray) -> np.ndarray:
    quaternions = quaternions / np.linalg.norm(quaternions, axis=1, keepdims=True)
    w, x, y, z = quaternions.T
    return np.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        axis=1,
    ).reshape(-1, 3, 3)


def _synthetic_scene(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    means = np.asarray(
        (
            (0.1, -0.2, 1.0),
            (0.3, 0.4, 2.0),
            (-0.5, 0.6, 4.0),
            (0.7, -0.8, 8.0),
        ),
        dtype=np.float64,
    )
    rotations = np.stack(
        (
            np.eye(3),
            _rotation_z(math.radians(31.0)),
            _rotation_x(math.radians(73.0)),
            _rotation_z(math.pi),
        )
    )
    scales = np.asarray(
        (
            (0.30, 0.20, 0.10),
            (0.50, 0.35, 0.15),
            (0.40, 0.25, 0.05),
            (0.20, 0.10, 0.01),
        )
    )
    covariance_diagonals = np.eye(3) * scales[:, :, None] ** 2
    covariances = rotations @ covariance_diagonals @ rotations.transpose(0, 2, 1)
    rgba = np.asarray(
        ((0, 32, 255, 0), (64, 128, 192, 1), (255, 200, 100, 254), (7, 8, 9, 255)),
        dtype=np.uint8,
    )
    _write_scene(path, means, covariances, rgba)
    return means, covariances, rgba


def test_metadata_reader_validates_header_and_exact_payload_size(tmp_path: Path) -> None:
    """The reader accepts only a complete payload matching its declared count."""
    source = tmp_path / "scene.sharpbin"
    _synthetic_scene(source)

    metadata = read_sharpbin_metadata(source)

    assert metadata.count == 4
    assert metadata.num_gaussians == 4
    assert metadata.height == 480
    assert metadata.width == 640
    assert metadata.image_shape == (480, 640)
    assert metadata.focal_length_px == 700.5

    source.write_bytes(source.read_bytes() + b"unexpected")
    with pytest.raises(ValueError, match="expected exactly"):
        read_sharpbin_metadata(source)


def test_vectorized_quaternion_conversion_covers_every_stable_trace_branch() -> None:
    """The matrix conversion remains stable for identity and half-turn rotations."""
    rotations = np.stack(
        (
            np.eye(3),
            _rotation_x(math.pi),
            _rotation_y(math.pi),
            _rotation_z(math.pi),
            _rotation_z(math.radians(121.0)) @ _rotation_x(math.radians(37.0)),
        )
    )

    quaternions = _rotation_matrices_to_wxyz(rotations)
    reconstructed = _rotation_matrices_from_wxyz(quaternions)

    np.testing.assert_allclose(reconstructed, rotations, atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(quaternions, axis=1), 1.0, atol=1e-14)
    assert np.all(quaternions[:, 0] >= -1e-15)


@pytest.mark.parametrize(
    ("header", "message"),
    (
        (b"short", "truncated"),
        (_HEADER.pack(b"NOTSHARP", 1, 0, 1, 1, 1.0), "magic"),
        (_HEADER.pack(b"SHARPM01", 2, 0, 1, 1, 1.0), "version"),
        (_HEADER.pack(b"SHARPM01", 1, 0, 1, 1, 1.0), "no Gaussians"),
        (_HEADER.pack(b"SHARPM01", 1, 1, 0, 1, 1.0) + bytes(22), "image size"),
        (_HEADER.pack(b"SHARPM01", 1, 1, 1, 1, float("nan")) + bytes(22), "focal length"),
    ),
)
def test_metadata_reader_rejects_invalid_contract(
    tmp_path: Path, header: bytes, message: str
) -> None:
    """Invalid magic, version, dimensions, count, and focal values are rejected."""
    source = tmp_path / "bad.sharpbin"
    source.write_bytes(header)

    with pytest.raises(ValueError, match=message):
        read_sharpbin_metadata(source)


def test_converter_preserves_covariance_and_writes_sharp_ply_schema(tmp_path: Path) -> None:
    """PLY output reconstructs quantized covariances and matches SHARP metadata."""
    source = tmp_path / "scene.sharpbin"
    target = tmp_path / "scene.ply"
    means, covariances, rgba = _synthetic_scene(source)

    metadata = convert_sharpbin_to_ply(source, target, chunk_size=2)
    ply = PlyData.read(target)
    elements = {element.name: element for element in ply.elements}
    vertices = elements["vertex"]

    assert metadata.count == len(means)
    assert ply.text is False
    assert ply.byte_order == "<"
    assert [element.name for element in ply.elements] == [
        "vertex",
        "extrinsic",
        "intrinsic",
        "image_size",
        "frame",
        "disparity",
        "color_space",
        "version",
    ]
    assert [prop.name for prop in vertices.properties] == [
        "x",
        "y",
        "z",
        "f_dc_0",
        "f_dc_1",
        "f_dc_2",
        "opacity",
        "scale_0",
        "scale_1",
        "scale_2",
        "rot_0",
        "rot_1",
        "rot_2",
        "rot_3",
    ]

    actual_means = np.stack((vertices["x"], vertices["y"], vertices["z"]), axis=1)
    np.testing.assert_array_equal(actual_means, means.astype(np.float16).astype(np.float32))

    log_scales = np.stack(
        (vertices["scale_0"], vertices["scale_1"], vertices["scale_2"]), axis=1
    )
    quaternions = np.stack(
        (vertices["rot_0"], vertices["rot_1"], vertices["rot_2"], vertices["rot_3"]),
        axis=1,
    )
    assert np.all(np.diff(log_scales, axis=1) <= 0)
    np.testing.assert_allclose(np.linalg.norm(quaternions, axis=1), 1.0, atol=1e-6)
    rotations = _rotation_matrices_from_wxyz(quaternions)
    actual_covariance = (
        rotations
        @ (np.eye(3) * np.exp(log_scales)[:, :, None] ** 2)
        @ rotations.transpose(0, 2, 1)
    )
    quantized_components = _covariance_components(covariances).astype(np.float16).astype(np.float64)
    expected_covariance = np.empty_like(covariances)
    expected_covariance[:, 0, 0] = quantized_components[:, 0]
    expected_covariance[:, 0, 1] = expected_covariance[:, 1, 0] = quantized_components[:, 1]
    expected_covariance[:, 0, 2] = expected_covariance[:, 2, 0] = quantized_components[:, 2]
    expected_covariance[:, 1, 1] = quantized_components[:, 3]
    expected_covariance[:, 1, 2] = expected_covariance[:, 2, 1] = quantized_components[:, 4]
    expected_covariance[:, 2, 2] = quantized_components[:, 5]
    np.testing.assert_allclose(actual_covariance, expected_covariance, rtol=2e-5, atol=2e-7)

    sh0 = np.stack((vertices["f_dc_0"], vertices["f_dc_1"], vertices["f_dc_2"]), axis=1)
    actual_srgb = sh0 * _SH0_COEFFICIENT + 0.5
    linear = rgba[:, :3].astype(np.float64) / 255.0
    expected_srgb = np.where(
        linear <= 0.0031308,
        linear * 12.92,
        1.055 * linear ** (1.0 / 2.4) - 0.055,
    )
    np.testing.assert_allclose(actual_srgb, expected_srgb, atol=1e-7)

    alpha = np.clip(rgba[:, 3].astype(np.float64) / 255.0, 0.5 / 255.0, 254.5 / 255.0)
    expected_logits = np.log(alpha) - np.log1p(-alpha)
    np.testing.assert_allclose(vertices["opacity"], expected_logits, rtol=1e-6)
    assert np.all(np.isfinite(vertices["opacity"]))

    np.testing.assert_array_equal(elements["extrinsic"]["extrinsic"], np.eye(4).ravel())
    np.testing.assert_array_equal(elements["image_size"]["image_size"], (640, 480))
    np.testing.assert_array_equal(elements["frame"]["frame"], (1, len(means)))
    np.testing.assert_array_equal(elements["color_space"]["color_space"], (0,))
    np.testing.assert_array_equal(elements["version"]["version"], (1, 5, 0))
    intrinsic = elements["intrinsic"]["intrinsic"].reshape(3, 3)
    np.testing.assert_array_equal(
        intrinsic,
        np.asarray(((700.5, 0, 320), (0, 700.5, 240), (0, 0, 1)), dtype=np.float32),
    )
    expected_disparity = np.quantile(
        1.0 / means.astype(np.float16)[:, 2].astype(np.float32), (0.1, 0.9)
    )
    np.testing.assert_allclose(elements["disparity"]["disparity"], expected_disparity)


def test_converter_is_atomic_when_scene_contains_non_finite_covariance(tmp_path: Path) -> None:
    """A failed conversion leaves an existing target intact and removes its temp file."""
    source = tmp_path / "invalid.sharpbin"
    target = tmp_path / "existing.ply"
    means = np.asarray(((0.0, 0.0, 1.0),))
    covariance = np.full((1, 3, 3), np.inf)
    rgba = np.asarray(((1, 2, 3, 4),), dtype=np.uint8)
    _write_scene(source, means, covariance, rgba)
    target.write_bytes(b"keep me")

    with pytest.raises(ValueError, match="non-finite covariance"):
        convert_sharpbin_to_ply(source, target, chunk_size=1)

    assert target.read_bytes() == b"keep me"
    assert list(tmp_path.glob(".*.tmp")) == []


@pytest.mark.parametrize("chunk_size", (0, -1, 1.5))
def test_converter_rejects_invalid_chunk_size(tmp_path: Path, chunk_size: object) -> None:
    """Chunk sizing must preserve a positive integral memory bound."""
    source = tmp_path / "scene.sharpbin"
    _synthetic_scene(source)

    with pytest.raises(ValueError, match="positive integer"):
        convert_sharpbin_to_ply(source, tmp_path / "scene.ply", chunk_size=chunk_size)
