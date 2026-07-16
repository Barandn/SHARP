"""Low-memory conversion from native Core ML SHARP scenes to SHARP PLY files.

The native runner deliberately writes covariance matrices so inference does not
need an expensive covariance decomposition.  Browser viewers generally expect
the conventional scale-and-quaternion PLY representation, however.  This module
bridges those formats in bounded chunks and intentionally depends only on NumPy
and the Python standard library; importing it never initializes PyTorch.
"""

from __future__ import annotations

import math
import operator
import struct
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_BINARY_MAGIC = b"SHARPM01"
_BINARY_VERSION = 1
_BINARY_HEADER = struct.Struct("<8sIIIIf")
_BYTES_PER_GAUSSIAN = 22
_SH0_COEFFICIENT = math.sqrt(1.0 / (4.0 * math.pi))
_EIGENVALUE_EPSILON = float(np.finfo(np.float32).tiny)
_ALPHA_EPSILON = 0.5 / 255.0

_VERTEX_PROPERTIES = (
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
)


@dataclass(frozen=True)
class SharpBinMetadata:
    """Validated metadata stored in a native ``SHARPM01`` scene header."""

    count: int
    height: int
    width: int
    focal_length_px: float

    @property
    def num_gaussians(self) -> int:
        """Return the Gaussian count using the descriptive compatibility name."""
        return self.count

    @property
    def image_shape(self) -> tuple[int, int]:
        """Return the image shape in repository-standard ``(height, width)`` order."""
        return (self.height, self.width)


def read_sharpbin_metadata(path: Path) -> SharpBinMetadata:
    """Read and validate a native Core ML scene header and payload length."""
    path = Path(path)
    try:
        file_size = path.stat().st_size
        with path.open("rb") as stream:
            header = stream.read(_BINARY_HEADER.size)
    except OSError as exc:
        raise ValueError(f"Could not read packed SHARP scene {path}: {exc}") from exc

    if len(header) != _BINARY_HEADER.size:
        raise ValueError(f"Packed SHARP scene header is truncated: {path}")

    magic, version, count, height, width, focal_length_px = _BINARY_HEADER.unpack(header)
    if magic != _BINARY_MAGIC:
        raise ValueError(f"Packed SHARP scene has invalid magic bytes: {path}")
    if version != _BINARY_VERSION:
        raise ValueError(f"Unsupported packed SHARP scene version {version}")
    if count == 0:
        raise ValueError("Packed SHARP scene contains no Gaussians")
    if height == 0 or width == 0:
        raise ValueError(f"Packed SHARP scene has invalid image size {width}x{height}")
    if not math.isfinite(focal_length_px) or focal_length_px <= 0:
        raise ValueError(f"Packed SHARP scene has invalid focal length {focal_length_px}")

    expected_size = _BINARY_HEADER.size + count * _BYTES_PER_GAUSSIAN
    if file_size != expected_size:
        raise ValueError(
            f"Packed SHARP scene has {file_size} bytes; expected exactly {expected_size}"
        )

    return SharpBinMetadata(
        count=count,
        height=height,
        width=width,
        focal_length_px=float(focal_length_px),
    )


def _scene_arrays(
    path: Path, metadata: SharpBinMetadata
) -> tuple[np.memmap, np.memmap, np.memmap]:
    count = metadata.num_gaussians
    means_offset = _BINARY_HEADER.size
    covariance_offset = means_offset + count * 3 * 2
    rgba_offset = covariance_offset + count * 6 * 2
    means = np.memmap(path, dtype="<f2", mode="r", offset=means_offset, shape=(count, 3))
    covariances = np.memmap(
        path,
        dtype="<f2",
        mode="r",
        offset=covariance_offset,
        shape=(count, 6),
    )
    rgba = np.memmap(path, dtype=np.uint8, mode="r", offset=rgba_offset, shape=(count, 4))
    return means, covariances, rgba


def _covariance_matrices(components: np.ndarray) -> np.ndarray:
    """Expand ``xx, xy, xz, yy, yz, zz`` components into symmetric matrices."""
    matrices = np.empty((len(components), 3, 3), dtype=np.float64)
    matrices[:, 0, 0] = components[:, 0]
    matrices[:, 0, 1] = matrices[:, 1, 0] = components[:, 1]
    matrices[:, 0, 2] = matrices[:, 2, 0] = components[:, 2]
    matrices[:, 1, 1] = components[:, 3]
    matrices[:, 1, 2] = matrices[:, 2, 1] = components[:, 4]
    matrices[:, 2, 2] = components[:, 5]
    return matrices


def _rotation_matrices_to_wxyz(matrices: np.ndarray) -> np.ndarray:
    """Convert proper rotation matrices to normalized ``w, x, y, z`` quaternions."""
    r00 = matrices[:, 0, 0]
    r01 = matrices[:, 0, 1]
    r02 = matrices[:, 0, 2]
    r10 = matrices[:, 1, 0]
    r11 = matrices[:, 1, 1]
    r12 = matrices[:, 1, 2]
    r20 = matrices[:, 2, 0]
    r21 = matrices[:, 2, 1]
    r22 = matrices[:, 2, 2]

    roots = np.sqrt(
        np.maximum(
            np.stack(
                (
                    1.0 + r00 + r11 + r22,
                    1.0 + r00 - r11 - r22,
                    1.0 - r00 + r11 - r22,
                    1.0 - r00 - r11 + r22,
                ),
                axis=1,
            ),
            0.0,
        )
    )
    choices = np.argmax(roots, axis=1)
    quaternions = np.empty((len(matrices), 4), dtype=np.float64)

    for choice in range(4):
        selected = choices == choice
        if not np.any(selected):
            continue
        root = roots[selected, choice]
        denominator = 2.0 * root
        if choice == 0:
            quaternions[selected, 0] = 0.5 * root
            quaternions[selected, 1] = (r21[selected] - r12[selected]) / denominator
            quaternions[selected, 2] = (r02[selected] - r20[selected]) / denominator
            quaternions[selected, 3] = (r10[selected] - r01[selected]) / denominator
        elif choice == 1:
            quaternions[selected, 0] = (r21[selected] - r12[selected]) / denominator
            quaternions[selected, 1] = 0.5 * root
            quaternions[selected, 2] = (r01[selected] + r10[selected]) / denominator
            quaternions[selected, 3] = (r02[selected] + r20[selected]) / denominator
        elif choice == 2:
            quaternions[selected, 0] = (r02[selected] - r20[selected]) / denominator
            quaternions[selected, 1] = (r01[selected] + r10[selected]) / denominator
            quaternions[selected, 2] = 0.5 * root
            quaternions[selected, 3] = (r12[selected] + r21[selected]) / denominator
        else:
            quaternions[selected, 0] = (r10[selected] - r01[selected]) / denominator
            quaternions[selected, 1] = (r02[selected] + r20[selected]) / denominator
            quaternions[selected, 2] = (r12[selected] + r21[selected]) / denominator
            quaternions[selected, 3] = 0.5 * root

    norms = np.linalg.norm(quaternions, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0):
        raise ValueError("Covariance eigensystem produced an invalid rotation")
    quaternions /= norms
    # q and -q encode the same rotation.  Canonicalizing w makes output stable.
    quaternions[quaternions[:, 0] < 0] *= -1.0
    return quaternions


def _decompose_covariances(components: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    matrices = _covariance_matrices(components)
    if not np.all(np.isfinite(matrices)):
        raise ValueError("Packed SHARP scene contains non-finite covariance values")

    eigenvalues, rotations = np.linalg.eigh(matrices)
    # NumPy returns ascending eigenvalues.  SHARP PLY convention follows the
    # descending order returned by the reference covariance SVD.
    eigenvalues = eigenvalues[:, ::-1]
    rotations = rotations[:, :, ::-1]

    determinants = np.einsum(
        "ij,ij->i",
        rotations[:, :, 0],
        np.cross(rotations[:, :, 1], rotations[:, :, 2]),
    )
    reflected = determinants < 0
    rotations[reflected, :, -1] *= -1.0

    eigenvalues = np.maximum(eigenvalues, _EIGENVALUE_EPSILON)
    log_scales = 0.5 * np.log(eigenvalues)
    quaternions = _rotation_matrices_to_wxyz(rotations)
    return log_scales, quaternions


def _linear_rgb_to_sh0(rgb_u8: np.ndarray) -> np.ndarray:
    linear = rgb_u8.astype(np.float64) / 255.0
    srgb = np.where(
        linear <= 0.0031308,
        linear * 12.92,
        1.055 * np.power(linear, 1.0 / 2.4) - 0.055,
    )
    return (srgb - 0.5) / _SH0_COEFFICIENT


def _alpha_to_logit(alpha_u8: np.ndarray) -> np.ndarray:
    alpha = alpha_u8.astype(np.float64) / 255.0
    alpha = np.clip(alpha, _ALPHA_EPSILON, 1.0 - _ALPHA_EPSILON)
    return np.log(alpha) - np.log1p(-alpha)


def _ply_header(num_gaussians: int) -> bytes:
    lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {num_gaussians}",
        *(f"property float {name}" for name in _VERTEX_PROPERTIES),
        "element extrinsic 16",
        "property float extrinsic",
        "element intrinsic 9",
        "property float intrinsic",
        "element image_size 2",
        "property uint image_size",
        "element frame 2",
        "property int frame",
        "element disparity 2",
        "property float disparity",
        "element color_space 1",
        "property uchar color_space",
        "element version 3",
        "property uchar version",
        "end_header",
        "",
    ]
    return "\n".join(lines).encode("ascii")


def _disparity_quantiles(means: np.memmap) -> np.ndarray:
    z_values = np.asarray(means[:, 2], dtype=np.float32)
    if not np.all(np.isfinite(z_values)) or np.any(z_values == 0):
        raise ValueError("Packed SHARP scene contains invalid Gaussian depths")
    disparity = np.reciprocal(z_values)
    quantiles = np.quantile(disparity, (0.1, 0.9))
    if not np.all(np.isfinite(quantiles)):
        raise ValueError("Packed SHARP scene produced non-finite disparity metadata")
    return np.asarray(quantiles, dtype="<f4")


def _write_ply_metadata(
    stream, metadata: SharpBinMetadata, disparity_quantiles: np.ndarray
) -> None:
    intrinsic = np.asarray(
        (
            metadata.focal_length_px,
            0.0,
            metadata.width * 0.5,
            0.0,
            metadata.focal_length_px,
            metadata.height * 0.5,
            0.0,
            0.0,
            1.0,
        ),
        dtype="<f4",
    )
    stream.write(np.eye(4, dtype="<f4").tobytes())
    stream.write(intrinsic.tobytes())
    stream.write(np.asarray((metadata.width, metadata.height), dtype="<u4").tobytes())
    stream.write(np.asarray((1, metadata.num_gaussians), dtype="<i4").tobytes())
    stream.write(disparity_quantiles.tobytes())
    stream.write(np.asarray((0,), dtype=np.uint8).tobytes())
    stream.write(np.asarray((1, 5, 0), dtype=np.uint8).tobytes())


def convert_sharpbin_to_ply(
    input_path: Path,
    output_path: Path,
    *,
    chunk_size: int = 16_384,
) -> SharpBinMetadata:
    """Convert a native covariance scene to binary little-endian SHARP PLY.

    Conversion is atomic and the largest working arrays are bounded by
    ``chunk_size``.  The returned metadata comes from the fully validated input
    header and can be passed directly to the web viewer response.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    try:
        chunk_size = operator.index(chunk_size)
    except TypeError as exc:
        raise ValueError("chunk_size must be a positive integer") from exc
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input SHARPM01 and output PLY paths must be different")

    metadata = read_sharpbin_metadata(input_path)
    means, covariance, rgba = _scene_arrays(input_path, metadata)
    disparity_quantiles = _disparity_quantiles(means)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex}.tmp")

    try:
        with temporary_path.open("xb") as stream:
            stream.write(_ply_header(metadata.num_gaussians))
            for start in range(0, metadata.num_gaussians, chunk_size):
                stop = min(start + chunk_size, metadata.num_gaussians)
                chunk_means = np.asarray(means[start:stop], dtype=np.float32)
                if not np.all(np.isfinite(chunk_means)):
                    raise ValueError("Packed SHARP scene contains non-finite Gaussian means")
                log_scales, quaternions = _decompose_covariances(
                    np.asarray(covariance[start:stop], dtype=np.float64)
                )
                chunk_rgba = np.asarray(rgba[start:stop])

                vertices = np.empty((stop - start, len(_VERTEX_PROPERTIES)), dtype="<f4")
                vertices[:, 0:3] = chunk_means
                vertices[:, 3:6] = _linear_rgb_to_sh0(chunk_rgba[:, 0:3])
                vertices[:, 6] = _alpha_to_logit(chunk_rgba[:, 3])
                vertices[:, 7:10] = log_scales
                vertices[:, 10:14] = quaternions
                if not np.all(np.isfinite(vertices)):
                    raise ValueError("Packed SHARP scene conversion produced non-finite vertices")
                stream.write(vertices.tobytes(order="C"))

            _write_ply_metadata(stream, metadata, disparity_quantiles)
        temporary_path.replace(output_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    finally:
        # Release the mmap handles promptly on platforms that lock mapped files.
        del means, covariance, rgba

    return metadata


__all__ = [
    "SharpBinMetadata",
    "convert_sharpbin_to_ply",
    "read_sharpbin_metadata",
]
