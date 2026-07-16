"""SVD-free and compact Gaussian scene representations for mobile runtimes.

SHARP predicts a quaternion and three singular values for compatibility with
general 3D Gaussian renderers.  After an affine camera transform the existing
PLY path turns those values into a covariance and decomposes the covariance
again with a CPU/float64 SVD.  A renderer ultimately needs the covariance, so
the mobile representation stores its six unique components directly.
"""

from __future__ import annotations

from pathlib import Path
import struct
from typing import NamedTuple

import numpy as np
import torch

from sharp.utils.gaussians import Gaussians3D, compose_covariance_matrices

_BINARY_MAGIC = b"SHARPM01"
_BINARY_VERSION = 1
_BINARY_HEADER = struct.Struct("<8sIIIIf")


class GaussianCovarianceScene(NamedTuple):
    """A Gaussian scene using symmetric covariance components.

    ``covariance_components`` uses the order ``xx, xy, xz, yy, yz, zz``.
    Tensors retain a leading batch dimension, matching :class:`Gaussians3D`.
    """

    mean_vectors: torch.Tensor
    covariance_components: torch.Tensor
    colors: torch.Tensor
    opacities: torch.Tensor


class PackedGaussianScene(NamedTuple):
    """Structure-of-arrays layout intended for direct GPU upload.

    Geometry is normally float16 and appearance is UNORM8.  With the default
    configuration the payload is 22 bytes per Gaussian: three means, six
    covariance components, RGB, and opacity.  Keeping arrays separate avoids
    imposing a per-record alignment requirement on the renderer.
    """

    mean_vectors: torch.Tensor
    covariance_components: torch.Tensor
    rgba: torch.Tensor

    @property
    def nbytes(self) -> int:
        """Return the tensor payload size in bytes."""
        return sum(tensor.numel() * tensor.element_size() for tensor in self)

    @property
    def bytes_per_gaussian(self) -> float:
        """Return storage cost per Gaussian, excluding container metadata."""
        num_gaussians = self.mean_vectors.numel() // 3
        return self.nbytes / num_gaussians if num_gaussians else 0.0


class PackedSceneMetadata(NamedTuple):
    """Camera metadata stored beside a packed mobile Gaussian scene."""

    focal_length_px: float
    image_shape: tuple[int, int]


def _covariance_matrices_to_components(covariances: torch.Tensor) -> torch.Tensor:
    """Keep the six unique entries of symmetric 3x3 covariance matrices."""
    if covariances.shape[-2:] != (3, 3):
        raise ValueError(f"Expected [..., 3, 3] covariance, got {covariances.shape}")
    return torch.stack(
        (
            covariances[..., 0, 0],
            covariances[..., 0, 1],
            covariances[..., 0, 2],
            covariances[..., 1, 1],
            covariances[..., 1, 2],
            covariances[..., 2, 2],
        ),
        dim=-1,
    )


def covariance_components_to_matrices(components: torch.Tensor) -> torch.Tensor:
    """Expand ``xx, xy, xz, yy, yz, zz`` into symmetric 3x3 matrices."""
    if components.shape[-1] != 6:
        raise ValueError(f"Expected [..., 6] covariance components, got {components.shape}")

    xx, xy, xz, yy, yz, zz = components.unbind(dim=-1)
    row0 = torch.stack((xx, xy, xz), dim=-1)
    row1 = torch.stack((xy, yy, yz), dim=-1)
    row2 = torch.stack((xz, yz, zz), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def gaussian_covariance_scene(
    gaussians: Gaussians3D,
    affine_transform: torch.Tensor | None = None,
) -> GaussianCovarianceScene:
    """Convert Gaussians to means and covariances without an SVD.

    Args:
        gaussians: Predicted Gaussians, usually still in SHARP's NDC space.
        affine_transform: Optional 3x4 or 4x4 transform.  Means and covariances
            are transformed directly as ``A mu + t`` and ``A Sigma A^T``.

    Returns:
        A covariance scene suitable for a renderer that accepts covariance
        matrices directly.
    """
    means = gaussians.mean_vectors
    covariances = compose_covariance_matrices(
        gaussians.quaternions,
        gaussians.singular_values,
    )

    if affine_transform is not None:
        if affine_transform.shape[-2:] not in ((3, 4), (4, 4)):
            raise ValueError(
                "affine_transform must end in [3, 4] or [4, 4], "
                f"received {affine_transform.shape}"
            )
        linear = affine_transform[..., :3, :3]
        offset = affine_transform[..., :3, 3]
        means = means @ linear.transpose(-1, -2) + offset[..., None, :]
        covariances = linear @ covariances @ linear.transpose(-1, -2)

    return GaussianCovarianceScene(
        mean_vectors=means,
        covariance_components=_covariance_matrices_to_components(covariances),
        colors=gaussians.colors,
        opacities=gaussians.opacities,
    )


def pack_gaussian_scene(
    scene: GaussianCovarianceScene,
    geometry_dtype: torch.dtype = torch.float16,
) -> PackedGaussianScene:
    """Pack a covariance scene as FP geometry and UNORM8 appearance.

    This is a post-training storage conversion.  Geometry precision can be set
    to float32 for a golden reference or float16 for the 22-byte mobile layout.
    RGB and opacity are clamped to their physical range before round-to-nearest
    UNORM8 conversion.
    """
    if geometry_dtype not in (torch.float16, torch.float32):
        raise ValueError("geometry_dtype must be torch.float16 or torch.float32")

    rgba = torch.cat((scene.colors, scene.opacities[..., None]), dim=-1)
    rgba = torch.round(rgba.clamp(0.0, 1.0) * 255.0).to(torch.uint8)
    return PackedGaussianScene(
        mean_vectors=scene.mean_vectors.to(dtype=geometry_dtype).contiguous(),
        covariance_components=scene.covariance_components.to(dtype=geometry_dtype).contiguous(),
        rgba=rgba.contiguous(),
    )


def save_packed_gaussian_scene(
    scene: PackedGaussianScene,
    path: Path,
    focal_length_px: float,
    image_shape: tuple[int, int],
) -> None:
    """Save the structure-of-arrays mobile payload without PLY expansion.

    The NPZ container is deliberately uncompressed: its arrays are already
    tightly quantized, it can be memory-mapped after extraction by an app build
    step, and writing it does not create a second large compression workspace.
    ``image_shape`` follows the repository convention ``(height, width)``.
    """
    if path.suffix != ".npz":
        raise ValueError("Packed mobile scene path must use the .npz suffix")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        mean_vectors=scene.mean_vectors.detach().cpu().numpy(),
        covariance_components=scene.covariance_components.detach().cpu().numpy(),
        rgba=scene.rgba.detach().cpu().numpy(),
        focal_length_px=np.asarray(focal_length_px, dtype=np.float32),
        image_shape=np.asarray(image_shape, dtype=np.int32),
    )


def load_packed_gaussian_scene(
    path: Path,
) -> tuple[PackedGaussianScene, PackedSceneMetadata]:
    """Load a packed scene and validate its mobile buffer contract."""
    with np.load(path, allow_pickle=False) as archive:
        means = torch.from_numpy(archive["mean_vectors"].copy())
        covariances = torch.from_numpy(archive["covariance_components"].copy())
        rgba = torch.from_numpy(archive["rgba"].copy())
        focal_length_px = float(archive["focal_length_px"])
        stored_shape = archive["image_shape"].tolist()

    if means.dtype != torch.float16 or covariances.dtype != torch.float16:
        raise ValueError("Packed scene geometry must be float16")
    if rgba.dtype != torch.uint8:
        raise ValueError("Packed scene appearance must be uint8")
    if means.shape[:-1] != covariances.shape[:-1] or means.shape[:-1] != rgba.shape[:-1]:
        raise ValueError("Packed scene arrays must contain the same Gaussian grid")
    if means.shape[-1] != 3 or covariances.shape[-1] != 6 or rgba.shape[-1] != 4:
        raise ValueError("Packed scene arrays do not match the 3/6/4 channel contract")

    return (
        PackedGaussianScene(means, covariances, rgba),
        PackedSceneMetadata(focal_length_px, (int(stored_shape[0]), int(stored_shape[1]))),
    )


def save_packed_gaussian_scene_binary(
    scene: PackedGaussianScene,
    path: Path,
    focal_length_px: float,
    image_shape: tuple[int, int],
) -> None:
    """Write the native Swift/mobile binary scene contract.

    Layout is a 28-byte little-endian header followed by three contiguous arrays:
    FP16 means `[N,3]`, FP16 covariance `[N,6]`, and UInt8 RGBA `[N,4]`.
    """
    if scene.mean_vectors.dtype != torch.float16:
        raise ValueError("Binary scene means must be float16")
    if scene.covariance_components.dtype != torch.float16:
        raise ValueError("Binary scene covariance must be float16")
    if scene.rgba.dtype != torch.uint8:
        raise ValueError("Binary scene RGBA must be uint8")
    if scene.mean_vectors.shape[0] != 1:
        raise ValueError("Binary scene format currently supports batch size one")
    count = scene.mean_vectors.shape[1]
    height, width = image_shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(
            _BINARY_HEADER.pack(
                _BINARY_MAGIC,
                _BINARY_VERSION,
                count,
                height,
                width,
                focal_length_px,
            )
        )
        for tensor in scene:
            stream.write(tensor.detach().cpu().contiguous().numpy().tobytes())


def load_packed_gaussian_scene_binary(
    path: Path,
) -> tuple[PackedGaussianScene, PackedSceneMetadata]:
    """Load and validate a native Swift/mobile binary scene."""
    with path.open("rb") as stream:
        header = stream.read(_BINARY_HEADER.size)
        if len(header) != _BINARY_HEADER.size:
            raise ValueError("Packed scene header is truncated")
        magic, version, count, height, width, focal_length_px = _BINARY_HEADER.unpack(header)
        if magic != _BINARY_MAGIC or version != _BINARY_VERSION:
            raise ValueError("Unsupported packed scene format")
        payload = stream.read()

    expected_bytes = count * 22
    if len(payload) != expected_bytes:
        raise ValueError(
            f"Packed scene payload has {len(payload)} bytes; expected {expected_bytes}"
        )
    means_bytes = count * 3 * 2
    covariance_bytes = count * 6 * 2
    means = np.frombuffer(payload, dtype="<f2", count=count * 3, offset=0).copy()
    covariance = np.frombuffer(
        payload,
        dtype="<f2",
        count=count * 6,
        offset=means_bytes,
    ).copy()
    rgba = np.frombuffer(
        payload,
        dtype=np.uint8,
        count=count * 4,
        offset=means_bytes + covariance_bytes,
    ).copy()
    return (
        PackedGaussianScene(
            torch.from_numpy(means.reshape(1, count, 3)),
            torch.from_numpy(covariance.reshape(1, count, 6)),
            torch.from_numpy(rgba.reshape(1, count, 4)),
        ),
        PackedSceneMetadata(float(focal_length_px), (height, width)),
    )
