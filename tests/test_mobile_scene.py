"""Tests for the SVD-free mobile Gaussian representation."""

import torch

from sharp.mobile import (
    covariance_components_to_matrices,
    gaussian_covariance_scene,
    load_packed_gaussian_scene_binary,
    load_packed_gaussian_scene,
    pack_gaussian_scene,
    save_packed_gaussian_scene,
    save_packed_gaussian_scene_binary,
)
from sharp.utils.gaussians import Gaussians3D, compose_covariance_matrices


def _random_gaussians(num_gaussians: int = 32) -> Gaussians3D:
    generator = torch.Generator().manual_seed(7)
    quaternions = torch.randn(1, num_gaussians, 4, generator=generator)
    return Gaussians3D(
        mean_vectors=torch.randn(1, num_gaussians, 3, generator=generator),
        singular_values=torch.rand(1, num_gaussians, 3, generator=generator) + 0.05,
        quaternions=quaternions,
        colors=torch.rand(1, num_gaussians, 3, generator=generator),
        opacities=torch.rand(1, num_gaussians, generator=generator),
    )


def test_covariance_transform_matches_direct_affine_math():
    gaussians = _random_gaussians()
    transform = torch.tensor(
        [
            [1.2, 0.1, 0.0, 0.3],
            [0.0, 0.8, 0.2, -0.1],
            [0.0, 0.0, 1.5, 0.4],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    scene = gaussian_covariance_scene(gaussians, transform)
    actual_covariance = covariance_components_to_matrices(scene.covariance_components)

    linear = transform[:3, :3]
    offset = transform[:3, 3]
    expected_means = gaussians.mean_vectors @ linear.T + offset
    source_covariance = compose_covariance_matrices(
        gaussians.quaternions,
        gaussians.singular_values,
    )
    expected_covariance = linear @ source_covariance @ linear.T

    torch.testing.assert_close(scene.mean_vectors, expected_means)
    torch.testing.assert_close(actual_covariance, expected_covariance)


def test_default_packed_layout_is_22_bytes_per_gaussian():
    scene = gaussian_covariance_scene(_random_gaussians())
    packed = pack_gaussian_scene(scene)

    assert packed.mean_vectors.dtype == torch.float16
    assert packed.covariance_components.dtype == torch.float16
    assert packed.rgba.dtype == torch.uint8
    assert packed.bytes_per_gaussian == 22.0


def test_unorm8_appearance_error_is_bounded():
    scene = gaussian_covariance_scene(_random_gaussians())
    packed = pack_gaussian_scene(scene, geometry_dtype=torch.float32)
    unpacked_rgba = packed.rgba.float() / 255.0
    expected_rgba = torch.cat((scene.colors, scene.opacities[..., None]), dim=-1)

    assert (unpacked_rgba - expected_rgba).abs().max().item() <= 0.5 / 255.0 + 1e-7


def test_packed_scene_round_trip_preserves_mobile_buffers(tmp_path):
    packed = pack_gaussian_scene(gaussian_covariance_scene(_random_gaussians()))
    path = tmp_path / "scene.sharp.npz"

    save_packed_gaussian_scene(packed, path, 987.5, (720, 1280))
    loaded, metadata = load_packed_gaussian_scene(path)

    assert metadata.focal_length_px == 987.5
    assert metadata.image_shape == (720, 1280)
    for actual, expected in zip(loaded, packed):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_binary_scene_round_trip_has_exact_22_byte_payload(tmp_path):
    packed = pack_gaussian_scene(gaussian_covariance_scene(_random_gaussians()))
    path = tmp_path / "scene.sharpbin"

    save_packed_gaussian_scene_binary(packed, path, 654.25, (480, 640))
    loaded, metadata = load_packed_gaussian_scene_binary(path)

    assert path.stat().st_size == 28 + packed.nbytes
    assert metadata == (654.25, (480, 640))
    for actual, expected in zip(loaded, packed):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
