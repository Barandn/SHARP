"""Small-model checks for the staged Core ML tensor interfaces."""

import torch

from sharp.models.encoders.vit_encoder import TimmViT
from sharp.models.presets.vit import ViTConfig
from sharp.utils.gaussians import Gaussians3D, compose_covariance_matrices
from tools.export_coreml import (
    ImageEncoderCoreMLWrapper,
    PatchEncoderCoreMLWrapper,
    PyramidCoreMLWrapper,
    _mobile_gaussian_bundle,
)


def _tiny_vit(intermediate_features_ids: list[int] | None) -> TimmViT:
    return TimmViT(
        ViTConfig(
            in_chans=3,
            embed_dim=32,
            depth=2,
            num_heads=4,
            init_values=1e-5,
            img_size=32,
            patch_size=8,
            num_classes=0,
            intermediate_features_ids=intermediate_features_ids,
        )
    ).eval()


def test_patch_encoder_stage_exports_one_bundled_spatial_feature() -> None:
    wrapper = PatchEncoderCoreMLWrapper(_tiny_vit([0, 1])).eval()
    example = (torch.randn(1, 3, 32, 32),)

    outputs = wrapper(*example)
    exported = torch.export.export(wrapper, example, strict=False)

    assert outputs.shape == (1, 96, 4, 4)
    assert exported is not None


def test_image_encoder_stage_exports_one_spatial_feature() -> None:
    wrapper = ImageEncoderCoreMLWrapper(_tiny_vit(None)).eval()
    example = (torch.randn(1, 3, 32, 32),)

    output = wrapper(*example)
    exported = torch.export.export(wrapper, example, strict=False)

    assert output.shape == (1, 32, 4, 4)
    assert exported is not None


def test_pyramid_stage_keeps_exact_25_plus_9_plus_1_overlap_order() -> None:
    wrapper = PyramidCoreMLWrapper(patch_size=16).eval()
    image = torch.rand(1, 3, 64, 64)

    patches = wrapper(image)
    traced = torch.jit.trace(wrapper, (image,), strict=False)

    assert patches.shape == (35, 3, 16, 16)
    expected_low = torch.nn.functional.interpolate(
        image.mul(2).sub(1),
        scale_factor=0.25,
        mode="bilinear",
        align_corners=False,
    )
    torch.testing.assert_close(patches[-1:], expected_low)
    assert traced is not None


def test_coreml_gaussian_bundle_contains_mean_covariance_rgba_order() -> None:
    quaternions = torch.nn.functional.normalize(torch.randn(1, 5, 4), dim=-1)
    gaussians = Gaussians3D(
        mean_vectors=torch.randn(1, 5, 3),
        singular_values=torch.rand(1, 5, 3) + 0.1,
        quaternions=quaternions,
        colors=torch.rand(1, 5, 3),
        opacities=torch.rand(1, 5),
    )

    bundle = _mobile_gaussian_bundle(gaussians)
    covariance = compose_covariance_matrices(quaternions, gaussians.singular_values)

    assert bundle.shape == (1, 5, 13)
    torch.testing.assert_close(bundle[..., :3], gaussians.mean_vectors)
    torch.testing.assert_close(bundle[..., 3], covariance[..., 0, 0])
    torch.testing.assert_close(bundle[..., 4], covariance[..., 0, 1])
    torch.testing.assert_close(bundle[..., 8], covariance[..., 2, 2])
    torch.testing.assert_close(bundle[..., 9:12], gaussians.colors)
    torch.testing.assert_close(bundle[..., 12], gaussians.opacities)
