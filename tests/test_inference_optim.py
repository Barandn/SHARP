"""Numerical parity tests for algebraic inference rewrites."""

import copy

import torch
from torch import nn

from sharp.models.blocks import FeatureFusionBlock2d
from sharp.models.inference_optim import (
    apply_algebraic_inference_optimizations,
    fuse_disparity_head_upsampling,
    fold_vit_layer_scale,
    fuse_feature_fusion_upsampling,
)
from sharp.models.encoders.vit_encoder import TimmViT
from sharp.models.presets.vit import ViTConfig


def test_feature_fusion_linear_upsampling_preserves_output():
    torch.manual_seed(11)
    original = FeatureFusionBlock2d(8, 5, upsampling_mode="transposed_conv").double().eval()
    optimized = copy.deepcopy(original)
    x0 = torch.randn(2, 8, 4, 4, dtype=torch.float64)
    x1 = torch.randn(2, 8, 4, 4, dtype=torch.float64)

    expected = original(x0, x1)
    assert fuse_feature_fusion_upsampling(optimized) == 1
    actual = optimized(x0, x1)

    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


def test_layer_scale_folding_preserves_vit_output():
    torch.manual_seed(13)
    config = ViTConfig(
        in_chans=3,
        embed_dim=32,
        depth=2,
        num_heads=4,
        init_values=1e-3,
        img_size=32,
        patch_size=8,
        num_classes=0,
        intermediate_features_ids=[0],
    )
    original = TimmViT(config).double().eval()
    optimized = copy.deepcopy(original)
    image = torch.randn(1, 3, 32, 32, dtype=torch.float64)

    expected_output, expected_intermediate = original(image)
    assert fold_vit_layer_scale(optimized) == 4
    actual_output, actual_intermediate = optimized(image)

    torch.testing.assert_close(actual_output, expected_output, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(
        actual_intermediate[0],
        expected_intermediate[0],
        rtol=1e-11,
        atol=1e-11,
    )


def test_default_mobile_rewrites_keep_layer_scale_precision():
    config = ViTConfig(
        in_chans=3,
        embed_dim=32,
        depth=2,
        num_heads=4,
        init_values=1e-5,
        img_size=32,
        patch_size=8,
        num_classes=0,
        intermediate_features_ids=[0],
    )
    model = TimmViT(config).eval()

    stats = apply_algebraic_inference_optimizations(model)

    assert stats["layer_scales"] == 0
    assert not isinstance(model.blocks[0].ls1, nn.Identity)


def test_disparity_upsample_fusion_preserves_edges_and_interior():
    torch.manual_seed(17)
    original = nn.Sequential(
        nn.Conv2d(7, 6, 3, padding=1),
        nn.ConvTranspose2d(6, 6, 2, stride=2, bias=True),
        nn.Conv2d(6, 4, 3, padding=1, bias=True),
        nn.ReLU(),
        nn.Conv2d(4, 2, 1),
    ).double().eval()
    optimized = copy.deepcopy(original)
    image = torch.randn(2, 7, 5, 7, dtype=torch.float64)

    expected = original(image)
    assert fuse_disparity_head_upsampling(optimized)
    actual = optimized(image)

    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)
