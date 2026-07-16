"""Tests for result-preserving inference memory optimizations."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from sharp.models.encoders.spn_encoder import SlidingPyramidNetwork, split
from sharp.models.inference import (
    load_inference_checkpoint,
    load_inference_state_dict,
    prepare_predictor_for_inference,
)
from sharp.models.monodepth import MonodepthWithEncodingAdaptor
from sharp.models.predictor import DepthAlignment


class _DeterministicViT(nn.Module):
    """Small ViT-shaped test double with no cross-batch operations."""

    dim_in = 3
    embed_dim = 2

    def __init__(self, intermediate_features_ids: list[int] | None):
        super().__init__()
        self.intermediate_features_ids = intermediate_features_ids
        self.head = nn.Linear(2, 3)
        self.batch_sizes: list[int] = []

    def internal_resolution(self) -> int:
        """Return a small synthetic patch resolution."""
        return 16

    def reshape_feature(self, feature: torch.Tensor) -> torch.Tensor:
        """The test double already emits image-shaped features."""
        return feature

    def set_grad_checkpointing(self, is_enabled: bool) -> None:
        """Match the production encoder interface."""

    def forward(self, image: torch.Tensor):
        """Produce deterministic final and intermediate feature maps."""
        self.batch_sizes.append(image.shape[0])
        feature = torch.nn.functional.interpolate(
            image.mean(dim=1, keepdim=True),
            size=(24, 24),
            mode="bilinear",
            align_corners=False,
        ).repeat(1, 2, 1, 1)
        intermediate = {}
        if self.intermediate_features_ids is not None:
            intermediate = {
                feature_id: feature + float(feature_id)
                for feature_id in self.intermediate_features_ids
            }
        return feature, intermediate


class _FirstChannels(nn.Module):
    """Test replacement for the learned low-resolution fusion layer."""

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        """Return the first encoder's channels."""
        return value[:, :2]


def _small_spn() -> SlidingPyramidNetwork:
    patch_encoder = _DeterministicViT([5, 11])
    image_encoder = _DeterministicViT(None)
    encoder = SlidingPyramidNetwork(
        dims_encoder=[2, 2, 2, 2, 2],
        patch_encoder=patch_encoder,
        image_encoder=image_encoder,
        use_patch_overlap=True,
    )
    encoder.upsample_latent0 = nn.Identity()
    encoder.upsample_latent1 = nn.Identity()
    encoder.upsample0 = nn.Identity()
    encoder.upsample1 = nn.Identity()
    encoder.upsample2 = nn.Identity()
    encoder.upsample_lowres = nn.Identity()
    encoder.fuse_lowres = _FirstChannels()
    return encoder


def test_patch_microbatch_preserves_overlapping_batch_output() -> None:
    """Streaming preserves all 35 patches per image and their original ordering."""
    torch.manual_seed(7)
    image = torch.randn(2, 3, 64, 64)
    encoder = _small_spn().eval()

    encoder.set_patch_encoder_batch_size(None)
    expected = encoder(image)

    patch_encoder = encoder.patch_encoder
    patch_encoder.batch_sizes.clear()
    encoder.set_patch_encoder_batch_size(4)
    actual = encoder(image)

    assert sum(patch_encoder.batch_sizes) == 2 * 35
    assert max(patch_encoder.batch_sizes) == 4
    assert len(patch_encoder.batch_sizes) == math.ceil((2 * 35) / 4)
    assert encoder.use_patch_overlap is True
    for expected_feature, actual_feature in zip(expected, actual):
        torch.testing.assert_close(actual_feature, expected_feature, rtol=0, atol=0)


def test_staged_encoder_outputs_preserve_all_35_tile_features() -> None:
    """Sequential Core ML stages reproduce the ordinary overlapping SPN neck."""
    torch.manual_seed(9)
    image = torch.randn(1, 3, 64, 64)
    encoder = _small_spn().eval()
    expected = encoder(image)

    x0, x1, x2 = encoder._create_pyramid(image)
    patches = torch.cat(
        (
            split(x0, overlap_ratio=0.25, patch_size=encoder.patch_size),
            split(x1, overlap_ratio=0.5, patch_size=encoder.patch_size),
            x2,
        ),
        dim=0,
    )
    patch_encoding, intermediate = encoder.patch_encoder(patches)
    latent0 = encoder.patch_encoder.reshape_feature(intermediate[5])
    latent1 = encoder.patch_encoder.reshape_feature(intermediate[11])
    image_encoding, _ = encoder.image_encoder(x2)

    actual = encoder.forward_from_encoder_outputs(
        patch_encoding,
        latent0,
        latent1,
        image_encoding,
    )

    assert patches.shape[0] == 35
    for actual_feature, expected_feature in zip(actual, expected):
        torch.testing.assert_close(actual_feature, expected_feature, rtol=0, atol=0)


class _Backbone(nn.Module):
    """Tiny backbone containing retained body and dead classifier weights."""

    def __init__(self):
        super().__init__()
        self.body = nn.Linear(2, 2)
        self.head = nn.Linear(2, 4)


class _InferenceEncoder(nn.Module):
    """Tiny SPN-shaped module for checkpoint loading tests."""

    def __init__(self, overlap: bool = True):
        super().__init__()
        self.patch_encoder = _Backbone()
        self.image_encoder = _Backbone()
        self.use_patch_overlap = overlap
        self.patch_encoder_batch_size = None

    def set_patch_encoder_batch_size(self, batch_size: int | None) -> None:
        """Store the requested synthetic microbatch size."""
        self.patch_encoder_batch_size = batch_size


class _FakePredictor(nn.Module):
    """Minimal module tree matching published SHARP state-dict prefixes."""

    def __init__(self, overlap: bool = True):
        super().__init__()
        self.retained = nn.Linear(2, 2)
        self.monodepth_model = nn.Module()
        self.monodepth_model.monodepth_predictor = nn.Module()
        self.monodepth_model.monodepth_predictor.encoder = _InferenceEncoder(overlap)
        self.depth_alignment = DepthAlignment(nn.Linear(2, 2))


def test_inference_loader_strips_only_dead_weights_and_loads_strictly() -> None:
    """Full checkpoints load after matching dead modules and keys are removed."""
    source = _FakePredictor()
    state_dict = source.state_dict()
    target = _FakePredictor()

    incompatible = load_inference_state_dict(
        target,
        state_dict,
        patch_encoder_batch_size=4,
        assign=False,
        apply_algebraic_optimizations=False,
    )

    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []
    assert all(".head." not in key for key in state_dict)
    assert all(not key.startswith("depth_alignment.scale_map_estimator.") for key in state_dict)
    encoder = target.monodepth_model.monodepth_predictor.encoder
    assert isinstance(encoder.patch_encoder.head, nn.Identity)
    assert isinstance(encoder.image_encoder.head, nn.Identity)
    assert target.depth_alignment.scale_map_estimator is None
    assert encoder.patch_encoder_batch_size == 4
    assert encoder.use_patch_overlap is True
    torch.testing.assert_close(target.retained.weight, source.retained.weight)


def test_inference_preparation_refuses_non_overlapping_model() -> None:
    """The optimization API can never silently select the 21-patch path."""
    with pytest.raises(ValueError, match="use_patch_overlap must remain True"):
        prepare_predictor_for_inference(_FakePredictor(overlap=False))


def test_local_inference_checkpoint_is_memory_mapped(tmp_path) -> None:
    """The low-peak loader reads an existing checkpoint without a web download."""
    path = tmp_path / "small.pt"
    expected = torch.arange(8, dtype=torch.float32)
    torch.save({"value": expected}, path)

    loaded = load_inference_checkpoint(path, "https://invalid.example/unused.pt")

    torch.testing.assert_close(loaded["value"], expected)


class _FeatureEncoder(nn.Module):
    """Small encoder returning two decoder inputs and one distillation feature."""

    dims_encoder = [1, 1]

    def forward(self, image: torch.Tensor) -> list[torch.Tensor]:
        """Return deterministic feature references."""
        return [image + 1, image + 2, image + 3]


class _FeatureDecoder(nn.Module):
    """Small decoder used to compare full and inference-only outputs."""

    dim_out = 1

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        """Fuse the two encoder levels."""
        return features[0] + features[1]


class _MonodepthPredictor(nn.Module):
    """Minimal monodepth predictor consumed by the adaptor."""

    def __init__(self):
        super().__init__()
        self.normalizer = nn.Identity()
        self.encoder = _FeatureEncoder()
        self.decoder = _FeatureDecoder()
        self.head = nn.Identity()


def test_monodepth_inference_output_drops_duplicate_feature_references() -> None:
    """Inference returns only disparity and Gaussian-decoder feature inputs."""
    adaptor = MonodepthWithEncodingAdaptor(
        monodepth_predictor=_MonodepthPredictor(),
        return_encoder_features=True,
        return_decoder_features=False,
        num_monodepth_layers=2,
        sorting_monodepth=False,
    )
    image = torch.randn(1, 1, 4, 4)

    full_output = adaptor(image)
    inference_output = adaptor.forward_inference(image)
    staged_output = adaptor.forward_inference_from_encoder_outputs(
        adaptor.monodepth_predictor.encoder(image)
    )

    assert inference_output._fields == ("disparity", "output_features")
    torch.testing.assert_close(inference_output.disparity, full_output.disparity)
    assert len(inference_output.output_features) == len(full_output.output_features)
    for inference_feature, full_feature in zip(
        inference_output.output_features, full_output.output_features
    ):
        torch.testing.assert_close(inference_feature, full_feature)
    torch.testing.assert_close(staged_output.disparity, inference_output.disparity)
    for staged_feature, inference_feature in zip(
        staged_output.output_features,
        inference_output.output_features,
    ):
        torch.testing.assert_close(staged_feature, inference_feature)
