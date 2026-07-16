"""Memory-efficient helpers for loading the published RGB-only inference model.

For licensing see accompanying LICENSE file.
Copyright (C) 2025 Apple Inc. All Rights Reserved.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import torch
from torch import nn

from .params import PredictorParams
from .predictor import DepthAlignment, RGBGaussianPredictor

LOGGER = logging.getLogger(__name__)

# Neither ViT classifier is called by TimmViT.forward. Depth alignment is a
# training/ground-truth-depth facility and is not called by RGB-only inference.
_UNUSED_INFERENCE_STATE_PREFIXES = (
    "monodepth_model.monodepth_predictor.encoder.patch_encoder.head.",
    "monodepth_model.monodepth_predictor.encoder.image_encoder.head.",
    "depth_alignment.scale_map_estimator.",
)


def _is_unused_inference_key(key: str) -> bool:
    """Return whether a checkpoint entry belongs to an inference-dead module."""
    return key.startswith(_UNUSED_INFERENCE_STATE_PREFIXES)


def strip_unused_inference_weights_(state_dict: MutableMapping[str, Any]) -> tuple[str, ...]:
    """Remove inference-dead weights from a state dictionary in place.

    The trailing underscore is intentional: the input mapping is mutated so large
    classifier tensors can be released before model loading duplicates memory.

    Returns:
        Names of the removed entries.
    """
    removed_keys = tuple(key for key in state_dict if _is_unused_inference_key(key))
    removed_bytes = 0
    for key in removed_keys:
        value = state_dict.pop(key)
        if isinstance(value, torch.Tensor):
            removed_bytes += value.numel() * value.element_size()
    if removed_keys:
        LOGGER.info(
            "Removed %d inference-dead checkpoint entries (%.1f MiB).",
            len(removed_keys),
            removed_bytes / (1024**2),
        )
    return removed_keys


def load_inference_checkpoint(
    checkpoint_path: Path | None,
    default_url: str,
) -> MutableMapping[str, Any]:
    """Load a local/cached checkpoint with memory mapping.

    ``torch.hub.load_state_dict_from_url`` materializes the complete 2.6 GB
    checkpoint in RAM.  Downloading the file first and then using ``mmap=True``
    lets dead tensors be discarded without paging every checkpoint tensor in.
    """
    if checkpoint_path is None:
        filename = Path(urlparse(default_url).path).name
        if not filename:
            raise ValueError(f"Could not derive a checkpoint filename from {default_url}")
        checkpoint_path = Path(torch.hub.get_dir()) / "checkpoints" / filename
        if not checkpoint_path.exists():
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = checkpoint_path.with_name(
                f".{checkpoint_path.name}.{os.getpid()}.download"
            )
            LOGGER.info("Downloading inference checkpoint to %s", checkpoint_path)
            try:
                torch.hub.download_url_to_file(
                    default_url,
                    str(temporary_path),
                    progress=True,
                )
                temporary_path.replace(checkpoint_path)
            finally:
                temporary_path.unlink(missing_ok=True)

    LOGGER.info("Memory-mapping inference checkpoint %s", checkpoint_path)
    return torch.load(
        checkpoint_path,
        weights_only=True,
        mmap=True,
        map_location="cpu",
    )


def prepare_predictor_for_inference(
    predictor: RGBGaussianPredictor,
    patch_encoder_batch_size: int | None = 4,
) -> RGBGaussianPredictor:
    """Strip inference-dead modules and bound patch ViT activation memory.

    This helper deliberately does not change the sliding-pyramid overlap setting.
    It rejects a non-overlapping model to prevent silently changing the published
    SHARP inference geometry.
    """
    encoder = predictor.monodepth_model.monodepth_predictor.encoder
    if not encoder.use_patch_overlap:
        raise ValueError(
            "Inference preparation requires the published overlapping patch grid; "
            "use_patch_overlap must remain True."
        )
    encoder.set_patch_encoder_batch_size(patch_encoder_batch_size)

    encoder.patch_encoder.head = nn.Identity()
    encoder.image_encoder.head = nn.Identity()
    predictor.depth_alignment = DepthAlignment(None)
    predictor._inference_only = True
    predictor.eval()
    return predictor


def load_inference_state_dict(
    predictor: RGBGaussianPredictor,
    state_dict: Mapping[str, Any],
    patch_encoder_batch_size: int | None = 4,
    *,
    assign: bool = True,
    apply_algebraic_optimizations: bool = True,
):
    """Strictly load a full or stripped checkpoint into an inference predictor.

    Mutable checkpoint mappings are stripped in place to minimize peak memory.
    Immutable mappings are shallow-copied before filtering. ``assign=True`` avoids
    copying every checkpoint tensor and is intended for loading before device
    placement and optimizer creation.
    """
    prepare_predictor_for_inference(predictor, patch_encoder_batch_size)
    if isinstance(state_dict, MutableMapping):
        load_state = state_dict
        strip_unused_inference_weights_(load_state)
    else:
        load_state = {
            key: value
            for key, value in state_dict.items()
            if not _is_unused_inference_key(key)
        }
    incompatible = predictor.load_state_dict(load_state, strict=True, assign=assign)
    if apply_algebraic_optimizations:
        # These rewrites have to run after loading because they fold learned
        # parameters into equivalent operators.  Import lazily so the ordinary
        # model-construction path remains independent of inference utilities.
        from .inference_optim import apply_algebraic_inference_optimizations

        stats = apply_algebraic_inference_optimizations(predictor)
        LOGGER.info("Applied exact inference graph rewrites: %s", stats)
    return incompatible


def create_inference_predictor(
    state_dict: Mapping[str, Any],
    params: PredictorParams | None = None,
    patch_encoder_batch_size: int | None = 4,
    *,
    apply_algebraic_optimizations: bool = True,
) -> RGBGaussianPredictor:
    """Create, strip, and strictly load an RGB-only SHARP predictor."""
    # Import lazily to avoid a package initialization cycle.
    from sharp.models import create_predictor

    if params is None:
        params = PredictorParams()
    if isinstance(state_dict, MutableMapping):
        # Release the largest unused checkpoint tensors before allocating the
        # model skeleton itself, which lowers the loader's transient peak.
        strip_unused_inference_weights_(state_dict)
    predictor = create_predictor(params)
    load_inference_state_dict(
        predictor,
        state_dict,
        patch_encoder_batch_size=patch_encoder_batch_size,
        assign=True,
        apply_algebraic_optimizations=apply_algebraic_optimizations,
    )
    return predictor


__all__ = [
    "create_inference_predictor",
    "load_inference_checkpoint",
    "load_inference_state_dict",
    "prepare_predictor_for_inference",
    "strip_unused_inference_weights_",
]
