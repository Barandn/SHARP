"""Contains preset for monodepth modules.

For licensing see accompanying LICENSE file.
Copyright (C) 2025 Apple Inc. All Rights Reserved.
"""

from __future__ import annotations

from .vit import ViTPreset

# Map the decoder configuration with the number of output channels
# for each tensor from the decoder output.
MONODEPTH_ENCODER_DIMS_MAP: dict[ViTPreset, list[int]] = {
    # For publication
    "dinov2l16_384": [256, 512, 1024, 1024],
}

MONODEPTH_HOOK_IDS_MAP: dict[ViTPreset, list[int]] = {
    # For publication
    # SPN only consumes the two early latent features. The encoder's normalized
    # final output provides the remaining pyramid features, so retaining blocks
    # 17 and 23 needlessly keeps two large activation tensors alive.
    "dinov2l16_384": [5, 11],
}
