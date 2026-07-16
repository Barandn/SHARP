"""Algebraic, retraining-free inference graph optimizations.

Every transformation in this module is applied after checkpoint loading and is
covered by a numerical parity test.  The functions deliberately avoid changing
the SPN overlap policy or any learned receptive field.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from sharp.models.blocks import FeatureFusionBlock2d


class FusedUpsampleConvolution(nn.Module):
    """Exact composition of SHARP's k2/s2 deconv and padded k3 conv.

    The convolution following the upsampler uses zero padding.  A single
    transposed convolution reproduces the interior exactly, while the bias of
    the first operator requires four edge and four corner corrections.  Those
    corrections are stored as channel vectors rather than a full-resolution
    tensor, preserving the memory benefit of the fusion.
    """

    def __init__(
        self,
        transposed_conv: nn.ConvTranspose2d,
        convolution: nn.Conv2d,
    ) -> None:
        super().__init__()
        if (
            transposed_conv.kernel_size != (2, 2)
            or transposed_conv.stride != (2, 2)
            or transposed_conv.padding != (0, 0)
            or transposed_conv.output_padding != (0, 0)
            or transposed_conv.groups != 1
        ):
            raise ValueError("Expected an unpadded, ungrouped k2/s2 transposed convolution")
        if (
            convolution.kernel_size != (3, 3)
            or convolution.stride != (1, 1)
            or convolution.padding != (1, 1)
            or convolution.dilation != (1, 1)
            or convolution.groups != 1
        ):
            raise ValueError("Expected an ungrouped k3/s1/p1 convolution")
        if transposed_conv.out_channels != convolution.in_channels:
            raise ValueError("Channel mismatch between upsampler and convolution")

        device = transposed_conv.weight.device
        dtype = transposed_conv.weight.dtype
        self.deconv = nn.ConvTranspose2d(
            transposed_conv.in_channels,
            convolution.out_channels,
            kernel_size=4,
            stride=2,
            padding=1,
            bias=True,
            device=device,
            dtype=dtype,
        )

        # An impulse response avoids relying on undocumented kernel-flip
        # conventions and constructs the exact composite k4 kernel.
        impulse = torch.zeros(
            transposed_conv.in_channels,
            transposed_conv.in_channels,
            3,
            3,
            device=device,
            dtype=dtype,
        )
        channel_ids = torch.arange(transposed_conv.in_channels, device=device)
        impulse[channel_ids, channel_ids, 1, 1] = 1
        response = F.conv_transpose2d(
            impulse,
            transposed_conv.weight,
            bias=None,
            stride=transposed_conv.stride,
            padding=transposed_conv.padding,
            output_padding=transposed_conv.output_padding,
            groups=transposed_conv.groups,
            dilation=transposed_conv.dilation,
        )
        response = F.conv2d(
            response,
            convolution.weight,
            bias=None,
            stride=convolution.stride,
            padding=convolution.padding,
            dilation=convolution.dilation,
            groups=convolution.groups,
        )
        self.deconv.weight.copy_(response[:, :, 1:5, 1:5])

        first_bias = transposed_conv.bias
        if first_bias is None:
            first_bias = torch.zeros(transposed_conv.out_channels, device=device, dtype=dtype)
        second_bias = convolution.bias
        if second_bias is None:
            second_bias = torch.zeros(convolution.out_channels, device=device, dtype=dtype)
        self.deconv.bias.copy_(
            second_bias + torch.einsum("omxy,m->o", convolution.weight, first_bias)
        )

        weight = convolution.weight
        self.register_buffer("top", -torch.einsum("omx,m->o", weight[:, :, 0, :], first_bias))
        self.register_buffer(
            "bottom", -torch.einsum("omx,m->o", weight[:, :, 2, :], first_bias)
        )
        self.register_buffer("left", -torch.einsum("omy,m->o", weight[:, :, :, 0], first_bias))
        self.register_buffer("right", -torch.einsum("omy,m->o", weight[:, :, :, 2], first_bias))
        self.register_buffer(
            "top_left", torch.einsum("om,m->o", weight[:, :, 0, 0], first_bias)
        )
        self.register_buffer(
            "top_right", torch.einsum("om,m->o", weight[:, :, 0, 2], first_bias)
        )
        self.register_buffer(
            "bottom_left", torch.einsum("om,m->o", weight[:, :, 2, 0], first_bias)
        )
        self.register_buffer(
            "bottom_right", torch.einsum("om,m->o", weight[:, :, 2, 2], first_bias)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the fused operator and constant-size boundary correction."""
        y = self.deconv(x)
        y[:, :, 0, :] += self.top[None, :, None]
        y[:, :, -1, :] += self.bottom[None, :, None]
        y[:, :, :, 0] += self.left[None, :, None]
        y[:, :, :, -1] += self.right[None, :, None]
        y[:, :, 0, 0] += self.top_left[None]
        y[:, :, 0, -1] += self.top_right[None]
        y[:, :, -1, 0] += self.bottom_left[None]
        y[:, :, -1, -1] += self.bottom_right[None]
        return y


@torch.no_grad()
def _fuse_transposed_conv_and_pointwise(
    transposed_conv: nn.ConvTranspose2d,
    pointwise_conv: nn.Conv2d,
) -> nn.ConvTranspose2d:
    """Compose ``ConvTranspose2d`` and a 1x1 ``Conv2d`` into one operator."""
    if transposed_conv.groups != 1 or pointwise_conv.groups != 1:
        raise ValueError("Grouped convolutions are not supported by this fusion")
    if pointwise_conv.kernel_size != (1, 1) or pointwise_conv.stride != (1, 1):
        raise ValueError("The second convolution must be pointwise with stride one")
    if pointwise_conv.padding != (0, 0) or pointwise_conv.dilation != (1, 1):
        raise ValueError("The pointwise convolution must not pad or dilate")
    if transposed_conv.out_channels != pointwise_conv.in_channels:
        raise ValueError("Channel mismatch between transposed and pointwise convolution")

    fused = nn.ConvTranspose2d(
        in_channels=transposed_conv.in_channels,
        out_channels=pointwise_conv.out_channels,
        kernel_size=transposed_conv.kernel_size,
        stride=transposed_conv.stride,
        padding=transposed_conv.padding,
        output_padding=transposed_conv.output_padding,
        groups=1,
        bias=True,
        dilation=transposed_conv.dilation,
        padding_mode=transposed_conv.padding_mode,
        device=transposed_conv.weight.device,
        dtype=transposed_conv.weight.dtype,
    )

    pointwise_weight = pointwise_conv.weight[:, :, 0, 0]
    # ConvTranspose weights use [in_channels, out_channels, kH, kW].
    fused.weight.copy_(
        torch.einsum("imxy,om->ioxy", transposed_conv.weight, pointwise_weight)
    )

    bias = torch.zeros(
        pointwise_conv.out_channels,
        device=transposed_conv.weight.device,
        dtype=transposed_conv.weight.dtype,
    )
    if transposed_conv.bias is not None:
        bias.add_(pointwise_weight @ transposed_conv.bias)
    if pointwise_conv.bias is not None:
        bias.add_(pointwise_conv.bias)
    fused.bias.copy_(bias)
    return fused


@torch.no_grad()
def fuse_feature_fusion_upsampling(module: nn.Module) -> int:
    """Fuse linear upsample/out-projection pairs in DPT fusion blocks.

    Returns:
        Number of rewritten fusion blocks.
    """
    num_fused = 0
    for block in module.modules():
        if not isinstance(block, FeatureFusionBlock2d):
            continue
        if not isinstance(block.deconv, nn.ConvTranspose2d):
            continue
        if not isinstance(block.out_conv, nn.Conv2d):
            continue

        block.deconv = _fuse_transposed_conv_and_pointwise(block.deconv, block.out_conv)
        block.out_conv = nn.Identity()
        num_fused += 1
    return num_fused


@torch.no_grad()
def fuse_disparity_head_upsampling(head: nn.Sequential) -> bool:
    """Fuse the high-memory linear pair in SHARP's disparity head.

    The expected sequence starts with ``Conv2d, ConvTranspose2d, Conv2d``.
    Only the latter two operators are replaced; following nonlinearities and
    the final prediction layer are untouched.
    """
    if len(head) < 3:
        return False
    if not isinstance(head[1], nn.ConvTranspose2d) or not isinstance(head[2], nn.Conv2d):
        return False
    try:
        fused = FusedUpsampleConvolution(head[1], head[2])
    except ValueError:
        return False
    head[1] = fused
    head[2] = nn.Identity()
    return True


@torch.no_grad()
def fold_vit_layer_scale(module: nn.Module) -> int:
    """Fold timm ViT LayerScale vectors into the preceding output projections.

    LayerScale performs a channel-wise multiplication after ``attn.proj`` and
    ``mlp.fc2``.  Multiplying the corresponding weight rows and biases produces
    the same real-valued function while removing two elementwise operations per
    transformer block.

    Returns:
        Number of LayerScale modules folded.
    """

    def _fold(layer_scale: nn.Module, projection: nn.Linear) -> bool:
        gamma = getattr(layer_scale, "gamma", None)
        if not isinstance(gamma, torch.Tensor):
            return False
        if gamma.ndim != 1 or gamma.numel() != projection.out_features:
            return False
        projection.weight.mul_(gamma[:, None])
        if projection.bias is not None:
            projection.bias.mul_(gamma)
        return True

    num_folded = 0
    blocks = getattr(module, "blocks", None)
    if blocks is None:
        return 0

    for block in blocks:
        if _fold(getattr(block, "ls1", nn.Identity()), block.attn.proj):
            block.ls1 = nn.Identity()
            num_folded += 1
        if _fold(getattr(block, "ls2", nn.Identity()), block.mlp.fc2):
            block.ls2 = nn.Identity()
            num_folded += 1
    return num_folded


@torch.no_grad()
def apply_algebraic_inference_optimizations(
    module: nn.Module,
    *,
    fold_layer_scales: bool = False,
) -> dict[str, int]:
    """Apply safe post-load algebraic rewrites and return their counts.

    LayerScale folding is opt-in.  Although it is equivalent in real arithmetic,
    folding tiny gamma values into projection weights before FP16/INT8 export can
    reduce effective weight precision.  Keeping the original multiply is safer
    and costs negligible activation memory.
    """
    layer_scales = 0
    if fold_layer_scales:
        for child in module.modules():
            # TimmViT instances expose a block sequence.  Once folded,
            # subsequent visits find Identity modules and are no-ops.
            layer_scales += fold_vit_layer_scale(child)
    disparity_heads = 0
    for child in module.modules():
        if isinstance(child, nn.Sequential) and fuse_disparity_head_upsampling(child):
            disparity_heads += 1
    return {
        "feature_fusions": fuse_feature_fusion_upsampling(module),
        "disparity_heads": disparity_heads,
        "layer_scales": layer_scales,
    }
