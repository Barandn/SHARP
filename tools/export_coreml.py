#!/usr/bin/env python3
"""Export the published SHARP checkpoint as a static mobile Core ML program.

The export path keeps the original overlapping 35-patch SPN.  It strips modules
that are provably dead during RGB-only inference, captures a fixed batch-one
graph, emits NDC Gaussian tensors (no PLY/unprojection/SVD), and optionally
applies post-training compression only to large linear layers.  Depth heads,
normalization, softmax, and the Gaussian composer remain floating point.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sharp.cli.predict import DEFAULT_MODEL_URL
from sharp.models import create_inference_predictor, load_inference_checkpoint
from sharp.models.encoders.spn_encoder import split
from sharp.utils import io

LOGGER = logging.getLogger("sharp.export_coreml")


class PyramidCoreMLWrapper(nn.Module):
    """Create SHARP's exact normalized 25+9+1 overlapping tile tensor."""

    def __init__(self, patch_size: int = 384) -> None:
        super().__init__()
        self.patch_size = patch_size

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Normalize `[0, 1]` RGB and return 35 ordered image patches."""
        normalized = image * 2.0 - 1.0
        middle = F.interpolate(
            normalized,
            scale_factor=0.5,
            mode="bilinear",
            align_corners=False,
        )
        low = F.interpolate(
            normalized,
            scale_factor=0.25,
            mode="bilinear",
            align_corners=False,
        )
        return torch.cat(
            (
                split(normalized, overlap_ratio=0.25, patch_size=self.patch_size),
                split(middle, overlap_ratio=0.5, patch_size=self.patch_size),
                low,
            ),
            dim=0,
        )


class CoreMLPredictorWrapper(nn.Module):
    """Give the converter a flat, tensor-only, fixed-shape interface."""

    def __init__(self, predictor: nn.Module) -> None:
        super().__init__()
        self.predictor = predictor

    def forward(
        self,
        image: torch.Tensor,
        disparity_factor: torch.Tensor,
    ) -> torch.Tensor:
        """Return one NDC mean/covariance/RGB/opacity feature bundle.

        A Gaussian renderer consumes covariance, not its quaternion/eigenvalue
        factorization.  Exporting the six unique symmetric entries avoids an
        unnecessary seven-float mobile interface and never requires an SVD.
        """
        gaussians = self.predictor(image, disparity_factor)
        return _mobile_gaussian_bundle(gaussians)


def _mobile_gaussian_tensors(gaussians):
    """Flatten a Gaussian tuple to the SVD-free mobile tensor contract."""
    # Closed-form R diag(s^2) R^T avoids materializing [B,N,3,3] identity
    # tensors.  Besides saving memory, this keeps unsupported ``broadcast_to``
    # out of the Core ML TorchScript frontend.
    quaternion = gaussians.quaternions
    quaternion = quaternion * torch.rsqrt(
        quaternion.square().sum(dim=-1, keepdim=True)
    )
    w, x, y, z = quaternion.unbind(dim=-1)
    one = torch.ones_like(w)
    two = 2.0
    r00 = one - two * (y.square() + z.square())
    r01 = two * (x * y - w * z)
    r02 = two * (x * z + w * y)
    r10 = two * (x * y + w * z)
    r11 = one - two * (x.square() + z.square())
    r12 = two * (y * z - w * x)
    r20 = two * (x * z - w * y)
    r21 = two * (y * z + w * x)
    r22 = one - two * (x.square() + y.square())
    s0, s1, s2 = gaussians.singular_values.square().unbind(dim=-1)
    covariance_components = torch.stack(
        (
            r00.square() * s0 + r01.square() * s1 + r02.square() * s2,
            r00 * r10 * s0 + r01 * r11 * s1 + r02 * r12 * s2,
            r00 * r20 * s0 + r01 * r21 * s1 + r02 * r22 * s2,
            r10.square() * s0 + r11.square() * s1 + r12.square() * s2,
            r10 * r20 * s0 + r11 * r21 * s1 + r12 * r22 * s2,
            r20.square() * s0 + r21.square() * s1 + r22.square() * s2,
        ),
        dim=-1,
    )
    return (
        gaussians.mean_vectors,
        covariance_components,
        gaussians.colors,
        gaussians.opacities,
    )


def _mobile_gaussian_bundle(gaussians) -> torch.Tensor:
    """Pack mobile attributes into one stable Core ML output tensor."""
    means, covariances, colors, opacities = _mobile_gaussian_tensors(gaussians)
    return torch.cat((means, covariances, colors, opacities[..., None]), dim=-1)


class PatchEncoderCoreMLWrapper(nn.Module):
    """Encode one normalized tile and expose the three consumed feature maps."""

    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder
        feature_ids = encoder.intermediate_features_ids
        if not isinstance(feature_ids, list) or len(feature_ids) != 2:
            raise ValueError("Patch encoder must expose exactly two intermediate features")
        self.feature_id0 = feature_ids[0]
        self.feature_id1 = feature_ids[1]

    def forward(
        self,
        normalized_patch: torch.Tensor,
    ) -> torch.Tensor:
        """Return final, block-5, and block-11 maps bundled by channel."""
        final, intermediate = self.encoder(normalized_patch)
        return torch.cat(
            (
                final,
                self.encoder.reshape_feature(intermediate[self.feature_id0]),
                self.encoder.reshape_feature(intermediate[self.feature_id1]),
            ),
            dim=1,
        )


class ImageEncoderCoreMLWrapper(nn.Module):
    """Encode the single normalized low-resolution image tile."""

    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(self, normalized_lowres_image: torch.Tensor) -> torch.Tensor:
        """Return the low-resolution final spatial feature map."""
        final, _ = self.encoder(normalized_lowres_image)
        return final


class GaussianDecoderCoreMLWrapper(nn.Module):
    """Decode staged ViT features into the compact mobile Gaussian contract."""

    def __init__(self, predictor: nn.Module) -> None:
        super().__init__()
        self.predictor = predictor

    def forward(
        self,
        image: torch.Tensor,
        disparity_factor: torch.Tensor,
        patch_feature_bundle: torch.Tensor,
        image_features: torch.Tensor,
    ) -> torch.Tensor:
        """Run the fixed 25+9+1 overlap neck, depth decoder, and Gaussian head."""
        monodepth = self.predictor.monodepth_model
        spn = monodepth.monodepth_predictor.encoder
        patch_features, latent0_features, latent1_features = torch.split(
            patch_feature_bundle,
            [1024, 1024, 1024],
            dim=1,
        )
        encoder_outputs = spn.forward_from_encoder_outputs(
            patch_features,
            latent0_features,
            latent1_features,
            image_features,
        )
        monodepth_output = monodepth.forward_inference_from_encoder_outputs(encoder_outputs)
        gaussians = self.predictor.forward_from_monodepth_inference(
            image,
            disparity_factor,
            monodepth_output,
        )
        return _mobile_gaussian_bundle(gaussians)


def _load_checkpoint(path: Path | None) -> dict[str, Any]:
    return load_inference_checkpoint(path, DEFAULT_MODEL_URL)


def _calibration_samples(
    directory: Path,
    input_names: tuple[str, str],
    limit: int,
) -> list[dict[str, np.ndarray]]:
    """Prepare representative SHARP tensors without updating model weights."""
    paths: list[Path] = []
    for extension in io.get_supported_image_extensions():
        paths.extend(directory.glob(f"**/*{extension}"))
    paths = sorted(set(paths))[:limit]
    if not paths:
        raise ValueError(f"No supported calibration images found in {directory}")

    samples = []
    image_name, disparity_name = input_names
    for path in paths:
        image, _, focal_px = io.load_rgb(path)
        height, width = image.shape[:2]
        image_tensor = torch.from_numpy(image.copy()).float().permute(2, 0, 1) / 255.0
        image_tensor = F.interpolate(
            image_tensor[None],
            size=(1536, 1536),
            mode="bilinear",
            align_corners=True,
        )
        samples.append(
            {
                image_name: image_tensor.numpy().astype(np.float16),
                disparity_name: np.asarray([focal_px / width], dtype=np.float16),
            }
        )
        LOGGER.info("Prepared calibration image %s (%dx%d)", path.name, width, height)
    return samples


def _compress_model(mlmodel, mode: str, calibration_dir: Path | None, calibration_limit: int):
    import coremltools.optimize as cto

    if mode == "fp16":
        return mlmodel

    # Large transformer matrices dominate the checkpoint.  Convolutional depth
    # and Gaussian heads intentionally remain FP16 because disparity inversion
    # and alpha compositing amplify their quantization error.
    if mode in ("w8", "w8a8"):
        weight_op_config = cto.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int8",
            granularity="per_channel",
        )
        weight_config = cto.coreml.OptimizationConfig(
            global_config=None,
            op_type_configs={"linear": weight_op_config},
        )
    elif mode == "w6":
        palette_config = cto.coreml.OpPalettizerConfig(
            mode="kmeans",
            nbits=6,
            granularity="per_grouped_channel",
            group_size=16,
            enable_per_channel_scale=True,
        )
        palette_optimization = cto.coreml.OptimizationConfig(
            global_config=None,
            op_type_configs={"linear": palette_config},
        )
        return cto.coreml.palettize_weights(mlmodel, palette_optimization)
    elif mode == "w4":
        weight_op_config = cto.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int4",
            granularity="per_block",
            block_size=32,
        )
        weight_config = cto.coreml.OptimizationConfig(
            global_config=None,
            op_type_configs={"linear": weight_op_config},
        )
    else:
        raise ValueError(f"Unknown compression mode {mode}")

    if mode == "w8a8":
        if calibration_dir is None:
            raise ValueError("--calibration-dir is required for W8A8 activation calibration")
        input_names = tuple(value.name for value in mlmodel.get_spec().description.input)
        if len(input_names) != 2:
            raise RuntimeError(f"Expected two Core ML inputs, found {input_names}")
        samples = _calibration_samples(
            calibration_dir,
            (input_names[0], input_names[1]),
            calibration_limit,
        )
        activation_op_config = cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric")
        activation_config = cto.coreml.OptimizationConfig(
            global_config=None,
            op_type_configs={"linear": activation_op_config},
        )
        LOGGER.info("Calibrating INT8 activations with %d images", len(samples))
        mlmodel = cto.coreml.linear_quantize_activations(
            mlmodel,
            activation_config,
            samples,
            calibration_op_group_size=64,
        )

    return cto.coreml.linear_quantize_weights(mlmodel, weight_config)


def _convert_and_save(
    ct,
    wrapper: nn.Module,
    example: tuple[torch.Tensor, ...],
    output: Path,
    compression: str,
    calibration_dir: Path | None,
    calibration_limit: int,
    input_names: tuple[str, ...] | None = None,
    output_names: tuple[str, ...] | None = None,
) -> None:
    """Convert and release one component before the next is materialized."""
    LOGGER.info("Capturing %s", output.name)
    LOGGER.info("Converting %s to an iOS 18 FP16 ML Program", output.name)
    converted_source = None
    if input_names is None and output_names is None:
        exported_program = torch.export.export(wrapper, example, strict=False)
        # PyTorch 2.8 initially emits the TRAINING dialect.  Core ML Tools 9
        # accepts ATEN/EDGE programs, so normalize and decompose it first.
        exported_program = exported_program.run_decompositions(
            torch.export.default_decompositions()
        )
        converted_source = exported_program
        mlmodel = ct.convert(
            converted_source,
            convert_to="mlprogram",
            minimum_deployment_target=ct.target.iOS18,
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.ALL,
        )
    else:
        if input_names is None or output_names is None:
            raise ValueError("Staged Core ML input and output names must be provided together")
        if len(input_names) != len(example):
            raise ValueError("Staged input names do not match the example tensors")
        # Torch Export currently does not let Core ML Tools assign public output
        # names.  Static TorchScript tracing does, and each staged graph has fixed
        # shapes and control flow, so use it for a stable Swift-facing contract.
        # Conversion performs its own graph validation.  Re-running the full
        # 1536px decoder for TorchScript's default trace check needlessly doubles
        # the export-time activation peak on 16 GB Macs.
        traced = torch.jit.trace(wrapper, example, strict=False, check_trace=False)
        converted_source = traced
        mlmodel = ct.convert(
            converted_source,
            inputs=[
                ct.TensorType(name=name, shape=tuple(tensor.shape), dtype=np.float16)
                for name, tensor in zip(input_names, example)
            ],
            outputs=[ct.TensorType(name=name, dtype=np.float16) for name in output_names],
            convert_to="mlprogram",
            minimum_deployment_target=ct.target.iOS18,
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.ALL,
        )
    mlmodel = _compress_model(
        mlmodel,
        compression,
        calibration_dir,
        calibration_limit,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(output))
    LOGGER.info("Saved %s", output)
    del mlmodel, converted_source
    gc.collect()


def _export_monolithic(ct, predictor: nn.Module, args: argparse.Namespace) -> Path:
    """Export the single-package compatibility layout."""
    wrapper = CoreMLPredictorWrapper(predictor).eval()
    example = (
        torch.zeros(1, 3, 1536, 1536, dtype=torch.float32),
        torch.ones(1, dtype=torch.float32),
    )
    _convert_and_save(
        ct,
        wrapper,
        example,
        args.output,
        args.compression,
        args.calibration_dir,
        args.calibration_limit,
        None,
        None,
    )
    return args.output


def _export_split(ct, predictor: nn.Module, args: argparse.Namespace) -> Path:
    """Export three sequential packages with a bounded host/device memory peak."""
    if args.compression == "w8a8":
        raise ValueError(
            "Split W8A8 requires stage-wise feature calibration; use w8 for the "
            "safe training-free split export or --layout monolithic for W8A8."
        )
    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    monodepth = predictor.monodepth_model
    spn = monodepth.monodepth_predictor.encoder
    if not spn.use_patch_overlap:
        raise ValueError("Split export requires the original overlapping 35-tile grid")

    # Convert and release the 304M-parameter patch ViT first.  Replacing its
    # reference in SPN is safe because the decoder package accepts its features.
    patch_encoder = spn.patch_encoder
    spn.patch_encoder = nn.Identity()
    patch_output = output_dir / "SharpPatchEncoder.mlpackage"
    if not (args.resume and patch_output.exists()):
        patch_wrapper = PatchEncoderCoreMLWrapper(patch_encoder).eval()
        _convert_and_save(
            ct,
            patch_wrapper,
            (torch.zeros(1, 3, 384, 384, dtype=torch.float32),),
            patch_output,
            args.compression,
            None,
            args.calibration_limit,
            ("normalized_patch",),
            ("patch_feature_bundle",),
        )
        del patch_wrapper
    else:
        LOGGER.info("Keeping existing %s", patch_output)
    del patch_encoder
    gc.collect()

    # The image ViT is architecturally identical but has independent weights.
    image_encoder = spn.image_encoder
    spn.image_encoder = nn.Identity()
    image_output = output_dir / "SharpImageEncoder.mlpackage"
    if not (args.resume and image_output.exists()):
        image_wrapper = ImageEncoderCoreMLWrapper(image_encoder).eval()
        _convert_and_save(
            ct,
            image_wrapper,
            (torch.zeros(1, 3, 384, 384, dtype=torch.float32),),
            image_output,
            args.compression,
            None,
            args.calibration_limit,
            ("normalized_lowres_image",),
            ("image_features",),
        )
        del image_wrapper
    else:
        LOGGER.info("Keeping existing %s", image_output)
    del image_encoder
    gc.collect()

    # Three ordered feature tensors contain 25+9+1 spatial tile maps.  The
    # decoder includes the exact overlap crops/merge and all Gaussian logic.
    decoder_wrapper = GaussianDecoderCoreMLWrapper(predictor).eval()
    feature_shape = (35, 3072, 24, 24)
    decoder_example = (
        torch.zeros(1, 3, 1536, 1536, dtype=torch.float32),
        torch.ones(1, dtype=torch.float32),
        torch.zeros(feature_shape, dtype=torch.float32),
        torch.zeros(1, 1024, 24, 24, dtype=torch.float32),
    )
    decoder_output = output_dir / "SharpGaussianDecoder.mlpackage"
    if not (args.resume and decoder_output.exists()):
        _convert_and_save(
            ct,
            decoder_wrapper,
            decoder_example,
            decoder_output,
            args.compression,
            None,
            args.calibration_limit,
            (
                "image",
                "disparity_factor",
                "patch_feature_bundle",
                "image_features",
            ),
            ("gaussian_bundle",),
        )
    else:
        LOGGER.info("Keeping existing %s", decoder_output)
    del decoder_wrapper, decoder_example
    gc.collect()

    manifest = {
        "format_version": 2,
        "overlap_preserved": True,
        "tile_order": {"high_resolution": 25, "middle_resolution": 9, "low_resolution": 1},
        "pyramid_model": {
            "package": "SharpPyramid.mlpackage",
            "input": {"name": "image", "shape": [1, 3, 1536, 1536], "range": [0.0, 1.0]},
            "output": {"name": "normalized_patches", "shape": [35, 3, 384, 384]},
        },
        "patch_model": {
            "package": "SharpPatchEncoder.mlpackage",
            "input": {
                "name": "normalized_patch",
                "shape": [1, 3, 384, 384],
                "range": [-1.0, 1.0],
            },
            "output": {
                "name": "patch_feature_bundle",
                "shape": [1, 3072, 24, 24],
                "channel_order": ["final", "block_5", "block_11"],
            },
        },
        "image_model": {
            "package": "SharpImageEncoder.mlpackage",
            "input": {"name": "normalized_lowres_image", "shape": [1, 3, 384, 384]},
            "output": {"name": "image_features", "shape": [1, 1024, 24, 24]},
        },
        "decoder_feature_shape": [35, 3072, 24, 24],
        "decoder_image": {"shape": [1, 3, 1536, 1536], "range": [0.0, 1.0]},
        "decoder_model": {
            "package": "SharpGaussianDecoder.mlpackage",
            "inputs": [
                "image",
                "disparity_factor",
                "patch_feature_bundle",
                "image_features",
            ],
            "output": {
                "name": "gaussian_bundle",
                "shape": [1, 1179648, 13],
                "channel_order": [
                    "mean_x",
                    "mean_y",
                    "mean_z",
                    "cov_xx",
                    "cov_xy",
                    "cov_xz",
                    "cov_yy",
                    "cov_yz",
                    "cov_zz",
                    "red",
                    "green",
                    "blue",
                    "opacity",
                ],
            },
        },
        "dtype": "float16",
        "compression": args.compression,
    }
    (output_dir / "SharpMobileManifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return output_dir


def export(args: argparse.Namespace) -> Path:
    """Capture, convert, compress, and save Core ML package(s)."""
    try:
        import coremltools as ct
    except ImportError as exc:
        raise RuntimeError(
            "Core ML export requires `uv pip install --python .venv/bin/python "
            "-r requirements-coreml.txt`."
        ) from exc

    if args.layout == "split":
        args.output.mkdir(parents=True, exist_ok=True)
        pyramid_output = args.output / "SharpPyramid.mlpackage"
        if not (args.resume and pyramid_output.exists()):
            _convert_and_save(
                ct,
                PyramidCoreMLWrapper().eval(),
                (torch.zeros(1, 3, 1536, 1536, dtype=torch.float32),),
                pyramid_output,
                "fp16",
                None,
                args.calibration_limit,
                ("image",),
                ("normalized_patches",),
            )
        else:
            LOGGER.info("Keeping existing %s", pyramid_output)

    state_dict = _load_checkpoint(args.checkpoint)
    predictor = create_inference_predictor(
        state_dict,
        patch_encoder_batch_size=args.patch_microbatch,
        apply_algebraic_optimizations=not args.no_algebraic_fusion,
    )
    del state_dict
    predictor.eval()
    if args.layout == "split":
        return _export_split(ct, predictor, args)
    return _export_monolithic(ct, predictor, args)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--layout",
        choices=("split", "monolithic"),
        default="split",
        help="Four sequential low-memory packages, or one large compatibility package.",
    )
    parser.add_argument(
        "--compression",
        choices=("fp16", "w8", "w8a8", "w6", "w4"),
        default="fp16",
        help="Weight/activation compression; FP16 is the quality-first default.",
    )
    parser.add_argument(
        "--patch-microbatch",
        type=int,
        default=1,
        help="Patch ViT activation batch; overlap remains enabled and all 35 tiles run.",
    )
    parser.add_argument("--calibration-dir", type=Path, default=None)
    parser.add_argument("--calibration-limit", type=int, default=32)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep completed split packages and continue missing stages.",
    )
    parser.add_argument(
        "--no-algebraic-fusion",
        action="store_true",
        help="Disable post-load exact operator fusions for converter debugging.",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    parsed = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if parsed.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    export(parsed)
