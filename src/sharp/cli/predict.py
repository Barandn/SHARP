"""Contains `sharp predict` CLI implementation.

For licensing see accompanying LICENSE file.
Copyright (C) 2025 Apple Inc. All Rights Reserved.
"""

from __future__ import annotations

import logging
from pathlib import Path

import click
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data

from sharp.coreml import CoreMLPackageSet, build_coreml_runner, run_coreml_prediction
from sharp.mobile import (
    PackedGaussianScene,
    gaussian_covariance_scene,
    pack_gaussian_scene,
    save_packed_gaussian_scene,
    save_packed_gaussian_scene_binary,
)
from sharp.models import (
    PredictorParams,
    RGBGaussianPredictor,
    create_inference_predictor,
    load_inference_checkpoint,
)
from sharp.utils import io
from sharp.utils import logging as logging_utils
from sharp.utils.gaussians import (
    Gaussians3D,
    SceneMetaData,
    apply_transform,
    get_unprojection_matrix,
    save_ply,
)

from .render import render_gaussians

LOGGER = logging.getLogger(__name__)

DEFAULT_MODEL_URL = "https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt"


@click.command()
@click.option(
    "-i",
    "--input-path",
    type=click.Path(path_type=Path, exists=True),
    help="Path to an image or containing a list of images.",
    required=True,
)
@click.option(
    "-o",
    "--output-path",
    type=click.Path(path_type=Path, file_okay=False),
    help="Path to save the predicted Gaussians and renderings.",
    required=True,
)
@click.option(
    "-c",
    "--checkpoint-path",
    type=click.Path(path_type=Path, dir_okay=False),
    default=None,
    help="Path to the .pt checkpoint. If not provided, downloads the default model automatically.",
    required=False,
)
@click.option(
    "--render/--no-render",
    "with_rendering",
    is_flag=True,
    default=False,
    help="Whether to render trajectory for checkpoint.",
)
@click.option(
    "--device",
    type=str,
    default="default",
    help="Device to run on. ['cpu', 'mps', 'cuda']",
)
@click.option(
    "--backend",
    type=click.Choice(("pytorch", "coreml"), case_sensitive=False),
    default="pytorch",
    show_default=True,
    help="PyTorch compatibility path or native low-memory macOS Core ML path.",
)
@click.option(
    "--coreml-model-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=Path("output/coreml/SharpMobileFP16"),
    show_default=True,
    help="Directory containing the four staged Core ML packages.",
)
@click.option(
    "--coreml-runner",
    type=click.Path(path_type=Path, dir_okay=False),
    default=None,
    help="Optional prebuilt sharp-coreml-runner executable.",
)
@click.option(
    "--coreml-compute-units",
    type=click.Choice(("all", "cpu-gpu", "cpu-ne"), case_sensitive=False),
    default="cpu-gpu",
    show_default=True,
    help="Core ML hardware policy; CPU+GPU avoids this model's decoder ANE fallback.",
)
@click.option(
    "--output-format",
    type=click.Choice(("ply", "mobile", "mobile-npz"), case_sensitive=False),
    default="ply",
    show_default=True,
    help="PLY compatibility output, native mobile binary, or mobile NPZ.",
)
@click.option(
    "--patch-encoder-batch-size",
    type=click.IntRange(min=1),
    default=4,
    show_default=True,
    help="Maximum ViT patch microbatch; does not change the 35-patch overlap grid.",
)
@click.option("-v", "--verbose", is_flag=True, help="Activate debug logs.")
def predict_cli(
    input_path: Path,
    output_path: Path,
    checkpoint_path: Path,
    with_rendering: bool,
    device: str,
    backend: str,
    coreml_model_dir: Path,
    coreml_runner: Path | None,
    coreml_compute_units: str,
    output_format: str,
    patch_encoder_batch_size: int,
    verbose: bool,
):
    """Predict Gaussians from input images."""
    logging_utils.configure(logging.DEBUG if verbose else logging.INFO)

    extensions = io.get_supported_image_extensions()

    image_paths = []
    if input_path.is_file():
        if input_path.suffix in extensions:
            image_paths = [input_path]
    else:
        for ext in extensions:
            image_paths.extend(list(input_path.glob(f"**/*{ext}")))

    if len(image_paths) == 0:
        LOGGER.info("No valid images found. Input was %s.", input_path)
        return

    LOGGER.info("Processing %d valid image files.", len(image_paths))

    if backend == "coreml":
        if with_rendering:
            LOGGER.warning("Rendering is disabled for the compact Core ML covariance output.")
        if output_format != "mobile":
            LOGGER.info("Core ML uses the compact mobile binary output format.")
        if checkpoint_path is not None:
            LOGGER.warning("--checkpoint-path is ignored by the pre-exported Core ML backend.")
        try:
            packages = CoreMLPackageSet(coreml_model_dir).validate()
            runner = coreml_runner or build_coreml_runner()
            output_path.mkdir(exist_ok=True, parents=True)
            for image_path in image_paths:
                scene_path = output_path / f"{image_path.stem}.sharpbin"
                run_coreml_prediction(
                    packages,
                    image_path,
                    scene_path,
                    runner_path=runner,
                    compute_units=coreml_compute_units,
                )
                LOGGER.info("Saved native Core ML scene to %s", scene_path)
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            raise click.ClickException(str(exc)) from exc
        return

    if device == "default":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    LOGGER.info("Using device %s", device)

    if with_rendering and device != "cuda":
        LOGGER.warning("Can only run rendering with gsplat on CUDA. Rendering is disabled.")
        with_rendering = False
    if with_rendering and output_format != "ply":
        LOGGER.warning(
            "Trajectory rendering requires PLY-compatible Gaussians; rendering is disabled."
        )
        with_rendering = False

    state_dict = load_inference_checkpoint(checkpoint_path, DEFAULT_MODEL_URL)

    gaussian_predictor = create_inference_predictor(
        state_dict,
        PredictorParams(),
        patch_encoder_batch_size=patch_encoder_batch_size,
    )
    del state_dict
    gaussian_predictor.to(device)

    output_path.mkdir(exist_ok=True, parents=True)

    for image_path in image_paths:
        LOGGER.info("Processing %s", image_path)
        image, _, f_px = io.load_rgb(image_path)
        height, width = image.shape[:2]
        intrinsics = torch.tensor(
            [
                [f_px, 0, (width - 1) / 2.0, 0],
                [0, f_px, (height - 1) / 2.0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            device=device,
            dtype=torch.float32,
        )
        if output_format in {"mobile", "mobile-npz"}:
            packed_scene = predict_mobile_scene(
                gaussian_predictor,
                image,
                f_px,
                torch.device(device),
            )
            if output_format == "mobile":
                mobile_path = output_path / f"{image_path.stem}.sharpbin"
                save_packed_gaussian_scene_binary(
                    packed_scene,
                    mobile_path,
                    focal_length_px=f_px,
                    image_shape=(height, width),
                )
            else:
                mobile_path = output_path / f"{image_path.stem}.sharp.npz"
                save_packed_gaussian_scene(
                    packed_scene,
                    mobile_path,
                    focal_length_px=f_px,
                    image_shape=(height, width),
                )
            LOGGER.info(
                "Saved SVD-free mobile scene to %s (%.1f MiB, %.0f bytes/Gaussian)",
                mobile_path,
                packed_scene.nbytes / (1024**2),
                packed_scene.bytes_per_gaussian,
            )
            del packed_scene
            continue

        gaussians = predict_image(gaussian_predictor, image, f_px, torch.device(device))

        LOGGER.info("Saving 3DGS to %s", output_path)
        save_ply(gaussians, f_px, (height, width), output_path / f"{image_path.stem}.ply")

        if with_rendering:
            output_video_path = (output_path / image_path.stem).with_suffix(".mp4")
            LOGGER.info("Rendering trajectory to %s", output_video_path)

            metadata = SceneMetaData(intrinsics[0, 0].item(), (width, height), "linearRGB")
            render_gaussians(gaussians, metadata, output_video_path)
        del gaussians


@torch.inference_mode()
def predict_image(
    predictor: RGBGaussianPredictor,
    image: np.ndarray,
    f_px: float,
    device: torch.device,
) -> Gaussians3D:
    """Predict PLY-compatible Gaussians from an image."""
    gaussians_ndc, unprojection_matrix = predict_image_ndc(predictor, image, f_px, device)
    # The legacy PLY contract stores quaternion/scale values in metric space,
    # which necessarily decomposes every transformed covariance.  Mobile
    # callers should use ``predict_mobile_scene`` to skip that CPU/FP64 SVD.
    return apply_transform(gaussians_ndc, unprojection_matrix[:3])


@torch.inference_mode()
def predict_image_ndc(
    predictor: RGBGaussianPredictor,
    image: np.ndarray,
    f_px: float,
    device: torch.device,
) -> tuple[Gaussians3D, torch.Tensor]:
    """Predict NDC Gaussians and the exact affine metric transform."""
    internal_shape = (1536, 1536)

    LOGGER.info("Running preprocessing.")
    image_pt = torch.from_numpy(image.copy()).float().to(device).permute(2, 0, 1) / 255.0
    _, height, width = image_pt.shape
    disparity_factor = torch.tensor([f_px / width]).float().to(device)

    image_resized_pt = F.interpolate(
        image_pt[None],
        size=(internal_shape[1], internal_shape[0]),
        mode="bilinear",
        align_corners=True,
    )

    # Predict Gaussians in the NDC space.
    LOGGER.info("Running inference.")
    gaussians_ndc = predictor(image_resized_pt, disparity_factor)

    LOGGER.info("Running postprocessing.")
    intrinsics = (
        torch.tensor(
            [
                [f_px, 0, width / 2, 0],
                [0, f_px, height / 2, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ]
        )
        .float()
        .to(device)
    )
    intrinsics_resized = intrinsics.clone()
    intrinsics_resized[0] *= internal_shape[0] / width
    intrinsics_resized[1] *= internal_shape[1] / height

    unprojection_matrix = get_unprojection_matrix(
        torch.eye(4, device=device),
        intrinsics_resized,
        internal_shape,
    )

    return gaussians_ndc, unprojection_matrix


@torch.inference_mode()
def predict_mobile_scene(
    predictor: RGBGaussianPredictor,
    image: np.ndarray,
    f_px: float,
    device: torch.device,
) -> PackedGaussianScene:
    """Predict the 22-byte/Gaussian metric scene without covariance SVD."""
    gaussians_ndc, unprojection_matrix = predict_image_ndc(predictor, image, f_px, device)
    covariance_scene = gaussian_covariance_scene(gaussians_ndc, unprojection_matrix)
    return pack_gaussian_scene(covariance_scene)
