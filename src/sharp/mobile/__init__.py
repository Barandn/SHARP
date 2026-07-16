"""Mobile-oriented SHARP inference data structures.

The mobile path keeps Gaussians as means plus covariance matrices.  Unlike the
PLY compatibility path, it never decomposes transformed covariances back into
quaternions and scales, avoiding a CPU/float64 SVD per Gaussian.
"""

from .scene import (
    GaussianCovarianceScene,
    PackedGaussianScene,
    PackedSceneMetadata,
    covariance_components_to_matrices,
    gaussian_covariance_scene,
    load_packed_gaussian_scene_binary,
    load_packed_gaussian_scene,
    pack_gaussian_scene,
    save_packed_gaussian_scene,
    save_packed_gaussian_scene_binary,
)

__all__ = [
    "GaussianCovarianceScene",
    "PackedGaussianScene",
    "PackedSceneMetadata",
    "covariance_components_to_matrices",
    "gaussian_covariance_scene",
    "load_packed_gaussian_scene_binary",
    "load_packed_gaussian_scene",
    "pack_gaussian_scene",
    "save_packed_gaussian_scene",
    "save_packed_gaussian_scene_binary",
]
