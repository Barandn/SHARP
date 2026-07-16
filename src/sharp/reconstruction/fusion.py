"""Evidence-gated, bounded-memory fusion of posed SHARP Gaussian maps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import covariance_components_to_matrices, covariance_matrices_to_components

_COORDINATE_BIAS = 1 << 20
_COORDINATE_LIMIT = _COORDINATE_BIAS - 1


@dataclass(frozen=True)
class GaussianCandidates:
    """One frame's physically validated Gaussian candidates in world space."""

    means: np.ndarray
    covariance: np.ndarray
    colors: np.ndarray
    alpha: np.ndarray
    weights: np.ndarray
    view_bits: np.ndarray


@dataclass(frozen=True)
class FusedGaussians:
    """Verified world Gaussians and their evidence diagnostics."""

    means: np.ndarray
    covariance: np.ndarray
    rgba: np.ndarray
    support: np.ndarray
    view_count: np.ndarray
    conflicts: np.ndarray
    weights: np.ndarray


def _voxel_keys(means: np.ndarray, voxel_size: float) -> np.ndarray:
    coordinates = np.floor(np.asarray(means) / voxel_size).astype(np.int64)
    if np.any(np.abs(coordinates) > _COORDINATE_LIMIT):
        raise ValueError("Gaussian world coordinates exceed the supported metric range")
    shifted = coordinates + _COORDINATE_BIAS
    return (shifted[:, 0] << 42) | (shifted[:, 1] << 21) | shifted[:, 2]


def _popcount(values: np.ndarray) -> np.ndarray:
    bytes_view = np.ascontiguousarray(values, dtype=np.uint64).view(np.uint8).reshape(-1, 8)
    lookup = np.asarray([int(index).bit_count() for index in range(256)], dtype=np.uint8)
    return lookup[bytes_view].sum(axis=1).astype(np.uint8)


class EvidenceFusion:
    """Fuse only cross-view-consistent evidence; never complete unseen geometry."""

    def __init__(
        self,
        *,
        voxel_size: float = 0.015,
        distance_tolerance: float = 0.035,
        color_tolerance: float = 0.35,
    ) -> None:
        if voxel_size <= 0 or distance_tolerance <= 0 or color_tolerance <= 0:
            raise ValueError("Fusion tolerances must be positive")
        self.voxel_size = voxel_size
        self.distance_tolerance = max(distance_tolerance, voxel_size * 1.75)
        self.color_tolerance = color_tolerance
        self.keys = np.empty(0, dtype=np.int64)
        self.means = np.empty((0, 3), dtype=np.float32)
        self.covariance = np.empty((0, 6), dtype=np.float32)
        self.colors = np.empty((0, 3), dtype=np.float32)
        self.color_m2 = np.empty((0, 3), dtype=np.float32)
        self.alpha = np.empty(0, dtype=np.float32)
        self.weights = np.empty(0, dtype=np.float32)
        self.support = np.empty(0, dtype=np.uint16)
        self.view_bits = np.empty(0, dtype=np.uint64)
        self.conflicts = np.empty(0, dtype=np.uint16)

    @property
    def count(self) -> int:
        """Return the number of provisional world voxels."""
        return len(self.keys)

    def integrate(self, candidates: GaussianCandidates) -> int:
        """Integrate one keyframe after per-voxel de-duplication."""
        candidates = self._validate(candidates)
        if len(candidates.means) == 0:
            return 0
        keys = _voxel_keys(candidates.means, self.voxel_size)
        order = np.lexsort((-candidates.weights, keys))
        ordered_keys = keys[order]
        first = np.r_[True, ordered_keys[1:] != ordered_keys[:-1]]
        selected = order[first]
        keys = keys[selected]
        sort = np.argsort(keys)
        selected = selected[sort]
        keys = keys[sort]
        means = candidates.means[selected]
        covariance = candidates.covariance[selected]
        colors = candidates.colors[selected]
        alpha = candidates.alpha[selected]
        weights = candidates.weights[selected]
        view_bits = candidates.view_bits[selected]

        if self.count == 0:
            self.keys = keys
            self.means = means.copy()
            self.covariance = covariance.copy()
            self.colors = colors.copy()
            self.color_m2 = np.zeros_like(colors)
            self.alpha = alpha.copy()
            self.weights = weights.copy()
            self.support = np.ones(len(keys), dtype=np.uint16)
            self.view_bits = view_bits.copy()
            self.conflicts = np.zeros(len(keys), dtype=np.uint16)
            return len(keys)

        positions = np.searchsorted(self.keys, keys)
        common_new = positions < self.count
        common_new[common_new] &= self.keys[positions[common_new]] == keys[common_new]
        new_indices = np.flatnonzero(common_new)
        old_indices = positions[common_new]
        if len(new_indices):
            distances = np.linalg.norm(self.means[old_indices] - means[new_indices], axis=1)
            color_distance = np.linalg.norm(self.colors[old_indices] - colors[new_indices], axis=1)
            consistent = (distances <= self.distance_tolerance) & (
                color_distance <= self.color_tolerance
            )
            self._fuse_common(
                old_indices[consistent],
                means[new_indices[consistent]],
                covariance[new_indices[consistent]],
                colors[new_indices[consistent]],
                alpha[new_indices[consistent]],
                weights[new_indices[consistent]],
                view_bits[new_indices[consistent]],
            )
            conflict_indices = old_indices[~consistent]
            self.conflicts[conflict_indices] = np.minimum(
                np.iinfo(np.uint16).max, self.conflicts[conflict_indices].astype(np.uint32) + 1
            ).astype(np.uint16)

        unique = ~common_new
        if np.any(unique):
            self._append(
                keys[unique],
                means[unique],
                covariance[unique],
                colors[unique],
                alpha[unique],
                weights[unique],
                view_bits[unique],
            )
        return int(np.count_nonzero(unique) + len(new_indices))

    def _fuse_common(
        self,
        indices: np.ndarray,
        means: np.ndarray,
        covariance: np.ndarray,
        colors: np.ndarray,
        alpha: np.ndarray,
        weights: np.ndarray,
        view_bits: np.ndarray,
    ) -> None:
        if not len(indices):
            return
        old_weight = self.weights[indices].astype(np.float64)
        new_weight = weights.astype(np.float64)
        total = old_weight + new_weight
        old_mean = self.means[indices].astype(np.float64)
        new_mean = means.astype(np.float64)
        combined_mean = (
            old_mean * old_weight[:, None] + new_mean * new_weight[:, None]
        ) / total[:, None]
        old_cov = covariance_components_to_matrices(self.covariance[indices])
        new_cov = covariance_components_to_matrices(covariance)
        old_delta = old_mean - combined_mean
        new_delta = new_mean - combined_mean
        combined_cov = (
            old_weight[:, None, None]
            * (old_cov + old_delta[:, :, None] * old_delta[:, None, :])
            + new_weight[:, None, None]
            * (new_cov + new_delta[:, :, None] * new_delta[:, None, :])
        ) / total[:, None, None]

        old_color = self.colors[indices].astype(np.float64)
        color_delta = colors - old_color
        combined_color = old_color + color_delta * (new_weight / total)[:, None]
        self.color_m2[indices] += (
            color_delta * (colors - combined_color) * new_weight[:, None]
        ).astype(np.float32)
        self.means[indices] = combined_mean.astype(np.float32)
        self.covariance[indices] = covariance_matrices_to_components(combined_cov).astype(
            np.float32
        )
        self.colors[indices] = combined_color.astype(np.float32)
        self.alpha[indices] = 1.0 - (1.0 - self.alpha[indices]) * (1.0 - alpha)
        self.weights[indices] = np.minimum(total, 64.0).astype(np.float32)
        self.support[indices] = np.minimum(
            np.iinfo(np.uint16).max, self.support[indices].astype(np.uint32) + 1
        ).astype(np.uint16)
        self.view_bits[indices] |= view_bits

    def _append(self, keys, means, covariance, colors, alpha, weights, view_bits) -> None:
        self.keys = np.concatenate((self.keys, keys))
        self.means = np.concatenate((self.means, means))
        self.covariance = np.concatenate((self.covariance, covariance))
        self.colors = np.concatenate((self.colors, colors))
        self.color_m2 = np.concatenate((self.color_m2, np.zeros_like(colors)))
        self.alpha = np.concatenate((self.alpha, alpha))
        self.weights = np.concatenate((self.weights, weights))
        self.support = np.concatenate((self.support, np.ones(len(keys), np.uint16)))
        self.view_bits = np.concatenate((self.view_bits, view_bits))
        self.conflicts = np.concatenate((self.conflicts, np.zeros(len(keys), np.uint16)))
        order = np.argsort(self.keys)
        for name in (
            "keys",
            "means",
            "covariance",
            "colors",
            "color_m2",
            "alpha",
            "weights",
            "support",
            "view_bits",
            "conflicts",
        ):
            setattr(self, name, getattr(self, name)[order])

    def finalize(
        self,
        *,
        minimum_support: int = 2,
        minimum_view_bins: int = 2,
        maximum_conflict_ratio: float = 0.34,
        maximum_color_std: float = 0.22,
        max_gaussians: int = 4_000_000,
    ) -> FusedGaussians:
        """Return only multi-view verified, static, photometrically stable Gaussians."""
        view_count = _popcount(self.view_bits)
        denominator = np.maximum(self.weights[:, None], 1e-6)
        color_std = np.sqrt(np.maximum(self.color_m2 / denominator, 0)).max(axis=1)
        conflict_ratio = self.conflicts / np.maximum(
            self.support.astype(np.float32) + self.conflicts, 1
        )
        keep = (
            (self.support >= minimum_support)
            & (view_count >= minimum_view_bins)
            & (conflict_ratio <= maximum_conflict_ratio)
            & (color_std <= maximum_color_std)
        )
        selected = np.flatnonzero(keep)
        if len(selected) > max_gaussians:
            score = (
                self.weights[selected]
                * np.sqrt(self.support[selected])
                / (1.0 + self.conflicts[selected] + color_std[selected])
            )
            selected = selected[np.argpartition(score, -max_gaussians)[-max_gaussians:]]
        rgba = np.empty((len(selected), 4), dtype=np.uint8)
        rgba[:, :3] = np.rint(np.clip(self.colors[selected], 0, 1) * 255).astype(np.uint8)
        rgba[:, 3] = np.rint(np.clip(self.alpha[selected], 0, 1) * 255).astype(np.uint8)
        return FusedGaussians(
            means=self.means[selected],
            covariance=self.covariance[selected],
            rgba=rgba,
            support=self.support[selected],
            view_count=view_count[selected],
            conflicts=self.conflicts[selected],
            weights=self.weights[selected],
        )

    @staticmethod
    def _validate(candidates: GaussianCandidates) -> GaussianCandidates:
        count = len(candidates.means)
        expected = {
            "means": (count, 3),
            "covariance": (count, 6),
            "colors": (count, 3),
            "alpha": (count,),
            "weights": (count,),
            "view_bits": (count,),
        }
        for name, shape in expected.items():
            if np.asarray(getattr(candidates, name)).shape != shape:
                raise ValueError(f"Candidate {name} must have shape {shape}")
        if not np.all(np.isfinite(candidates.means)) or not np.all(
            np.isfinite(candidates.covariance)
        ):
            raise ValueError("Candidate geometry contains non-finite values")
        return GaussianCandidates(
            means=np.asarray(candidates.means, np.float32),
            covariance=np.asarray(candidates.covariance, np.float32),
            colors=np.asarray(candidates.colors, np.float32),
            alpha=np.asarray(candidates.alpha, np.float32),
            weights=np.asarray(candidates.weights, np.float32),
            view_bits=np.asarray(candidates.view_bits, np.uint64),
        )


__all__ = ["EvidenceFusion", "FusedGaussians", "GaussianCandidates"]
