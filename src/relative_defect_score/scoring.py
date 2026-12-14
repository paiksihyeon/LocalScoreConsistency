"""Relative Defect Score for patch-level anomaly score maps."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def relative_defect_score(
    scores: torch.Tensor,
    neighborhood_size: int = 9,
    alpha: float = 0.25,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """Apply Relative Defect Score to a baseline anomaly score map.

    Args:
        scores: Floating-point, finite, non-negative scores with shape ``[H, W]``,
            ``[B, H, W]``, or ``[B, 1, H, W]``.
        neighborhood_size: Odd local-window size greater than or equal to 3.
        alpha: Non-negative suppression coefficient.
        epsilon: Positive numerical stability constant.

    Returns:
        A tensor with the same shape, dtype, and device as ``scores``.

    The centered neighborhood includes the current position. At boundaries,
    only valid grid positions contribute to the neighborhood mean.
    """
    if not isinstance(scores, torch.Tensor):
        raise TypeError("scores must be a torch.Tensor")
    if scores.ndim not in (2, 3, 4):
        raise ValueError("scores must have shape [H,W], [B,H,W], or [B,1,H,W]")
    if scores.ndim == 4 and scores.shape[1] != 1:
        raise ValueError("a four-dimensional scores tensor must have one channel")
    if not scores.is_floating_point():
        raise TypeError("scores must use a floating-point dtype")
    if not bool(torch.isfinite(scores).all().item()):
        raise ValueError("scores contains NaN or Inf")
    if bool((scores < 0).any().item()):
        raise ValueError("scores must be non-negative")

    size = int(neighborhood_size)
    coefficient = float(alpha)
    stability = float(epsilon)
    if size < 3 or size % 2 == 0:
        raise ValueError("neighborhood_size must be an odd integer greater than or equal to 3")
    if coefficient < 0:
        raise ValueError("alpha must be non-negative")
    if stability <= 0:
        raise ValueError("epsilon must be positive")

    original_ndim = scores.ndim
    values = scores
    if original_ndim == 2:
        values = values[None, None]
    elif original_ndim == 3:
        values = values[:, None]

    kernel = torch.ones((1, 1, size, size), dtype=values.dtype, device=values.device)
    padding = size // 2

    # Equation (1): W(p) includes p; padding is excluded from |W(p)|.
    neighbor_sum = F.conv2d(values, kernel, padding=padding)
    valid_neighbor_count = F.conv2d(torch.ones_like(values), kernel, padding=padding)
    neighbor_mean = neighbor_sum / valid_neighbor_count

    # Equations (2)--(4).
    consistency_ratio = neighbor_mean / (values + stability)
    gamma = torch.clamp(1.0 - coefficient * consistency_ratio, min=0.0)
    final_scores = values * gamma

    if original_ndim == 2:
        return final_scores[0, 0]
    if original_ndim == 3:
        return final_scores[:, 0]
    return final_scores
