"""src/utils/misc.py
Miscellaneous utility functions used across the project.
"""

from __future__ import annotations
import torch
import numpy as np


def denorm(
    img: torch.Tensor,
    imagenet_mean: list[float],
    imagenet_std: list[float],
) -> np.ndarray:
    """Reverse ImageNet normalization for visualization.

    Converts a normalized image tensor back to a standard RGB NumPy array
    with pixel values in the range `[0, 1]`. Useful for displaying model
    inputs or visualizing dataset samples.

    Args:
        img (torch.Tensor): Normalized image tensor of shape `(3, H, W)`.
        imagenet_mean (list[float]): Per-channel ImageNet mean used during normalization.
        imagenet_std (list[float]): Per-channel ImageNet standard deviation.

    Returns:
        np.ndarray: Denormalized RGB image of shape `(H, W, 3)` with values in `[0, 1]`.
    """
    x = img.clone().cpu()
    for c, (m, s) in enumerate(zip(imagenet_mean, imagenet_std)):
        x[c] = x[c] * s + m
    x = x.clamp(0, 1).permute(1, 2, 0).numpy()
    return x
