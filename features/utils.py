"""Feature utility functions."""

import torch
import numpy as np
from typing import Tuple, Optional


def normalize_features(
    features: torch.Tensor,
    method: str = "standardize",
) -> torch.Tensor:
    """
    Normalize feature tensor.
    
    Args:
        features: Feature tensor of shape (n_features, time_steps) or (time_steps, hidden_size)
        method: "standardize" (z-score) or "minmax" normalization
    
    Returns:
        Normalized feature tensor
    
    TODO: Implement normalization
    - Standardize: (x - mean) / std
    - Minmax: (x - min) / (max - min)
    - Handle per-feature or global normalization
    """
    if method == "standardize":
        # Z-score normalization
        mean = features.mean()
        std = features.std()
        return (features - mean) / (std + 1e-8)
    elif method == "minmax":
        # Min-max normalization
        min_val = features.min()
        max_val = features.max()
        return (features - min_val) / (max_val - min_val + 1e-8)
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def concatenate_features(
    *feature_tensors: torch.Tensor,
) -> torch.Tensor:
    """
    Concatenate multiple feature tensors.
    
    Args:
        *feature_tensors: Variable number of feature tensors
    
    Returns:
        Concatenated feature tensor
    
    TODO: Implement concatenation
    - Handle different temporal lengths (pad or truncate)
    - Concatenate along feature dimension
    """
    if not feature_tensors:
        raise ValueError("No feature tensors provided")
    
    # Find minimum temporal length
    min_length = min(f.shape[-1] if f.dim() > 1 else 1 for f in feature_tensors)
    
    # Truncate all features to min length
    truncated = []
    for f in feature_tensors:
        if f.dim() == 1:
            truncated.append(f.unsqueeze(0))
        else:
            truncated.append(f[..., :min_length])
    
    # Concatenate along feature dimension (dim 0)
    return torch.cat(truncated, dim=0)


def compute_statistics(
    features: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute mean and standard deviation of features.
    
    Args:
        features: Feature tensor
    
    Returns:
        Tuple of (mean, std) tensors
    
    TODO: Implement statistics computation
    """
    mean = features.mean(dim=-1, keepdim=False)
    std = features.std(dim=-1, keepdim=False)
    return mean, std


def smooth_features(
    features: torch.Tensor,
    kernel_size: int = 5,
) -> torch.Tensor:
    """
    Apply smoothing to features (e.g., moving average).
    
    Args:
        features: Feature tensor
        kernel_size: Smoothing kernel size
    
    Returns:
        Smoothed feature tensor
    
    TODO: Implement smoothing
    """
    # Padding to maintain shape
    padding = kernel_size // 2
    
    # Create uniform kernel for moving average
    kernel = torch.ones(1, 1, kernel_size) / kernel_size
    
    # Ensure features is 3D for conv1d: (batch, channels, length)
    if features.dim() == 2:
        features = features.unsqueeze(0)
    
    # Apply convolution for smoothing
    smoothed = torch.nn.functional.conv1d(
        features,
        kernel,
        padding=padding
    )
    
    return smoothed.squeeze(0) if smoothed.shape[0] == 1 else smoothed
