"""
Custom loss functions for anti-spoofing.

Includes standard cross-entropy and One-Class Softmax (OC-Softmax)
for open-set and few-shot scenarios.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class CrossEntropyLoss(nn.Module):
    """Standard cross-entropy loss with optional class weighting."""
    
    def __init__(
        self,
        num_classes: int = 2,
        class_weights: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ):
        """
        Initialize cross-entropy loss.
        
        Args:
            num_classes: Number of classes
            class_weights: Optional class weights for imbalanced data
            reduction: "mean", "sum", or "none"
        """
        super().__init__()
        self.num_classes = num_classes
        self.class_weights = class_weights
        self.reduction = reduction
    
    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute cross-entropy loss.
        
        Args:
            logits: Model output of shape (batch_size, num_classes)
            labels: Ground truth labels of shape (batch_size,)
        
        Returns:
            Loss scalar (or tensor if reduction="none")
        """
        loss_fn = nn.CrossEntropyLoss(
            weight=self.class_weights,
            reduction=self.reduction,
        )
        return loss_fn(logits, labels)


class OCsoftmax(nn.Module):
    """
    One-Class Softmax (OC-Softmax) loss.
    
    Combines ideas from one-class classification and softmax loss.
    Useful for scenarios where one class (bona-fide) is known well
    and the other class (spoofing) is diverse and partially unknown.
    
    Reference: "Large Margin Cosine Loss for Deep Face Recognition"
    """
    
    def __init__(
        self,
        num_classes: int = 2,
        feat_dim: int = 128,
        margin: float = 0.2,
        scale: float = 64.0,
    ):
        """
        Initialize OC-Softmax loss.
        
        Args:
            num_classes: Number of classes
            feat_dim: Feature dimension (before classification head)
            margin: Margin parameter
            scale: Scale parameter for logits
        """
        super().__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.margin = margin
        self.scale = scale
        
        # TODO: Implement OC-Softmax parameters
        # - Weight matrix for class centers
        # - Learnable parameters m (margin) and s (scale)
        # Initialize weight matrix for class centers
        self.weight = nn.Parameter(torch.randn(feat_dim, num_classes))
        nn.init.kaiming_uniform_(self.weight)
    
    def forward(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute OC-Softmax loss.
        
        Args:
            features: Feature vectors of shape (batch_size, feat_dim)
            labels: Ground truth labels of shape (batch_size,)
        
        Returns:
            Loss scalar
        
        TODO: Implement OC-Softmax computation
        - Normalize features
        - Normalize weight matrix
        - Compute cosine similarity between features and class centers
        - Apply margin to target class
        - Apply scale to logits
        - Compute softmax cross-entropy
        """
        # Normalize features
        features_normalized = F.normalize(features, p=2, dim=1)
        
        # Normalize weight matrix
        weight_normalized = F.normalize(self.weight, p=2, dim=0)
        
        # Compute cosine similarity (logits)
        logits = torch.matmul(features_normalized, weight_normalized) * self.scale
        
        # Apply margin to target class without in-place mutation
        margin_mask = torch.zeros_like(logits)
        margin_mask.scatter_(1, labels.unsqueeze(1), self.margin * self.scale)
        logits = logits - margin_mask
        
        # Compute cross-entropy loss
        loss = F.cross_entropy(logits, labels)
        return loss


class FocalLoss(nn.Module):
    """
    Focal loss for handling class imbalance.
    
    Focuses training on hard examples by down-weighting easy examples.
    Useful when spoofing detection is skewed towards bona-fide samples.
    
    Reference: "Focal Loss for Dense Object Detection"
    """
    
    def __init__(
        self,
        num_classes: int = 2,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        """
        Initialize focal loss.
        
        Args:
            num_classes: Number of classes
            alpha: Class weights (like in weighted cross-entropy)
            gamma: Focusing parameter (0 reduces to cross-entropy)
            reduction: "mean", "sum", or "none"
        """
        super().__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute focal loss.
        
        Args:
            logits: Model output of shape (batch_size, num_classes)
            labels: Ground truth labels of shape (batch_size,)
        
        Returns:
            Loss scalar
        
        TODO: Implement focal loss computation
        - Compute cross-entropy
        - Compute probability of true class
        - Apply focal term: (1 - p_t)^gamma * ce_loss
        - Apply class weights if alpha is provided
        """
        # Compute cross-entropy loss
        ce_loss = F.cross_entropy(logits, labels, reduction='none')
        
        # Compute probability of true class
        p = torch.exp(-ce_loss)
        
        # Apply focal term: (1 - p_t)^gamma
        focal_weight = (1 - p) ** self.gamma
        focal_loss = focal_weight * ce_loss
        
        # Apply class weights if alpha is provided
        if self.alpha is not None:
            self.alpha = self.alpha.to(focal_loss.device)
            focal_loss = self.alpha[labels] * focal_loss
        
        # Apply reduction
        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


def get_loss(
    loss_type: str = "cross_entropy",
    **kwargs,
) -> nn.Module:
    """
    Get loss function by name.
    
    Args:
        loss_type: "cross_entropy", "oc_softmax", or "focal"
        **kwargs: Loss-specific arguments
    
    Returns:
        Loss module instance
    """
    if loss_type == "cross_entropy":
        return CrossEntropyLoss(**kwargs)
    elif loss_type == "oc_softmax":
        return OCsoftmax(**kwargs)
    elif loss_type == "focal":
        return FocalLoss(**kwargs)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
