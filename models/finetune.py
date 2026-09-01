"""
Fine-tuning head for pretrained models.

Adapts pretrained models (Wav2Vec2, XLS-R) for anti-spoofing classification
by adding trainable layers on top of frozen or partially-frozen backbones.
"""

import torch
import torch.nn as nn
from typing import Optional, List


class FinetunHead(nn.Module):
    """
    Fine-tuning head for pretrained speech models.
    
    Typical usage:
    - Load pretrained Wav2Vec2/XLS-R
    - Optionally freeze backbone
    - Add fine-tuning head on top
    - Train end-to-end or head-only
    """
    
    def __init__(
        self,
        input_size: int,  # Hidden size of pretrained model (e.g., 768 for XLS-R-300m)
        hidden_sizes: List[int] = [128, 64],
        dropout_rate: float = 0.1,
        num_classes: int = 2,
        pooling_type: str = "mean",
    ):
        """
        Initialize fine-tuning head.
        
        Args:
            input_size: Hidden dimension of pretrained model
            hidden_sizes: Intermediate layer sizes
            dropout_rate: Dropout probability
            num_classes: Number of output classes
            pooling_type: "mean", "max", or "attention"
        """
        super().__init__()
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.dropout_rate = dropout_rate
        self.num_classes = num_classes
        self.pooling_type = pooling_type
        
        if pooling_type == "attention":
            self.pooler = AttentionPooling(input_size)
        else:
            self.pooler = None
        
        layers = []
        prev_size = input_size
        
        # Hidden layers
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, num_classes))
        
        self.layers = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through fine-tuning head.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size) or (batch_size, input_size)
        
        Returns:
            Logits of shape (batch_size, num_classes)
        """
        if x.dim() == 3:
            if self.pooling_type == "attention":
                x = self.pooler(x)
            elif self.pooling_type == "max":
                x = x.max(dim=1)[0]
            else:
                x = x.mean(dim=1)
        elif x.dim() > 3:
            x = x.view(x.shape[0], -1)
        
        logits = self.layers(x)
        return logits


class AttentionPooling(nn.Module):
    """
    Attention-based pooling for temporal dimension reduction.
    
    Learns to weight different time steps in the sequence and combines them.
    """
    
    def __init__(self, input_size: int):
        """
        Initialize attention pooling.
        
        Args:
            input_size: Dimension of input features
        """
        super().__init__()
        # TODO: Implement attention mechanism
        # - Linear layer for attention scores
        # - Softmax to get weights
        # - Weighted sum across time
        self.attention = nn.Sequential(
            nn.Linear(input_size, 1),
            nn.Softmax(dim=1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply attention pooling.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
        
        Returns:
            Pooled tensor of shape (batch_size, input_size)
        """
        # Compute attention weights
        attention_weights = self.attention(x)  # (batch_size, seq_len, 1)
        
        # Weighted sum across time
        weighted = x * attention_weights  # (batch_size, seq_len, input_size)
        output = weighted.sum(dim=1)  # (batch_size, input_size)
        
        return output


class PretrainedWrapper(nn.Module):
    """
    Wrapper combining pretrained backbone with fine-tuning head.
    
    Manages backbone freezing, gradient flow, and end-to-end training.
    """
    
    def __init__(
        self,
        backbone: nn.Module,
        head: nn.Module,
        freeze_backbone: bool = True,
    ):
        """
        Initialize wrapper.
        
        Args:
            backbone: Pretrained model (Wav2Vec2, XLS-R)
            head: Fine-tuning head on top
            freeze_backbone: Whether to freeze backbone weights
        """
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.freeze_backbone = freeze_backbone
        
        if freeze_backbone:
            self.freeze_backbone_weights()
    
    def freeze_backbone_weights(self) -> None:
        """Freeze backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone_weights(self) -> None:
        """Unfreeze backbone parameters for fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through backbone and head.
        
        Args:
            x: Audio input of shape (batch_size, num_samples)
        
        Returns:
            Logits of shape (batch_size, num_classes)
        
        TODO: Implement combined forward pass
        - Pass input through backbone
        - Extract features from backbone output
        - Pass features through head
        - Return logits
        """
        # Pass through backbone
        features = self.backbone(x)
        
        # If backbone returns tuple (like transformers do), extract last hidden state
        if isinstance(features, tuple):
            features = features[0]  # Get last_hidden_state
        
        # Pass through head
        logits = self.head(features)
        
        return logits


def create_finetune_model(
    backbone_model: nn.Module,
    backbone_output_dim: int,
    head_hidden_sizes: List[int] = [128, 64],
    freeze_backbone: bool = True,
    pooling_type: str = "mean",
) -> PretrainedWrapper:
    """
    Create fine-tuning model combining backbone and head.
    
    Args:
        backbone_model: Pretrained model
        backbone_output_dim: Hidden dimension of backbone
        head_hidden_sizes: Sizes for head layers
        freeze_backbone: Whether to freeze backbone
        pooling_type: "mean", "max", or "attention"
    
    Returns:
        Complete fine-tuning model
    """
    head = FinetunHead(
        input_size=backbone_output_dim,
        hidden_sizes=head_hidden_sizes,
    )
    
    wrapper = PretrainedWrapper(
        backbone=backbone_model,
        head=head,
        freeze_backbone=freeze_backbone,
    )
    
    return wrapper
