"""
MLP Baseline Model for anti-spoofing classification.

A simple multilayer perceptron that operates on classical features (LFCC/MFCC).
This serves as a baseline for comparison with more complex architectures.
"""

import torch
import torch.nn as nn
from typing import Optional, List


class MLPBaseline(nn.Module):
    """Simple MLP baseline model for binary anti-spoofing classification."""
    
    def __init__(
        self,
        input_size: int,
        hidden_sizes: List[int] = [256, 128],
        dropout_rate: float = 0.5,
        num_classes: int = 2,  # Binary: bona-fide vs spoof
    ):
        """
        Initialize MLP baseline.
        
        Args:
            input_size: Dimension of input features (flattened)
            hidden_sizes: List of hidden layer sizes
            dropout_rate: Dropout probability
            num_classes: Number of output classes (2 for binary classification)
        """
        super().__init__()
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.dropout_rate = dropout_rate
        self.num_classes = num_classes
        
        # TODO: Implement architecture
        # - Create linear layers with specified hidden sizes
        # - Add ReLU activations between layers
        # - Add Dropout layers for regularization
        # - Final output layer with num_classes outputs
        # - Consider batch normalization for stability
        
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
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, input_size)
        
        Returns:
            Logits of shape (batch_size, num_classes)
        
        TODO: Implement forward pass
        - Flatten input if needed
        - Pass through layers
        - Return raw logits (loss function will apply softmax/sigmoid)
        """
        # Flatten if input is 3D or higher dimensional
        if x.dim() > 2:
            x = x.view(x.shape[0], -1)
        return self.layers(x)
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get predicted probabilities.
        
        Args:
            x: Input tensor
        
        Returns:
            Probability tensor of shape (batch_size, num_classes)
        """
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)


class ResidualBlock(nn.Module):
    """Residual block for MLP architecture."""
    def __init__(self, dim: int, dropout_rate: float = 0.5):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.fc1(x)
        out = self.norm1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.norm2(out)
        out = out + residual
        return self.relu(out)


class ResNetMLPBaseline(nn.Module):
    """
    MLP baseline with residual connections for improved training.
    
    This variant adds skip connections to facilitate gradient flow
    through deep networks.
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_sizes: List[int] = [256, 256, 128],
        dropout_rate: float = 0.5,
        num_classes: int = 2,
    ):
        """
        Initialize ResNet-style MLP.
        
        Args:
            input_size: Dimension of input features
            hidden_sizes: List of hidden layer sizes
            dropout_rate: Dropout probability
            num_classes: Number of output classes
        """
        super().__init__()
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.dropout_rate = dropout_rate
        self.num_classes = num_classes
        
        # Input projection
        first_dim = hidden_sizes[0]
        self.input_proj = nn.Sequential(
            nn.Linear(input_size, first_dim),
            nn.LayerNorm(first_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        )
        
        blocks = []
        curr_dim = first_dim
        for h_dim in hidden_sizes:
            if h_dim != curr_dim:
                blocks.append(nn.Linear(curr_dim, h_dim))
                blocks.append(nn.LayerNorm(h_dim))
                blocks.append(nn.ReLU())
                curr_dim = h_dim
            blocks.append(ResidualBlock(curr_dim, dropout_rate=dropout_rate))
        
        self.blocks = nn.Sequential(*blocks)
        self.classifier = nn.Linear(curr_dim, num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with residual connections.
        
        Args:
            x: Input tensor of shape (batch_size, input_size)
        
        Returns:
            Logits of shape (batch_size, num_classes)
        """
        if x.dim() > 2:
            x = x.view(x.shape[0], -1)
        x = self.input_proj(x)
        x = self.blocks(x)
        return self.classifier(x)



def create_baseline(
    feature_type: str,
    feature_dim: int,
    hidden_sizes: List[int] = [256, 128],
    model_type: str = "mlp",
) -> nn.Module:
    """
    Factory function to create baseline model.
    
    Args:
        feature_type: "lfcc", "mfcc", etc.
        feature_dim: Dimension of features
        hidden_sizes: Hidden layer sizes
        model_type: "mlp" or "resnet_mlp"
    
    Returns:
        Model instance
    """
    if model_type == "mlp":
        return MLPBaseline(input_size=feature_dim, hidden_sizes=hidden_sizes)
    elif model_type == "resnet_mlp":
        return ResNetMLPBaseline(input_size=feature_dim, hidden_sizes=hidden_sizes)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
