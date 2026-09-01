"""Tests for model architectures."""

import pytest
import torch
from models.baseline import MLPBaseline
from models.finetune import FinetunHead
from models.losses import CrossEntropyLoss, OCsoftmax, FocalLoss


class TestMLPBaseline:
    """Test MLP baseline model."""
    
    @pytest.fixture
    def model(self):
        """Create MLP baseline instance."""
        return MLPBaseline(
            input_size=256,
            hidden_sizes=[128, 64],
            num_classes=2,
        )
    
    def test_initialization(self, model):
        """Test model initialization."""
        assert model.layers is not None
        assert len(list(model.parameters())) > 0
        assert model.num_classes == 2
        assert model.input_size == 256
    
    def test_forward_pass(self, model):
        """Test forward pass."""
        x = torch.randn(8, 256)
        out = model(x)
        assert out.shape == (8, 2)
        assert out.dtype == torch.float32
    
    def test_predict_proba(self, model):
        """Test probability prediction."""
        x = torch.randn(8, 256)
        probs = model.predict_proba(x)
        assert probs.shape == (8, 2)
        assert torch.all(probs >= 0.0) and torch.all(probs <= 1.0)
        assert torch.allclose(probs.sum(dim=1), torch.ones(8))


class TestFinetunHead:
    """Test fine-tuning head."""
    
    def test_initialization(self):
        """Test head initialization."""
        head = FinetunHead(input_size=768, hidden_sizes=[128, 64])
        assert head.input_size == 768
        assert len(list(head.parameters())) > 0
    
    def test_forward_pass(self):
        """Test forward pass with pooling."""
        head = FinetunHead(input_size=768, hidden_sizes=[128, 64], pooling_type="mean")
        x = torch.randn(4, 50, 768)  # batch_size=4, seq_len=50, hidden_size=768
        out = head(x)
        assert out.shape == (4, 2)


class TestLosses:
    """Test loss functions."""
    
    def test_cross_entropy_loss(self):
        """Test cross-entropy loss."""
        loss_fn = CrossEntropyLoss()
        logits = torch.randn(8, 2)
        labels = torch.randint(0, 2, (8,))
        loss = loss_fn(logits, labels)
        assert loss.dim() == 0  # scalar
        assert loss.item() >= 0.0
    
    def test_focal_loss(self):
        """Test focal loss."""
        loss_fn = FocalLoss(gamma=2.0)
        logits = torch.randn(8, 2)
        labels = torch.randint(0, 2, (8,))
        loss = loss_fn(logits, labels)
        assert loss.dim() == 0
        assert loss.item() >= 0.0
    
    def test_oc_softmax_loss(self):
        """Test OC-Softmax loss."""
        loss_fn = OCsoftmax(feat_dim=64, num_classes=2)
        feats = torch.randn(8, 64)
        labels = torch.randint(0, 2, (8,))
        loss = loss_fn(feats, labels)
        assert loss.dim() == 0
        assert loss.item() >= 0.0
    
    def test_loss_with_class_weights(self):
        """Test loss with class weights for imbalance."""
        weights = torch.tensor([0.2, 0.8])
        loss_fn = CrossEntropyLoss(class_weights=weights)
        logits = torch.randn(8, 2)
        labels = torch.randint(0, 2, (8,))
        loss = loss_fn(logits, labels)
        assert loss.dim() == 0

