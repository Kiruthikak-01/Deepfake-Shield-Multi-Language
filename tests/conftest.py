"""Pytest configuration and fixtures."""

import pytest
import torch
import numpy as np


@pytest.fixture
def device():
    """Get device (cuda if available, else cpu)."""
    return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture
def random_seed():
    """Set random seed for reproducibility."""
    torch.manual_seed(42)
    np.random.seed(42)
    return 42


@pytest.fixture
def dummy_audio():
    """Create dummy audio tensor."""
    # 4 seconds of audio at 16kHz
    duration = 4.0
    sr = 16000
    num_samples = int(sr * duration)
    # Generate random audio
    audio = np.random.randn(num_samples).astype(np.float32)
    return torch.from_numpy(audio).unsqueeze(0)  # (1, num_samples)


@pytest.fixture
def dummy_batch():
    """Create dummy batch for testing."""
    batch_size = 4
    feature_dim = 256
    seq_len = 100
    features = torch.randn(batch_size, seq_len, feature_dim)
    labels = torch.randint(0, 2, (batch_size,))
    return features, labels
