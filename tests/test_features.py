"""Tests for feature extraction."""

import pytest
import torch
import numpy as np
from features.classical import LFCCExtractor, MFCCExtractor
from features.pretrained import Wav2Vec2Extractor, XLSRExtractor


class TestClassicalFeatures:
    """Test classical feature extraction."""
    
    def test_lfcc_extraction(self):
        """Test LFCC extraction.
        
        TODO: Implement test
        - Create LFCC extractor
        - Generate test audio
        - Extract features
        - Check output shape
        """
        extractor = LFCCExtractor(n_lfcc=13)
        
        # Generate test audio
        audio = torch.randn(1, 16000)  # 1 second at 16kHz
        
        # Extract features
        features = extractor.extract(audio)
        
        # Check shape
        assert features.shape[0] == 13  # n_lfcc
        assert features.shape[1] > 0  # time dimension
    
    def test_mfcc_extraction(self):
        """Test MFCC extraction.
        
        TODO: Implement test
        - Create MFCC extractor
        - Generate test audio
        - Extract features
        - Check output shape
        """
        extractor = MFCCExtractor(n_mfcc=13)
        
        # Generate test audio
        audio = torch.randn(1, 16000)  # 1 second at 16kHz
        
        # Extract features
        features = extractor.extract(audio)
        
        # Check shape
        assert features.shape[0] == 13  # n_mfcc
        assert features.shape[1] > 0  # time dimension
    
    def test_feature_dimensions(self):
        """Test that feature dimensions match configuration.
        
        TODO: Implement test
        """
        lfcc_extractor = LFCCExtractor(n_lfcc=13)
        mfcc_extractor = MFCCExtractor(n_mfcc=13)
        
        # Test audio
        audio = torch.randn(1, 16000)
        
        # Extract
        lfcc_feat = lfcc_extractor.extract(audio)
        mfcc_feat = mfcc_extractor.extract(audio)
        
        # Check dimensions
        assert lfcc_feat.shape[0] == 13
        assert mfcc_feat.shape[0] == 13
        assert lfcc_feat.shape[1] == mfcc_feat.shape[1]  # Same temporal dimension


class TestPretrainedFeatures:
    """Test pretrained feature extraction."""
    
    @pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="CUDA not available"
    )
    def test_wav2vec2_loading(self):
        """Test Wav2Vec2 model loading.
        
        TODO: Implement test
        - Load Wav2Vec2 model
        - Check model is in eval mode
        - Check model is on correct device
        """
        extractor = Wav2Vec2Extractor(device="cuda" if torch.cuda.is_available() else "cpu")
        extractor.load_model()
        
        # Check model loaded
        assert extractor.model is not None
        assert extractor.processor is not None
        
        # Check eval mode
        assert not extractor.model.training
    
    @pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="CUDA not available"
    )
    def test_wav2vec2_extraction(self):
        """Test Wav2Vec2 feature extraction.
        
        TODO: Implement test
        - Load model
        - Extract features from test audio
        - Check output shape
        """
        extractor = Wav2Vec2Extractor(device="cuda" if torch.cuda.is_available() else "cpu")
        
        # Generate test audio
        audio = torch.randn(1, 16000)
        
        # Extract features
        features = extractor.extract(audio)
        
        # Check shape (time_steps, hidden_size)
        assert len(features.shape) == 2
        assert features.shape[0] > 0  # time steps
        assert features.shape[1] > 0  # hidden size
    
    @pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="CUDA not available"
    )
    def test_xlsr_extraction(self):
        """Test XLS-R feature extraction.
        
        TODO: Implement test
        """
        extractor = XLSRExtractor(device="cuda" if torch.cuda.is_available() else "cpu")
        
        # Generate test audio
        audio = torch.randn(1, 16000)
        
        # Extract features
        features = extractor.extract(audio)
        
        # Check shape (time_steps, hidden_size)
        assert len(features.shape) == 2
        assert features.shape[0] > 0  # time steps
        assert features.shape[1] > 0  # hidden size
