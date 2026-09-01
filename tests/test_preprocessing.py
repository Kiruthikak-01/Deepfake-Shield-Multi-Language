"""Tests for preprocessing module."""

import pytest
import numpy as np
import torch
from data.preprocess import AudioPreprocessor


class TestAudioPreprocessor:
    """Test audio preprocessing."""
    
    @pytest.fixture
    def preprocessor(self):
        """Create preprocessor instance."""
        return AudioPreprocessor(
            sample_rate=16000,
            duration=4.0,
        )
    
    def test_load_audio(self, preprocessor):
        """Test audio loading.
        
        TODO: Implement test
        - Create test audio file
        - Load with preprocessor
        - Check sample rate and duration
        """
        # Create simple test audio
        sr = 16000
        duration = 2.0
        audio = np.sin(2 * np.pi * 440 * np.linspace(0, duration, int(sr * duration)))
        
        # Save test audio
        import soundfile as sf
        import tempfile
        import os
        with tempfile.TemporaryDirectory() as tmp_dir:
            test_file = os.path.join(tmp_dir, "test.wav")
            sf.write(test_file, audio, sr)
            
            # Load with preprocessor
            loaded_audio, loaded_sr = preprocessor.load_audio(test_file)
            
            # Check
            assert loaded_sr == 16000
            assert isinstance(loaded_audio, np.ndarray)
            assert len(loaded_audio) > 0
    
    def test_vad(self, preprocessor):
        """Test VAD (Voice Activity Detection).
        
        TODO: Implement test
        - Create audio with silence at start/end
        - Apply VAD
        - Check that silence is trimmed
        """
        # Create audio with silence
        audio = np.concatenate([
            np.zeros(4000),  # 0.25s silence
            np.random.randn(16000),  # 1s signal
            np.zeros(4000),  # 0.25s silence
        ])
        
        # Apply VAD
        trimmed = preprocessor.voice_activity_detection(audio)
        
        # Check that trimmed is shorter or equal
        assert len(trimmed) <= len(audio)
        assert len(trimmed) > 0
    
    def test_frame_audio(self, preprocessor):
        """Test audio framing.
        
        TODO: Implement test
        - Test audio shorter than duration (should pad)
        - Test audio longer than duration (should truncate)
        - Check output size
        """
        # Test short audio (should pad)
        short_audio = np.random.randn(8000)  # 0.5s
        framed_short = preprocessor.frame_audio(short_audio)
        assert len(framed_short) == preprocessor.num_samples
        
        # Test long audio (should truncate)
        long_audio = np.random.randn(80000)  # 5s
        framed_long = preprocessor.frame_audio(long_audio)
        assert len(framed_long) == preprocessor.num_samples
        
        # Check normalization
        assert np.abs(framed_short).max() <= 1.0 or np.abs(framed_short).max() == 0
        assert np.abs(framed_long).max() <= 1.0 or np.abs(framed_long).max() == 0
    
    def test_preprocess_pipeline(self, preprocessor):
        """Test complete preprocessing pipeline.
        
        TODO: Implement test
        - Test end-to-end preprocessing
        - Check output tensor shape and dtype
        """
        # Create test audio
        sr = 16000
        duration = 2.0
        audio = np.sin(2 * np.pi * 440 * np.linspace(0, duration, int(sr * duration)))
        
        # Save test audio
        import soundfile as sf
        import tempfile
        import os
        with tempfile.TemporaryDirectory() as tmp_dir:
            test_file = os.path.join(tmp_dir, "test.wav")
            sf.write(test_file, audio, sr)
            
            # Preprocess
            result = preprocessor.preprocess(test_file)
            
            # Check
            assert isinstance(result, torch.Tensor)
            assert result.shape[-1] == preprocessor.num_samples
            assert result.dtype == torch.float32

