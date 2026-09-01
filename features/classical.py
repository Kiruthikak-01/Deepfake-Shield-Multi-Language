"""
Classical feature extraction: LFCC and MFCC.

Linear Frequency Cepstral Coefficients (LFCC) are commonly used in anti-spoofing
tasks as they capture spectral characteristics of speech.
MFCC (Mel-Frequency Cepstral Coefficients) are also provided as baseline features.
"""

import torch
import torchaudio
import librosa
import numpy as np
from typing import Optional, Tuple


class LFCCExtractor:
    """Extract LFCC (Linear Frequency Cepstral Coefficients) features."""
    
    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 128,
        n_fft: int = 512,
        hop_length: int = 160,
        n_lfcc: int = 13,
    ):
        """
        Initialize LFCC extractor.
        
        Args:
            sample_rate: Sample rate of audio
            n_mels: Number of mel frequency bins (used for melspec)
            n_fft: FFT window size
            hop_length: Hop length for STFT
            n_lfcc: Number of LFCC coefficients to return
        """
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_lfcc = n_lfcc
    
    def extract(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Extract LFCC features from audio.
        
        Args:
            audio: Audio tensor of shape (1, num_samples) or (num_samples,)
        
        Returns:
            LFCC feature tensor of shape (n_lfcc, time_steps)
        
        TODO: Implement LFCC extraction
        - Compute mel-scale spectrogram from audio
        - Apply logarithmic scaling (log-power spectrogram)
        - Compute discrete cosine transform (DCT) on log mel-spectrogram
        - Return top n_lfcc coefficients
        - Use librosa.feature.melspectrogram and scipy.fftpack.dct
          or implement using torchaudio.transforms.LFCC if available
        """
        # Handle both (num_samples,) and (1, num_samples) shapes
        if audio.dim() == 2:
            audio = audio.squeeze(0)
        
        # Convert to numpy for librosa
        if isinstance(audio, torch.Tensor):
            audio_np = audio.cpu().numpy()
        else:
            audio_np = np.array(audio)
        
        # Compute linear-scale spectrogram using librosa
        spectrogram = librosa.stft(
            audio_np,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window='hann'
        )
        magnitude = np.abs(spectrogram)
        
        # Apply log scaling
        log_magnitude = np.log(magnitude + 1e-9)
        
        # Compute DCT to get LFCC (similar to MFCC but on linear freq scale)
        from scipy.fftpack import dct
        lfcc = dct(log_magnitude, axis=0, type=2, norm='ortho')[:self.n_lfcc, :]
        
        return torch.from_numpy(lfcc).float()
    
    def __call__(self, audio: torch.Tensor) -> torch.Tensor:
        """Extract LFCC features."""
        return self.extract(audio)


class MFCCExtractor:
    """Extract MFCC (Mel-Frequency Cepstral Coefficients) features."""
    
    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 128,
        n_fft: int = 512,
        hop_length: int = 160,
        n_mfcc: int = 13,
    ):
        """
        Initialize MFCC extractor.
        
        Args:
            sample_rate: Sample rate of audio
            n_mels: Number of mel frequency bins
            n_fft: FFT window size
            hop_length: Hop length for STFT
            n_mfcc: Number of MFCC coefficients to return
        """
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mfcc = n_mfcc
    
    def extract(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Extract MFCC features from audio.
        
        Args:
            audio: Audio tensor of shape (1, num_samples) or (num_samples,)
        
        Returns:
            MFCC feature tensor of shape (n_mfcc, time_steps)
        
        TODO: Implement MFCC extraction
        - Compute mel-scale spectrogram
        - Apply log scaling
        - Compute DCT
        - Return top n_mfcc coefficients
        - Can use torchaudio.transforms.MFCC or librosa.feature.mfcc
        - Consider computing delta and delta-delta features for temporal dynamics
        """
        # Handle both (num_samples,) and (1, num_samples) shapes
        if audio.dim() == 2:
            audio = audio.squeeze(0)
        
        # Convert to numpy for librosa
        if isinstance(audio, torch.Tensor):
            audio_np = audio.cpu().numpy()
        else:
            audio_np = np.array(audio)
        
        # Compute MFCC using librosa
        mfcc = librosa.feature.mfcc(
            y=audio_np,
            sr=self.sample_rate,
            n_mfcc=self.n_mfcc,
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        
        return torch.from_numpy(mfcc).float()
    
    def __call__(self, audio: torch.Tensor) -> torch.Tensor:
        """Extract MFCC features."""
        return self.extract(audio)


class DeltaFeatures:
    """Compute delta (first-order derivative) and delta-delta features."""
    
    def __init__(self, order: int = 1):
        """
        Initialize delta computer.
        
        Args:
            order: 1 for delta, 2 for delta-delta
        """
        self.order = order
    
    def compute(self, features: torch.Tensor) -> torch.Tensor:
        """
        Compute delta features.
        
        Args:
            features: Feature matrix of shape (n_features, time_steps)
        
        Returns:
            Delta features of same shape
        
        TODO: Implement delta computation
        - Compute frame-to-frame differences
        - Use librosa.feature.delta or manual implementation
        - Delta features capture temporal dynamics
        """
        # Convert to numpy if needed
        if isinstance(features, torch.Tensor):
            features_np = features.cpu().numpy()
        else:
            features_np = np.array(features)
        
        # Compute delta using librosa
        delta = librosa.feature.delta(features_np, order=self.order)
        
        return torch.from_numpy(delta).float()


def extract_classical_features(
    audio: torch.Tensor,
    feature_type: str = "lfcc",
    sample_rate: int = 16000,
) -> torch.Tensor:
    """
    Extract classical features (LFCC or MFCC).
    
    Args:
        audio: Audio tensor
        feature_type: "lfcc" or "mfcc"
        sample_rate: Sample rate of audio
    
    Returns:
        Feature tensor of shape (n_features, time_steps)
    """
    if feature_type == "lfcc":
        extractor = LFCCExtractor(sample_rate=sample_rate)
    elif feature_type == "mfcc":
        extractor = MFCCExtractor(sample_rate=sample_rate)
    else:
        raise ValueError(f"Unknown feature type: {feature_type}")
    
    return extractor.extract(audio)
