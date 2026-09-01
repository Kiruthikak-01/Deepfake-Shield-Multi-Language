"""Frontend utility functions."""

import librosa
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional


def load_audio_from_bytes(
    audio_bytes: bytes,
    sr: int = 16000,
) -> Tuple[np.ndarray, int]:
    """
    Load audio from bytes.
    
    Args:
        audio_bytes: Audio file bytes
        sr: Target sample rate
    
    Returns:
        Tuple of (audio array, sample rate)
    
    TODO: Implement audio loading
    - Use librosa.load() with BytesIO
    - Resample to target sr if needed
    - Return audio and sr
    """
    import io
    audio, sr_loaded = librosa.load(
        io.BytesIO(audio_bytes),
        sr=sr,
        mono=True
    )
    return audio, sr


def create_waveform_plot(
    audio: np.ndarray,
    sr: int = 16000,
    title: str = "Audio Waveform",
) -> plt.Figure:
    """
    Create waveform plot.
    
    Args:
        audio: Audio array
        sr: Sample rate
        title: Plot title
    
    Returns:
        Matplotlib figure
    
    TODO: Implement waveform plotting
    - Create figure and axis
    - Plot audio waveform
    - Set labels and title
    - Return figure
    """
    fig, ax = plt.subplots(figsize=(12, 4))
    
    # Create time axis
    time = np.arange(len(audio)) / sr
    
    # Plot waveform
    ax.plot(time, audio, linewidth=0.5, color='blue')
    ax.fill_between(time, audio, alpha=0.3, color='blue')
    
    # Labels and title
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Amplitude')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def create_spectrogram_plot(
    audio: np.ndarray,
    sr: int = 16000,
    title: str = "Spectrogram",
) -> plt.Figure:
    """
    Create spectrogram plot.
    
    Args:
        audio: Audio array
        sr: Sample rate
        title: Plot title
    
    Returns:
        Matplotlib figure
    
    TODO: Implement spectrogram plotting
    - Compute STFT
    - Create log-magnitude spectrogram
    - Plot using imshow
    - Set colorbar and labels
    """
    fig, ax = plt.subplots(figsize=(12, 5))
    
    # Compute spectrogram
    S = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
    S_db = librosa.power_to_db(S, ref=np.max)
    
    # Plot spectrogram
    img = librosa.display.specshow(
        S_db,
        sr=sr,
        x_axis='time',
        y_axis='mel',
        ax=ax,
        cmap='viridis'
    )
    
    # Labels and title
    ax.set_title(title)
    fig.colorbar(img, ax=ax, format='%+2.0f dB')
    
    plt.tight_layout()
    return fig


def format_duration(seconds: float) -> str:
    """Format duration in seconds to MM:SS string."""
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02d}:{secs:02d}"


def get_prediction_color(spoof_probability: float) -> str:
    """
    Get color for prediction visualization.
    
    Args:
        spoof_probability: Probability [0, 1]
    
    Returns:
        Color string (hex or name)
    """
    if spoof_probability < 0.33:
        return "green"  # Bona-fide
    elif spoof_probability < 0.67:
        return "yellow"  # Uncertain
    else:
        return "red"  # Spoof


def get_prediction_emoji(spoof_probability: float) -> str:
    """Get emoji for prediction."""
    if spoof_probability < 0.5:
        return "✅ GENUINE"
    else:
        return "⚠️ SPOOFED"
