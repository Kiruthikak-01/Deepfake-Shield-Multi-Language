"""
Audio preprocessing pipeline.

Implements resampling, VAD (Voice Activity Detection), and fixed-length framing.
This module is central to the anti-spoofing training pipeline.

Stages:
1. Load audio and resample to 16 kHz
2. Apply VAD to trim silence
3. Frame audio into fixed-length segments
4. Return normalized audio tensors
"""

import argparse
import os
from typing import Tuple, Optional
import numpy as np
import librosa
import torchaudio
import torch


class AudioPreprocessor:
    """Preprocessing pipeline for audio anti-spoofing."""
    
    def __init__(
        self,
        sample_rate: int = 16000,
        duration: float = 4.0,
        vad_threshold: float = 0.02,
    ):
        """
        Initialize audio preprocessor.
        
        Args:
            sample_rate: Target sample rate in Hz
            duration: Fixed duration in seconds
            vad_threshold: VAD energy threshold (0.0-1.0)
        """
        self.sample_rate = sample_rate
        self.duration = duration
        self.num_samples = int(sample_rate * duration)
        self.vad_threshold = vad_threshold
    
    def load_audio(self, filepath: str) -> Tuple[np.ndarray, int]:
        """
        Load and resample audio file to target sample rate.
        
        Args:
            filepath: Path to audio file
        
        Returns:
            Tuple of (audio array, sample rate)
        
        TODO: Implement loading logic
        - Use librosa.load() or torchaudio.load()
        - Resample to self.sample_rate if needed
        - Handle multiple audio formats (wav, mp3, m4a, etc.)
        - Return audio as numpy array (mono, normalized to [-1, 1])
        """
        audio, sr = librosa.load(filepath, sr=self.sample_rate, mono=True)
        return audio, sr
    
    def voice_activity_detection(self, audio: np.ndarray) -> np.ndarray:
        """
        Trim silence using Voice Activity Detection.
        
        Args:
            audio: Audio waveform as numpy array
        
        Returns:
            Audio with silence trimmed
        
        TODO: Implement VAD logic
        - Use librosa.effects.trim() for energy-based trimming
        - Or implement frame-based VAD using short-time energy
        - Threshold should be adjustable via self.vad_threshold
        - Remove leading/trailing silence but preserve internal structure
        """
        # Trim silence using librosa (energy-based)
        trimmed, _ = librosa.effects.trim(audio, top_db=40)
        return trimmed
    
    def frame_audio(self, audio: np.ndarray) -> np.ndarray:
        """
        Convert audio to fixed-length frames.
        
        Args:
            audio: Audio waveform as numpy array
        
        Returns:
            Fixed-length audio array of size self.num_samples
        
        TODO: Implement framing logic
        - If audio is shorter than self.num_samples, pad with zeros
        - If audio is longer, truncate from middle or randomly crop
        - Consider center-alignment for better representation
        - Return normalized (e.g., peak normalization or RMS normalization)
        """
        if len(audio) < self.num_samples:
            # Pad with zeros if too short
            audio = np.pad(audio, (0, self.num_samples - len(audio)), mode='constant')
        elif len(audio) > self.num_samples:
            # Truncate from center if too long
            start_idx = (len(audio) - self.num_samples) // 2
            audio = audio[start_idx:start_idx + self.num_samples]
        
        # Normalize to [-1, 1] range (peak normalization)
        max_val = np.abs(audio).max()
        if max_val > 0:
            audio = audio / max_val
        
        return audio
    
    def preprocess(self, filepath: str) -> torch.Tensor:
        """
        Complete preprocessing pipeline.
        
        Args:
            filepath: Path to audio file
        
        Returns:
            Preprocessed audio tensor of shape (1, num_samples)
        
        Pipeline stages:
        1. Load audio
        2. Apply VAD
        3. Frame to fixed length
        4. Convert to torch tensor
        """
        audio, sr = self.load_audio(filepath)
        audio = self.voice_activity_detection(audio)
        audio = self.frame_audio(audio)
        audio_tensor = torch.from_numpy(audio).float().unsqueeze(0)
        return audio_tensor


def preprocess_directory(
    input_dir: str,
    output_dir: str,
    sample_rate: int = 16000,
    duration: float = 4.0,
) -> None:
    """
    Preprocess all audio files in a directory.
    
    Args:
        input_dir: Directory containing raw audio files
        output_dir: Directory to save preprocessed audio
        sample_rate: Target sample rate
        duration: Fixed duration in seconds
    
    TODO: Implement batch preprocessing
    - Scan input_dir for audio files
    - Apply AudioPreprocessor to each file
    - Save preprocessed audio as .wav or .pt files
    - Maintain directory structure (spoof/bona-fide organization)
    - Log progress and errors
    """
    preprocessor = AudioPreprocessor(
        sample_rate=sample_rate,
        duration=duration
    )
    
    audio_extensions = ('.wav', '.mp3', '.m4a', '.flac', '.ogg')
    processed_count = 0
    error_count = 0
    
    # Walk through input directory
    for root, dirs, files in os.walk(input_dir):
        # Replicate directory structure in output
        rel_path = os.path.relpath(root, input_dir)
        if rel_path == '.':
            out_root = output_dir
        else:
            out_root = os.path.join(output_dir, rel_path)
        os.makedirs(out_root, exist_ok=True)
        
        # Process audio files
        for filename in files:
            if filename.lower().endswith(audio_extensions):
                input_path = os.path.join(root, filename)
                output_path = os.path.join(out_root, f"{os.path.splitext(filename)[0]}.pt")
                
                try:
                    audio_tensor = preprocessor.preprocess(input_path)
                    torch.save(audio_tensor, output_path)
                    processed_count += 1
                    if processed_count % 50 == 0:
                        print(f"Processed {processed_count} files...")
                except Exception as e:
                    print(f"Error processing {input_path}: {e}")
                    error_count += 1
    
    print(f"Preprocessing complete: {processed_count} processed, {error_count} errors")


def main():
    """Command-line interface for preprocessing."""
    parser = argparse.ArgumentParser(
        description="Preprocess audio files for anti-spoofing"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help="Input directory with raw audio files",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Output directory for preprocessed files",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Target sample rate in Hz",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=4.0,
        help="Fixed audio duration in seconds",
    )
    
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    preprocess_directory(
        args.input_dir,
        args.output_dir,
        sample_rate=args.sample_rate,
        duration=args.duration,
    )
    print(f"Preprocessing complete. Output saved to {args.output_dir}")


if __name__ == "__main__":
    main()
