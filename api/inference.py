"""Inference wrapper for predictions."""

import torch
import torch.nn as nn
from typing import Tuple, Optional
import io


class InferenceEngine:
    """
    Inference engine for anti-spoofing predictions.
    
    Uses the same preprocessing pipeline as training to ensure consistency.
    """
    
    def __init__(
        self,
        model: nn.Module = None,
        model_path: str = None,
        device: Optional[str] = None,
        threshold: float = 0.5,
    ):
        """
        Initialize inference engine.
        
        Args:
            model: Trained model (if None, model_path must be provided)
            model_path: Path to model checkpoint (if model is None)
            device: Device to run on (defaults to cuda if available, else cpu)
            threshold: Decision threshold for binary classification
        """
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
            
        self.threshold = threshold
        
        if model is not None:
            self.model = model
        elif model_path:
            # Load from checkpoint
            checkpoint = torch.load(model_path, map_location=self.device)
            print(f"Loaded checkpoint from {model_path}")
            self.model = model
        else:
            raise ValueError("Either 'model' or 'model_path' must be provided")
        
        self.model.eval()
        self.model.to(self.device)
    
    def preprocess_audio(
        self,
        audio_data: bytes,
        sample_rate: int = 16000,
        duration: float = 4.0,
    ) -> torch.Tensor:
        """
        Preprocess audio file from bytes.
        
        Args:
            audio_data: Audio file bytes
            sample_rate: Target sample rate
            duration: Fixed duration in seconds
        
        Returns:
            Preprocessed audio tensor
        """
        import librosa
        import numpy as np
        
        # Load audio from bytes
        audio, sr = librosa.load(io.BytesIO(audio_data), sr=sample_rate, mono=True)
        
        # Frame to fixed length
        num_samples = int(sample_rate * duration)
        if len(audio) < num_samples:
            audio = np.pad(audio, (0, num_samples - len(audio)))
        else:
            start_idx = (len(audio) - num_samples) // 2
            audio = audio[start_idx:start_idx + num_samples]
        
        # Normalize
        audio = torch.from_numpy(audio).float()
        max_val = torch.abs(audio).max()
        if max_val > 0:
            audio = audio / max_val
        
        return audio.unsqueeze(0)  # Add batch dimension
    
    def predict(
        self,
        audio_tensor: torch.Tensor,
    ) -> Tuple[float, str, float]:
        """
        Make prediction on preprocessed audio.
        
        Args:
            audio_tensor: Preprocessed audio tensor
        
        Returns:
            Tuple of (spoof_probability, label, confidence)
        """
        audio_tensor = audio_tensor.to(self.device)
        
        with torch.no_grad():
            logits = self.model(audio_tensor)
            probs = torch.softmax(logits, dim=1)
            spoof_prob = probs[0, 1].item()  # Probability of spoof class
        
        # Binary label based on threshold
        label = "spoof" if spoof_prob > self.threshold else "bona-fide"
        
        # Confidence
        confidence = abs(spoof_prob - 0.5) * 2  # Distance from decision boundary
        
        return spoof_prob, label, confidence
    
    def predict_from_file(
        self,
        audio_data: bytes,
        threshold: Optional[float] = None,
    ) -> Tuple[float, str, float]:
        """
        Make prediction from audio file bytes.
        
        Args:
            audio_data: Audio file bytes
            threshold: Optional custom threshold (uses self.threshold if None)
        
        Returns:
            Tuple of (spoof_probability, label, confidence)
        """
        if threshold is not None:
            old_threshold = self.threshold
            self.threshold = threshold
        
        audio_tensor = self.preprocess_audio(audio_data)
        spoof_prob, label, confidence = self.predict(audio_tensor)
        
        if threshold is not None:
            self.threshold = old_threshold
        
        return spoof_prob, label, confidence
    
    def predict_from_file_bytes(
        self,
        audio_data: bytes,
        filename: str = "audio.wav",
        threshold: Optional[float] = None,
    ) -> Tuple[float, str]:
        """Alias for predict_from_file for API compatibility."""
        spoof_prob, label, _ = self.predict_from_file(audio_data, threshold)
        return spoof_prob, label


class BatchInferenceEngine(InferenceEngine):
    """
    Batch inference engine for processing multiple audio files.
    """
    
    def predict_batch(
        self,
        audio_tensors: list,
    ) -> Tuple[list, list, list]:
        """
        Make predictions on batch of audio tensors.
        
        Args:
            audio_tensors: List of audio tensors
        
        Returns:
            Tuple of (spoof_probabilities, labels, confidences)
        """
        if not audio_tensors:
            return [], [], []
        
        stacked = torch.cat([t if t.dim() == 2 else t.unsqueeze(0) for t in audio_tensors], dim=0)
        stacked = stacked.to(self.device)
        
        with torch.no_grad():
            logits = self.model(stacked)
            probs = torch.softmax(logits, dim=1)
            spoof_probs = probs[:, 1].cpu().tolist()
        
        labels = ["spoof" if p > self.threshold else "bona-fide" for p in spoof_probs]
        confidences = [abs(p - 0.5) * 2 for p in spoof_probs]
        
        return spoof_probs, labels, confidences
