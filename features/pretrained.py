"""
Pretrained feature extraction using Wav2Vec2 and XLS-R models.

Wav2Vec2 and XLS-R are self-supervised speech models that learn general
acoustic representations without labels. These models provide rich embeddings
suitable for anti-spoofing tasks.
"""

import torch
import torchaudio
from transformers import AutoModel, AutoProcessor
from typing import Optional, Tuple


class Wav2Vec2Extractor:
    """Extract features using pretrained Wav2Vec2 model."""
    
    def __init__(
        self,
        model_name: str = "facebook/wav2vec2-base",
        device: Optional[str] = None,
        layer: int = -1,  # -1 for last layer
    ):
        """
        Initialize Wav2Vec2 feature extractor.
        
        Args:
            model_name: Hugging Face model identifier
            device: Device to load model on ("cpu", "cuda", etc.)
            layer: Which layer to extract features from (-1 for output)
        """
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.layer = layer
        self.model = None
        self.processor = None
    
    def load_model(self) -> None:
        """
        Load Wav2Vec2 model from Hugging Face.
        
        TODO: Implement model loading
        - Use AutoModel.from_pretrained with model_name
        - Load corresponding processor with AutoProcessor
        - Move model to device
        - Set model to eval mode
        - Handle model caching and local loading
        """
        self.model = AutoModel.from_pretrained(self.model_name)
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        self.model = self.model.to(self.device)
        self.model.eval()
    
    def extract(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Extract Wav2Vec2 features from audio.
        
        Args:
            audio: Audio tensor of shape (1, num_samples) or (num_samples,)
        
        Returns:
            Feature tensor of shape (time_steps, hidden_size)
        
        TODO: Implement feature extraction
        - Ensure model is loaded (call load_model if needed)
        - Resample audio to 16 kHz if needed
        - Process audio through processor
        - Forward pass through model
        - Extract features from specified layer
        - Handle variable-length sequences and padding
        - Return normalized features (optional)
        """
        # Load model if not already loaded
        if self.model is None:
            self.load_model()
        
        # Handle tensor shapes
        if audio.dim() == 2:
            audio = audio.squeeze(0)
        
        # Move audio to device
        audio = audio.to(self.device)
        
        with torch.no_grad():
            # Process audio through processor
            inputs = self.processor(audio, sampling_rate=16000, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Forward pass
            outputs = self.model(**inputs, output_hidden_states=True)
            
            # Extract features from specified layer
            if self.layer == -1:
                # Last layer hidden states
                features = outputs.last_hidden_state
            else:
                # Specific layer
                features = outputs.hidden_states[self.layer]
            
            # Remove batch dimension and return (time_steps, hidden_size)
            features = features.squeeze(0)
        
        return features
    
    def __call__(self, audio: torch.Tensor) -> torch.Tensor:
        """Extract Wav2Vec2 features."""
        return self.extract(audio)


class XLSRExtractor:
    """Extract features using pretrained XLS-R (Cross-Lingual Speech Representations) model."""
    
    def __init__(
        self,
        model_name: str = "facebook/wav2vec2-xls-r-300m",
        device: Optional[str] = None,
        layer: int = -1,
    ):
        """
        Initialize XLS-R feature extractor.
        
        XLS-R supports multilingual speech representation learning.
        
        Args:
            model_name: Hugging Face model identifier
            device: Device to load model on
            layer: Which layer to extract features from
        """
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.layer = layer
        self.model = None
        self.processor = None
    
    def load_model(self) -> None:
        """
        Load XLS-R model from Hugging Face.
        
        TODO: Implement model loading
        - Use AutoModel.from_pretrained with model_name
        - Load processor
        - Move to device
        - Set to eval mode
        """
        self.model = AutoModel.from_pretrained(self.model_name)
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        self.model = self.model.to(self.device)
        self.model.eval()
    
    def extract(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Extract XLS-R features from audio.
        
        Args:
            audio: Audio tensor of shape (1, num_samples) or (num_samples,)
        
        Returns:
            Feature tensor of shape (time_steps, hidden_size)
        
        TODO: Implement feature extraction
        - Load model if not loaded
        - Process audio through processor
        - Forward pass through model
        - Return features from specified layer
        - Handle multilingual inputs (language-agnostic)
        """
        # Load model if not already loaded
        if self.model is None:
            self.load_model()
        
        # Handle tensor shapes
        if audio.dim() == 2:
            audio = audio.squeeze(0)
        
        # Move audio to device
        audio = audio.to(self.device)
        
        with torch.no_grad():
            # Process audio through processor
            inputs = self.processor(audio, sampling_rate=16000, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Forward pass
            outputs = self.model(**inputs, output_hidden_states=True)
            
            # Extract features from specified layer
            if self.layer == -1:
                # Last layer hidden states
                features = outputs.last_hidden_state
            else:
                # Specific layer
                features = outputs.hidden_states[self.layer]
            
            # Remove batch dimension and return (time_steps, hidden_size)
            features = features.squeeze(0)
        
        return features
    
    def __call__(self, audio: torch.Tensor) -> torch.Tensor:
        """Extract XLS-R features."""
        return self.extract(audio)


class WavLMExtractor:
    """Extract features using pretrained WavLM model."""

    def __init__(
        self,
        model_name: str = "microsoft/wavlm-base",
        device: Optional[str] = None,
        layer: int = -1,
    ):
        """
        Initialize WavLM feature extractor.

        WavLM specializes in speech recognition, speaker verification, and anti-spoofing representations.

        Args:
            model_name: Hugging Face model identifier
            device: Device to load model on
            layer: Which layer to extract features from
        """
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.layer = layer
        self.model = None
        self.processor = None

    def load_model(self) -> None:
        """Load WavLM model from Hugging Face."""
        self.model = AutoModel.from_pretrained(self.model_name)
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        self.model = self.model.to(self.device)
        self.model.eval()

    def extract(self, audio: torch.Tensor) -> torch.Tensor:
        """Extract WavLM features from audio tensor."""
        if self.model is None:
            self.load_model()

        if audio.dim() == 2:
            audio = audio.squeeze(0)

        audio = audio.to(self.device)

        with torch.no_grad():
            inputs = self.processor(audio, sampling_rate=16000, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            outputs = self.model(**inputs, output_hidden_states=True)

            if self.layer == -1:
                features = outputs.last_hidden_state
            else:
                features = outputs.hidden_states[self.layer]

            features = features.squeeze(0)

        return features

    def __call__(self, audio: torch.Tensor) -> torch.Tensor:
        """Extract WavLM features."""
        return self.extract(audio)


def get_pretrained_extractor(
    feature_type: str = "wav2vec2",
    model_name: Optional[str] = None,
    device: Optional[str] = None,
) -> object:
    """
    Get pretrained feature extractor.

    Args:
        feature_type: "wav2vec2", "xls_r", or "wavlm"
        model_name: Optional custom model name
        device: Device to load on

    Returns:
        Feature extractor instance
    """
    if feature_type == "wav2vec2":
        name = model_name or "facebook/wav2vec2-base"
        return Wav2Vec2Extractor(model_name=name, device=device)
    elif feature_type == "xls_r":
        name = model_name or "facebook/wav2vec2-xls-r-300m"
        return XLSRExtractor(model_name=name, device=device)
    elif feature_type == "wavlm":
        name = model_name or "microsoft/wavlm-base"
        return WavLMExtractor(model_name=name, device=device)
    else:
        raise ValueError(f"Unknown pretrained feature type: {feature_type}")

