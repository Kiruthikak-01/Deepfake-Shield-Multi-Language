"""
AI Voice Deepfake Shield - Multilingual Detection of AI-Generated Speech

A modular Python framework for detecting AI-generated (TTS/voice-cloned) speech
versus real human speech, with support for multiple languages and datasets.
"""

__version__ = "0.1.0"
__author__ = "Your Name"

from . import data
from . import features
from . import models
from . import train
from . import eval
from . import api

__all__ = ["data", "features", "models", "train", "eval", "api"]
