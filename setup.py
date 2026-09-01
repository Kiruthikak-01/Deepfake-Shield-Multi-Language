from setuptools import setup, find_packages

setup(
    name="voice-deepfake-shield",
    version="0.1.0",
    description="AI Voice Deepfake Shield - Multilingual Detection of AI-Generated Speech",
    author="Your Name",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.1.0",
        "torchaudio>=2.1.0",
        "librosa>=0.10.0",
        "transformers>=4.35.0",
        "fastapi>=0.104.0",
        "uvicorn>=0.24.0",
        "scikit-learn>=1.3.0",
        "pyyaml>=6.0",
        "numpy>=1.24.0",
        "scipy>=1.11.0",
    ],
    extras_require={
        "dev": ["pytest>=7.4", "black>=23.12", "flake8>=6.1"],
        "frontend": ["streamlit>=1.28.0"],
    },
)
