"""Unit and integration tests for FastAPI service."""

import pytest
import io
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from api.app import app


@pytest.fixture
def client():
    """Create test client with lifespan context."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def sample_wav_bytes():
    """Generate in-memory WAV audio bytes for testing."""
    sample_rate = 16000
    duration = 1.0
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    audio = 0.5 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV")
    buf.seek(0)
    return buf.read()


class TestAPIEndpoints:
    """Test suite for API endpoints."""

    def test_health_check(self, client):
        """Test /health endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "model_loaded" in data

    def test_get_info(self, client):
        """Test /info endpoint."""
        response = client.get("/info")
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "AI Voice Deepfake Shield"
        assert "supported_formats" in data

    def test_predict_endpoint(self, client, sample_wav_bytes):
        """Test /predict with valid audio."""
        response = client.post(
            "/predict",
            files={"audio": ("test.wav", sample_wav_bytes, "audio/wav")},
            data={"threshold": "0.5"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "spoof_probability" in data
        assert "label" in data
        assert data["label"] in ["spoof", "bona-fide"]
        assert 0.0 <= data["spoof_probability"] <= 1.0
        assert 0.0 <= data["confidence"] <= 1.0

    def test_predict_batch_endpoint(self, client, sample_wav_bytes):
        """Test /predict-batch with multiple files."""
        files = [
            ("files", ("audio1.wav", sample_wav_bytes, "audio/wav")),
            ("files", ("audio2.wav", sample_wav_bytes, "audio/wav")),
        ]
        response = client.post("/predict-batch", files=files)
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 2
        for item in data:
            assert "spoof_probability" in item
            assert "label" in item
            assert item["label"] in ["spoof", "bona-fide"]

    def test_predict_invalid_audio_type(self, client):
        """Test /predict with unsupported file type."""
        response = client.post(
            "/predict",
            files={"audio": ("test.exe", b"invalid executable bytes", "application/octet-stream")},
        )
        assert response.status_code == 400
        data = response.json()
        assert "error" in data
