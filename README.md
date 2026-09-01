# AI Voice Deepfake Shield (Multi-Language)

[![CI Pipeline](https://github.com/your-org/ai-voice-deepfake-shield/actions/workflows/ci.yml/badge.svg)](https://github.com/your-org/ai-voice-deepfake-shield/actions)
[![Python Version](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A production-ready framework for detecting AI-generated (TTS/voice-cloned) speech versus bona-fide human speech across multiple languages and acoustic conditions.

---

## Key Features

- **Data Pipeline**: Automated acquisition, VAD trimming, 16 kHz resampling, fixed-length framing, and leak-free splitting (by speaker and spoofing method).
- **Feature Extraction**: Classical LFCC/MFCC spectral features with delta/delta-delta derivatives and self-supervised Wav2Vec2/XLS-R temporal embeddings.
- **Deep Architectures**: Configurable MLP, Residual MLP with LayerNorm, and Pretrained Transformer adapters with Multi-Head Attention Pooling.
- **Robust Loss Functions**: Cross-Entropy with class balancing, Focal Loss, and One-Class Softmax (OC-Softmax) for open-set out-of-distribution generalization.
- **Evaluation Suite**: Equal Error Rate (EER) computation, tandem Detection Cost Function (t-DCF), multi-condition evaluation matrices, and text/CSV/JSON reporting.
- **RESTful API**: FastAPI server supporting single and batch audio inference, audio format validation, rate limiting, and health checks.
- **Streamlit Interface**: Interactive web dashboard for waveform/spectrogram inspection, real-time prediction, confidence scoring, and decision threshold calibration.
- **Docker & CI/CD**: Production multi-stage Docker containerization, `docker-compose` orchestration, and automated GitHub Actions testing workflows.

---

## Directory Architecture

```
PRO1/
├── api/                       # FastAPI REST backend
│   ├── app.py                # Server routes, lifespan lifecycle, and middleware
│   ├── inference.py          # Single & batch inference engines
│   ├── middleware.py         # IP rate limiting & audio validation
│   └── models.py             # Pydantic schemas (PredictResponse, HealthResponse)
├── configs/                   # Experiment and deployment configurations
│   ├── default.yaml          # Standard MLP + LFCC training configuration
│   └── production.yaml       # Production Wav2Vec2 + Attention pooling configuration
├── data/                      # Dataset handling
│   ├── download.py           # ASVspoof2019, WaveFake, and MLAAD loaders
│   ├── preprocess.py         # Audio loading, VAD, resampling, framing
│   └── split.py              # Speaker and method disjoint partitioning
├── eval/                      # Model validation and evaluation
│   ├── evaluator.py          # Multi-condition evaluator
│   ├── metrics.py            # EER, t-DCF, accuracy, precision, recall, F1
│   └── reporters.py          # Text, CSV, JSON reporters and ASCII tables
├── features/                  # Acoustic feature extraction
│   ├── classical.py          # LFCC, MFCC, Delta computation
│   ├── pretrained.py         # Wav2Vec2 and XLS-R backbones
│   └── utils.py              # Feature normalization and statistics
├── frontend/                  # Streamlit web UI
│   ├── app.py                # UI application
│   └── utils.py              # Audio loading and waveform visualization
├── models/                    # Neural network architectures
│   ├── baseline.py           # MLPBaseline and ResNetMLPBaseline
│   ├── finetune.py           # FinetunHead and AttentionPooling
│   └── losses.py             # CrossEntropy, FocalLoss, and OCsoftmax
├── scripts/                   # CLI helper and execution scripts
│   ├── run_eval.py           # Evaluation runner
│   └── run_server.py         # API and frontend runner
├── tests/                     # Pytest suite
│   ├── conftest.py           # Shared fixtures
│   ├── test_api.py           # API integration tests
│   ├── test_eval.py          # Metric computation & reporter tests
│   ├── test_features.py      # Feature extraction tests
│   ├── test_models.py        # Model architecture & loss tests
│   ├── test_preprocessing.py # Preprocessing pipeline tests
│   └── test_train.py         # Trainer, config & logger tests
├── train/                     # Training pipeline
│   ├── config.py             # Dataclass configuration manager
│   ├── logger.py             # TensorBoard and CSV logger, CheckpointManager
│   └── trainer.py            # End-to-end Trainer loop
├── Dockerfile                 # Production Docker build
├── docker-compose.yml         # Container orchestration for API & UI
└── requirements.txt           # Python dependencies
```

---

## Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/your-org/ai-voice-deepfake-shield.git
cd ai-voice-deepfake-shield

# Create and activate a Python 3.11 virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Test Suite

```bash
pytest tests/ -v
```

### 3. Run Training

Train a baseline MLP model with default hyperparameters:
```bash
python -m train.trainer --config configs/default.yaml
```

### 4. Run Evaluation

Evaluate model checkpoints and generate reports:
```bash
python scripts/run_eval.py --checkpoint checkpoints/best.pt --output-dir reports
```

### 5. Launch the REST API Server

```bash
# Start FastAPI backend (port 8000)
python scripts/run_server.py api --port 8000
```

API documentation will be available at `http://localhost:8000/docs`.

### 6. Launch the Streamlit Web Interface

```bash
# Start Streamlit UI (port 8501)
python scripts/run_server.py frontend --ui-port 8501
```

---

## Docker Deployment

Deploy the entire stack (FastAPI backend + Streamlit dashboard) with Docker Compose:

```bash
# Build and run containers
docker-compose up --build -d

# View running services
docker-compose ps

# Access services:
# API:      http://localhost:8000/docs
# Frontend: http://localhost:8501
# Health:   http://localhost:8000/health

# Stop containers
docker-compose down
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service health status and model load check |
| `GET` | `/info` | Model metadata, supported audio formats, rate limits |
| `POST` | `/predict` | Predict single audio file (multipart/form-data) |
| `POST` | `/predict-batch` | Batch audio file classification |

### Example cURL Request:
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "audio=@sample.wav;type=audio/wav" \
     -F "threshold=0.5"
```

### Example JSON Response:
```json
{
  "spoof_probability": 0.9421,
  "label": "spoof",
  "confidence": 0.8842,
  "threshold": 0.5
}
```

---

## Evaluation Metrics

- **Equal Error Rate (EER)**: Threshold where False Acceptance Rate (FAR) equals False Rejection Rate (FRR).
- **tandem Detection Cost Function (t-DCF)**: Primary standardized metric for ASVspoof benchmarking considering miss and false alarm costs.

---

## License

This project is licensed under the MIT License.
