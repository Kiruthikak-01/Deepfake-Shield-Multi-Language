# Project Architecture and Implementation Guide

This document explains the project structure and how to implement the TODO stubs.

## Project Structure

```
voice-deepfake-shield/
├── data/                    # Stage 1: Data preparation
│   ├── download.py         # Download datasets
│   ├── preprocess.py       # Audio preprocessing (VAD, resampling, framing)
│   └── split.py            # Train/dev/eval splitting with no leakage
│
├── features/               # Stage 2: Feature extraction
│   ├── classical.py        # LFCC/MFCC extraction
│   ├── pretrained.py       # Wav2Vec2/XLS-R loading from Hugging Face
│   └── utils.py            # Feature utilities
│
├── models/                 # Stage 3: Model architectures
│   ├── baseline.py         # MLP baseline
│   ├── finetune.py         # Fine-tuning head for pretrained models
│   └── losses.py           # Cross-entropy, OC-Softmax, Focal loss
│
├── train/                  # Stage 4: Training pipeline
│   ├── trainer.py          # Main training loop with checkpointing
│   ├── config.py           # Config management (YAML)
│   ├── logger.py           # Logging (CSV, TensorBoard)
│   └── configs/
│       └── default.yaml    # Default hyperparameters
│
├── eval/                   # Stage 5: Evaluation
│   ├── metrics.py          # EER, t-DCF, accuracy
│   ├── evaluator.py        # Multi-condition evaluation
│   └── reporters.py        # Report generation
│
├── api/                    # Stage 6: Inference API
│   ├── app.py             # FastAPI server
│   ├── models.py          # Pydantic request/response models
│   ├── inference.py       # Inference wrapper
│   └── middleware.py      # Rate limiting, validation
│
├── frontend/               # Stage 7: Web UI
│   ├── app.py             # Streamlit interface
│   └── utils.py           # Frontend utilities
│
├── tests/                  # Unit and integration tests
│   ├── test_preprocessing.py
│   ├── test_features.py
│   ├── test_models.py
│   └── conftest.py        # Pytest fixtures
│
├── utils.py               # Project utilities
├── requirements.txt       # Dependencies
└── README.md             # Project documentation
```

## Implementation Stages

### Stage 1: Data Preparation (`data/`)

**Goal**: Download and preprocess audio datasets with no speaker/method leakage.

**Tasks**:
1. **download.py**: Implement dataset downloading
   - Handle ASVspoof2019, WaveFake, MLAAD downloads
   - Validate downloads, extract archives
   - Organize into structured directories

2. **preprocess.py**: Implement preprocessing pipeline
   - Load audio files (librosa.load or torchaudio)
   - Resample to 16 kHz
   - Apply Voice Activity Detection (VAD) for silence trimming
   - Frame into fixed-length segments (default 4 seconds)
   - Normalize audio

3. **split.py**: Implement dataset splitting
   - Ensure no speaker leakage (same speaker ≠ multiple splits)
   - Ensure no method leakage (same spoofing method ≠ multiple splits)
   - Stratified sampling for class balance
   - Create train/dev/eval split (e.g., 70%/10%/20%)

### Stage 2: Feature Extraction (`features/`)

**Goal**: Extract features for training (classical or pretrained).

**Tasks**:
1. **classical.py**: Implement LFCC and MFCC
   - LFCC: Compute mel-spectrogram → log-power → DCT
   - MFCC: Similar to LFCC but on mel scale
   - Optional: Compute delta features for temporal dynamics
   - Use librosa or torchaudio

2. **pretrained.py**: Load Wav2Vec2/XLS-R from Hugging Face
   - Load model with `AutoModel.from_pretrained()`
   - Preprocess audio with `AutoProcessor`
   - Forward pass to get embeddings
   - Extract from specific layer (-1 for last layer output)

3. **utils.py**: Feature utilities
   - Normalization (standardize, minmax)
   - Concatenation of multiple features
   - Statistics computation

### Stage 3: Model Architectures (`models/`)

**Goal**: Implement model architectures for classification.

**Tasks**:
1. **baseline.py**: Implement MLP baseline
   - Input: flattened LFCC/MFCC features
   - Architecture: FC → ReLU → Dropout → FC → ReLU → Dropout → FC (output)
   - Output: 2 logits (bona-fide vs spoof)
   - Optional: Add batch normalization

2. **finetune.py**: Implement fine-tuning head
   - Input: Pretrained model embeddings (batch_size, seq_len, hidden_size)
   - Pooling: Mean/max pooling across time dimension
   - Or: Attention-based pooling (learnable weights)
   - Then: 1-2 FC layers to classify

3. **losses.py**: Implement loss functions
   - Cross-entropy: Standard classification loss
   - OC-Softmax: One-class variant for open-set scenarios
   - Focal loss: Handle class imbalance

### Stage 4: Training Pipeline (`train/`)

**Goal**: Implement training loop with config management and logging.

**Tasks**:
1. **config.py**: Configuration management
   - Parse YAML config files
   - Create Config dataclass instances
   - Validate hyperparameters

2. **logger.py**: Implement logging
   - CSV logging: Write metrics to CSV file
   - TensorBoard: Log scalars, model graph
   - Checkpoint management: Save best model, keep N checkpoints

3. **trainer.py**: Implement training loop
   - Load data → create DataLoaders
   - Instantiate model, optimizer, scheduler, loss
   - For each epoch:
     - train_epoch(): Forward/backward passes, optimize
     - validate(): Evaluate on dev set
     - Save checkpoint if improved
   - Handle checkpointing and resuming

### Stage 5: Evaluation (`eval/`)

**Goal**: Evaluate model across multiple test conditions.

**Tasks**:
1. **metrics.py**: Implement evaluation metrics
   - EER: Compute at all thresholds, find where FAR ≈ FRR
   - t-DCF: Cost function with weighted FAR/FRR
   - Accuracy, Precision, Recall, F1

2. **evaluator.py**: Multi-condition evaluation
   - In-domain: Same dataset as training
   - Cross-dataset: Different dataset (e.g., train on ASVspoof, test on WaveFake)
   - Cross-language: Different language
   - Robustness: Compressed audio, noise, etc.

3. **reporters.py**: Report generation
   - ASCII table with results per condition
   - Per-language summaries
   - Export to CSV/JSON

### Stage 6: API (`api/`)

**Goal**: Expose inference via FastAPI REST API.

**Tasks**:
1. **app.py**: FastAPI server
   - /predict: POST audio file, return spoof probability + label
   - /health: Health check
   - /info: Model information
   - Error handling, logging

2. **inference.py**: Inference wrapper
   - Load trained model
   - Preprocess input audio (same pipeline as training!)
   - Forward pass
   - Return predictions

3. **middleware.py**: Validation and rate limiting
   - Validate file size, format, duration
   - Rate limit per client IP
   - Return informative errors

### Stage 7: Frontend (`frontend/`)

**Goal**: Simple web UI for predictions.

**Tasks**:
1. **app.py**: Streamlit interface
   - File upload widget
   - Waveform visualization
   - Call API /predict endpoint
   - Display results (probability, label, confidence)

2. **utils.py**: Frontend helpers
   - Load audio from bytes
   - Plot waveform/spectrogram
   - Format results for display

## Implementation Tips

### Key Concepts

1. **No Leakage**: In data splitting, ensure speaker and spoofing method don't overlap between splits. This is critical for fair evaluation.

2. **Preprocessing Consistency**: Use the exact same preprocessing in training and inference (API). Any mismatch will hurt performance.

3. **Config-Driven Design**: All hyperparameters come from YAML config, not hardcoded. Enables easy experimentation.

4. **Modular Features**: Feature extractors (LFCC, Wav2Vec2) should have same interface so you can swap them without changing trainer code.

5. **Checkpointing**: Save model state, optimizer state, and epoch. Implement resuming to continue from checkpoint.

### Dependencies

- **librosa**: Audio loading, MFCC/LFCC extraction
- **torch/torchaudio**: Tensor operations, STFT
- **transformers**: Wav2Vec2/XLS-R models
- **FastAPI/uvicorn**: Web API
- **Streamlit**: Frontend
- **sklearn**: Metrics computation
- **tensorboard**: Training visualization

### Testing

Each module has corresponding tests in `tests/`. Run with:
```bash
pytest tests/ -v
```

Fixtures are defined in `tests/conftest.py`:
- `device`: Get cuda/cpu device
- `random_seed`: Set reproducible seed
- `dummy_audio`: Generate test audio
- `dummy_batch`: Generate test batch

## Common Workflows

### Training
```bash
# 1. Download data
python -m data.download --dataset asvspoof2019

# 2. Preprocess
python -m data.preprocess --input-dir data/raw --output-dir data/processed

# 3. Split
python -m data.split --input-dir data/processed --split-dir data/splits

# 4. Train
python -m train.trainer --config train/configs/default.yaml
```

### Inference
```bash
# 1. Start API server
python -m api.app --model-path models/checkpoints/best.pt

# 2. Start frontend
streamlit run frontend/app.py

# 3. Upload audio in web UI → see predictions
```

### Evaluation
```bash
python -m eval.evaluator --model-path models/checkpoints/best.pt --test-sets in-domain cross-dataset cross-language
```

## Extending the Project

- **New datasets**: Add download/preprocess logic to `data/` module
- **New features**: Add extractor class to `features/` module
- **New models**: Add model class to `models/` module
- **New losses**: Add loss class to `models/losses.py`
- **New metrics**: Add metric functions to `eval/metrics.py`

All components follow the same interface pattern for easy swapping.
