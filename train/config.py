"""Configuration management for training."""

import yaml
import os
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict, field
from pathlib import Path


@dataclass
class DataConfig:
    """Data configuration."""
    train_dir: str = "data/splits/train"
    dev_dir: str = "data/splits/dev"
    eval_dir: str = "data/splits/eval"
    sample_rate: int = 16000
    duration: float = 4.0
    num_workers: int = 4


@dataclass
class FeatureConfig:
    """Feature extraction configuration."""
    feature_type: str = "lfcc"  # "lfcc", "mfcc", "wav2vec2", "xls_r"
    n_lfcc: int = 13
    n_mels: int = 128
    n_fft: int = 512
    hop_length: int = 160


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    model_type: str = "mlp_baseline"  # "mlp_baseline", "finetune_xls_r"
    hidden_sizes: list = field(default_factory=lambda: [256, 128])
    dropout_rate: float = 0.5
    pretrained_model: Optional[str] = None  # For fine-tuning models
    freeze_backbone: bool = True


@dataclass
class TrainingConfig:
    """Training hyperparameters."""
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    optimizer: str = "adam"  # "adam", "sgd"
    scheduler: str = "cosine"  # "cosine", "linear", "step"
    num_warmup_steps: int = 1000


@dataclass
class LossConfig:
    """Loss function configuration."""
    loss_type: str = "cross_entropy"  # "cross_entropy", "oc_softmax", "focal"
    class_weight_balance: bool = True
    focal_gamma: float = 2.0


@dataclass
class LoggingConfig:
    """Logging configuration."""
    tensorboard_dir: str = "logs/tensorboard"
    csv_log: str = "logs/training.csv"
    checkpoint_dir: str = "models/checkpoints"
    save_interval: int = 5  # Save checkpoint every N epochs
    log_interval: int = 10  # Log metrics every N batches


@dataclass
class Config:
    """Complete configuration."""
    data: DataConfig = field(default_factory=DataConfig)
    feature: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    seed: int = 42


def load_config(config_path: str) -> Config:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to YAML config file
    
    Returns:
        Config instance
    
    TODO: Implement config loading
    - Parse YAML file
    - Create Config instance from parsed data
    - Validate config values
    - Handle missing fields with defaults
    """
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    # Create config with defaults, overriding with loaded values
    config = Config()
    
    if config_dict is None:
        return config
    
    # Load each section
    if 'seed' in config_dict:
        config.seed = config_dict['seed']
    
    if 'data' in config_dict:
        config.data = DataConfig(**{k: v for k, v in config_dict['data'].items()})
    
    if 'feature' in config_dict:
        config.feature = FeatureConfig(**{k: v for k, v in config_dict['feature'].items()})
    
    if 'model' in config_dict:
        config.model = ModelConfig(**{k: v for k, v in config_dict['model'].items()})
    
    if 'training' in config_dict:
        config.training = TrainingConfig(**{k: v for k, v in config_dict['training'].items()})
    
    if 'loss' in config_dict:
        config.loss = LossConfig(**{k: v for k, v in config_dict['loss'].items()})
    
    if 'logging' in config_dict:
        config.logging = LoggingConfig(**{k: v for k, v in config_dict['logging'].items()})
    
    return config


def save_config(config: Config, output_path: str) -> None:
    """
    Save configuration to YAML file.
    
    Args:
        config: Config instance
        output_path: Path to save YAML file
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    config_dict = {
        'seed': config.seed,
        'data': asdict(config.data),
        'feature': asdict(config.feature),
        'model': asdict(config.model),
        'training': asdict(config.training),
        'loss': asdict(config.loss),
        'logging': asdict(config.logging),
    }
    with open(output_path, 'w') as f:
        yaml.safe_dump(config_dict, f, default_flow_style=False)



def get_default_config() -> Config:
    """Get default configuration."""
    return Config()
