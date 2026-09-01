"""Unit tests for training infrastructure."""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path

from train.config import (
    Config,
    DataConfig,
    FeatureConfig,
    ModelConfig,
    TrainingConfig,
    LossConfig,
    LoggingConfig,
    load_config,
    save_config,
)
from train.logger import TrainingLogger, CheckpointManager
from train.trainer import Trainer, create_trainer


class SimpleModel(nn.Module):
    """Simple linear model for trainer testing."""
    def __init__(self, input_dim=10, num_classes=2):
        super().__init__()
        self.fc = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        return self.fc(x)


class TestTrainingConfig:
    """Test suite for configuration loading and saving."""

    def test_save_and_load_config(self, tmp_path):
        """Test YAML config serialization and deserialization."""
        cfg_file = tmp_path / "test_config.yaml"
        cfg = Config(
            data=DataConfig(sample_rate=16000),
            feature=FeatureConfig(feature_type="lfcc", n_lfcc=60),
            model=ModelConfig(model_type="mlp", hidden_sizes=[64, 32]),
            training=TrainingConfig(batch_size=16, epochs=2, learning_rate=0.001),
            loss=LossConfig(loss_type="cross_entropy"),
            logging=LoggingConfig(
                checkpoint_dir=str(tmp_path / "ckpts"),
                tensorboard_dir=str(tmp_path / "tb"),
                csv_log=str(tmp_path / "train.csv"),
            ),
        )

        save_config(cfg, str(cfg_file))
        assert cfg_file.exists()

        loaded_cfg = load_config(str(cfg_file))
        assert loaded_cfg.feature.feature_type == "lfcc"
        assert loaded_cfg.training.epochs == 2
        assert loaded_cfg.model.hidden_sizes == [64, 32]


class TestLoggerAndCheckpointManager:
    """Test suite for logger and checkpoint manager."""

    def test_training_logger(self, tmp_path):
        """Test CSV metric logging."""
        csv_file = tmp_path / "log.csv"
        logger = TrainingLogger(csv_path=str(csv_file), tensorboard_dir=None)
        logger.log_metrics({"loss": 0.5, "acc": 0.9}, step=1)
        logger.close()
        assert csv_file.exists()

    def test_checkpoint_manager(self, tmp_path):
        """Test saving and loading PyTorch checkpoints."""
        ckpt_dir = tmp_path / "checkpoints"
        manager = CheckpointManager(checkpoint_dir=str(ckpt_dir))
        
        model = SimpleModel()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        save_path = manager.save_checkpoint(
            epoch=1,
            model=model,
            optimizer=optimizer,
            metric_value=0.25,
            is_best=True,
        )
        assert Path(save_path).exists()
        assert (ckpt_dir / "best.pt").exists()

        loaded = manager.load_checkpoint(save_path)
        assert "model_state_dict" in loaded
        assert "optimizer_state_dict" in loaded
        assert loaded["epoch"] == 1


class TestTrainerExecution:
    """Test suite for Trainer execution."""

    def test_trainer_fit(self, tmp_path):
        """Test a complete micro training loop."""
        config = Config(
            data=DataConfig(),
            feature=FeatureConfig(),
            model=ModelConfig(),
            training=TrainingConfig(epochs=2, batch_size=4, learning_rate=0.01),
            loss=LossConfig(loss_type="cross_entropy"),
            logging=LoggingConfig(
                checkpoint_dir=str(tmp_path / "ckpts"),
                tensorboard_dir=None,
                csv_log=str(tmp_path / "metrics.csv"),
            ),
        )

        model = SimpleModel(input_dim=8, num_classes=2)
        x = torch.randn(16, 8)
        y = torch.randint(0, 2, (16,))
        dataset = TensorDataset(x, y)
        loader = DataLoader(dataset, batch_size=4)

        trainer = create_trainer(
            model=model,
            train_loader=loader,
            val_loader=loader,
            config=config,
            device="cpu",
        )

        trainer.fit()
        assert (tmp_path / "ckpts" / "best.pt").exists()
