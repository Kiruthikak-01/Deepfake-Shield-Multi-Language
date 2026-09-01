"""Main training loop for anti-spoofing model."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Tuple, Optional
import argparse
import os

from .config import Config, load_config
from .logger import TrainingLogger, CheckpointManager


class Trainer:
    """
    Main trainer class for anti-spoofing models.
    
    Handles the complete training loop including:
    - Forward/backward passes
    - Optimization steps
    - Validation and checkpoint saving
    - Logging metrics
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer,
        config: Config,
        device: str = "cuda",
    ):
        """
        Initialize trainer.
        
        Args:
            model: PyTorch model
            train_loader: Training data loader
            val_loader: Validation data loader
            criterion: Loss function
            optimizer: Optimizer
            config: Configuration object
            device: Device to train on ("cuda" or "cpu")
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.config = config
        self.device = device
        
        # Logger and checkpoint manager
        self.logger = TrainingLogger(
            csv_path=config.logging.csv_log,
            tensorboard_dir=config.logging.tensorboard_dir,
        )
        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir=config.logging.checkpoint_dir,
        )
        
        self.start_epoch = 0
        self.best_val_loss = float("inf")
    
    def train_epoch(self) -> Dict[str, float]:
        """
        Run one training epoch.
        
        Returns:
            Dictionary with epoch metrics (loss, accuracy, etc.)
        
        TODO: Implement training epoch
        - Set model to train mode
        - Iterate over train_loader
        - Forward pass: model(batch) -> logits
        - Compute loss: criterion(logits, labels)
        - Backward pass: loss.backward()
        - Optimize: optimizer.step(), optimizer.zero_grad()
        - Accumulate metrics (loss, accuracy, etc.)
        - Log metrics periodically (every log_interval batches)
        - Return aggregated metrics
        """
        self.model.train()
        total_loss = 0.0
        total_acc = 0.0
        
        for batch_idx, (inputs, labels) in enumerate(self.train_loader):
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            logits = self.model(inputs)
            loss = self.criterion(logits, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Metrics
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            acc = (preds == labels).float().mean()
            total_acc += acc.item()
            
            # Log periodically
            if (batch_idx + 1) % self.config.logging.log_interval == 0:
                print(f"Batch {batch_idx + 1}/{len(self.train_loader)}, Loss: {loss.item():.4f}")
        
        return {
            "loss": total_loss / len(self.train_loader),
            "accuracy": total_acc / len(self.train_loader),
        }
    
    def validate(self) -> Dict[str, float]:
        """
        Run validation.
        
        Returns:
            Dictionary with validation metrics
        
        TODO: Implement validation
        - Set model to eval mode
        - Iterate over val_loader with torch.no_grad()
        - Forward pass
        - Compute loss and metrics
        - Return aggregated metrics
        """
        self.model.eval()
        total_loss = 0.0
        total_acc = 0.0
        
        with torch.no_grad():
            for inputs, labels in self.val_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                # Forward pass
                logits = self.model(inputs)
                loss = self.criterion(logits, labels)
                
                # Metrics
                total_loss += loss.item()
                preds = torch.argmax(logits, dim=1)
                acc = (preds == labels).float().mean()
                total_acc += acc.item()
        
        return {
            "loss": total_loss / len(self.val_loader),
            "accuracy": total_acc / len(self.val_loader),
        }
    
    def fit(self) -> None:
        """
        Complete training loop.
        
        TODO: Implement complete training
        - Initialize from checkpoint if resuming
        - For each epoch:
          - Call train_epoch()
          - Call validate()
          - Log metrics
          - Save checkpoint if improved
          - Check for early stopping
        - Final cleanup and logging
        """
        for epoch in range(self.start_epoch, self.config.training.epochs):
            print(f"\nEpoch {epoch + 1}/{self.config.training.epochs}")
            
            # Train
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Log metrics
            self.logger.log_metrics(
                {"train_loss": train_metrics["loss"], "val_loss": val_metrics["loss"]},
                step=epoch,
                tag="epoch"
            )
            
            # Save checkpoint if improved
            if val_metrics["loss"] < self.best_val_loss:
                self.best_val_loss = val_metrics["loss"]
                self.save_checkpoint(epoch, is_best=True)
                print(f"Best model saved with val_loss: {self.best_val_loss:.4f}")
            elif (epoch + 1) % self.config.logging.save_interval == 0:
                self.save_checkpoint(epoch)
            
            print(f"Train Loss: {train_metrics['loss']:.4f}, Val Loss: {val_metrics['loss']:.4f}")
        
        self.logger.close()
    
    def save_checkpoint(self, epoch: int, is_best: bool = False) -> None:
        """Save checkpoint."""
        self.checkpoint_manager.save_checkpoint(
            epoch=epoch,
            model=self.model,
            optimizer=self.optimizer,
            metric_value=self.best_val_loss,
            is_best=is_best,
        )
    
    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load checkpoint to resume training."""
        checkpoint = self.checkpoint_manager.load_checkpoint(checkpoint_path)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.start_epoch = checkpoint.get("epoch", 0)


def create_trainer(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: Config,
    device: str = "cuda",
) -> Trainer:
    """
    Factory function to create trainer.
    
    Args:
        model: Model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        config: Configuration
        device: Device to train on
    
    Returns:
        Trainer instance
    """
    from models.losses import get_loss
    
    criterion = get_loss(loss_type=config.loss.loss_type)
    
    if config.training.optimizer.lower() == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
        )
    elif config.training.optimizer.lower() == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
            momentum=0.9,
        )
    else:
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
        )
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        config=config,
        device=device,
    )
    
    return trainer


def main():
    """Command-line interface for training."""
    parser = argparse.ArgumentParser(
        description="Train anti-spoofing model"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="train/configs/default.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to train on",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    device = args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu"
    
    from models.baseline import create_baseline
    model = create_baseline(
        feature_type=config.feature.feature_type,
        feature_dim=config.feature.n_lfcc if config.feature.feature_type == "lfcc" else 128,
        hidden_sizes=config.model.hidden_sizes,
    )
    model.to(device)
    
    # Dummy dataloaders for CLI training demo
    dummy_data = torch.utils.data.TensorDataset(
        torch.randn(32, config.feature.n_lfcc if config.feature.feature_type == "lfcc" else 128),
        torch.randint(0, 2, (32,))
    )
    train_loader = DataLoader(dummy_data, batch_size=config.training.batch_size)
    val_loader = DataLoader(dummy_data, batch_size=config.training.batch_size)
    
    trainer = create_trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
    )
    
    if args.resume and os.path.exists(args.resume):
        trainer.load_checkpoint(args.resume)
    
    trainer.fit()


if __name__ == "__main__":
    main()

