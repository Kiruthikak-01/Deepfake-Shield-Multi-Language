"""Training logger for CSV and TensorBoard logging."""

import os
import csv
from pathlib import Path
from typing import Dict, Any, Optional
from torch.utils.tensorboard import SummaryWriter


class TrainingLogger:
    """
    Logging for training metrics.
    
    Supports both CSV logging and TensorBoard visualization.
    """
    
    def __init__(
        self,
        csv_path: Optional[str] = None,
        tensorboard_dir: Optional[str] = None,
    ):
        """
        Initialize logger.
        
        Args:
            csv_path: Path to save CSV logs
            tensorboard_dir: Directory for TensorBoard logs
        """
        self.csv_path = csv_path
        self.tensorboard_dir = tensorboard_dir
        self.csv_file = None
        self.csv_writer = None
        self.writer = None
        self.step = 0
        
        # Create directories
        if csv_path:
            os.makedirs(os.path.dirname(csv_path), exist_ok=True)
            self._init_csv()
        
        if tensorboard_dir:
            os.makedirs(tensorboard_dir, exist_ok=True)
            self.writer = SummaryWriter(tensorboard_dir)
    
    def _init_csv(self) -> None:
        """Initialize CSV file with header."""
        # TODO: Implement CSV initialization
        # - Create CSV file
        # - Write header with metric names
        # - Store file handle for subsequent writes
        self.csv_file = open(self.csv_path, 'w', newline='')
        self.csv_writer = csv.DictWriter(
            self.csv_file,
            fieldnames=['step', 'epoch', 'train_loss', 'val_loss', 'val_accuracy']
        )
        self.csv_writer.writeheader()
        self.csv_file.flush()
    
    def log_metrics(
        self,
        metrics: Dict[str, float],
        step: Optional[int] = None,
        tag: str = "metrics",
    ) -> None:
        """
        Log metrics to CSV and TensorBoard.
        
        Args:
            metrics: Dictionary of metric name -> value
            step: Step number (if None, auto-increments)
            tag: Tag for metrics (e.g., "train", "val")
        
        TODO: Implement metric logging
        - Write to CSV file
        - Write to TensorBoard
        - Handle different metric types (scalar, histogram, etc.)
        """
        if step is None:
            step = self.step
            self.step += 1
        else:
            self.step = max(self.step, step + 1)
        
        # Log to TensorBoard
        if self.writer:
            for metric_name, value in metrics.items():
                self.writer.add_scalar(f"{tag}/{metric_name}", value, step)
        
        # Log to CSV
        if self.csv_writer:
            row = {'step': step}
            row.update(metrics)
            try:
                self.csv_writer.writerow(row)
                self.csv_file.flush()
            except ValueError:
                pass  # Skip if fieldnames don't match
    
    def log_loss(
        self,
        loss: float,
        step: Optional[int] = None,
        tag: str = "loss",
    ) -> None:
        """
        Log loss value.
        
        Args:
            loss: Loss value
            step: Step number
            tag: Loss tag (e.g., "train_loss", "val_loss")
        """
        metrics = {f"{tag}": loss}
        self.log_metrics(metrics, step=step)
    
    def log_model_graph(self, model, input_size: tuple) -> None:
        """
        Log model architecture to TensorBoard.
        
        Args:
            model: PyTorch model
            input_size: Input tensor size (excluding batch)
        """
        import torch
        if self.writer:
            try:
                dummy_input = torch.zeros((1, *input_size))
                self.writer.add_graph(model, dummy_input)
            except Exception as e:
                print(f"Warning: Could not log model graph: {e}")

    
    def close(self) -> None:
        """Close logger and flush outputs."""
        if self.csv_file:
            self.csv_file.close()
        if self.writer:
            self.writer.close()


class CheckpointManager:
    """Manage model checkpoints during training."""
    
    def __init__(
        self,
        checkpoint_dir: str,
        keep_best: int = 3,
        metric: str = "val_loss",
    ):
        """
        Initialize checkpoint manager.
        
        Args:
            checkpoint_dir: Directory to save checkpoints
            keep_best: Number of best checkpoints to keep
            metric: Metric to track for best model ("val_loss", "val_accuracy", etc.)
        """
        self.checkpoint_dir = checkpoint_dir
        self.keep_best = keep_best
        self.metric = metric
        self.best_metrics = []
        
        os.makedirs(checkpoint_dir, exist_ok=True)
    
    def save_checkpoint(
        self,
        epoch: int,
        model,
        optimizer,
        metric_value: float,
        is_best: bool = False,
    ) -> str:
        """
        Save checkpoint.
        
        Args:
            epoch: Epoch number
            model: Model instance
            optimizer: Optimizer instance
            metric_value: Metric value for this checkpoint
            is_best: Whether this is the best model so far
        
        Returns:
            Path to the saved checkpoint file
        """
        import torch
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            f'{self.metric}': metric_value,
        }
        
        # Save checkpoint
        checkpoint_path = os.path.join(
            self.checkpoint_dir,
            f'checkpoint_epoch_{epoch}.pt'
        )
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'best.pt')
            torch.save(checkpoint, best_path)
            self.best_metrics.append((metric_value, checkpoint_path))
            self.best_metrics.sort()
            
            # Keep only best_k checkpoints
            if len(self.best_metrics) > self.keep_best:
                _, old_path = self.best_metrics.pop(0)
                if os.path.exists(old_path):
                    os.remove(old_path)
        
        return checkpoint_path
    
    def load_checkpoint(self, checkpoint_path: str):
        """
        Load checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
        
        Returns:
            Dictionary with model_state_dict, optimizer_state_dict, epoch, metrics
        
        TODO: Implement checkpoint loading
        """
        import torch
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        return checkpoint
