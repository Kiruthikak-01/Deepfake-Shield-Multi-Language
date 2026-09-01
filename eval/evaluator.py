"""
Multi-condition evaluator for comprehensive testing.

Runs evaluation across multiple test conditions:
- In-domain (same dataset as training)
- Cross-dataset (different dataset)
- Cross-language (different language)
- Robustness (compressed audio, noise, etc.)
"""

import torch
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, List, Optional
import argparse
import os

from .metrics import compute_eer, compute_tdcf, MetricsComputer


class MultiConditionEvaluator:
    """Evaluate model across multiple test conditions."""
    
    def __init__(
        self,
        model: torch.nn.Module,
        device: str = "cuda",
    ):
        """
        Initialize evaluator.
        
        Args:
            model: Trained model
            device: Device to run on
        """
        self.model = model
        self.device = device
        self.test_results = {}
    
    def evaluate_condition(
        self,
        test_loader: DataLoader,
        condition_name: str,
        language: Optional[str] = None,
    ) -> Dict[str, float]:
        """
        Evaluate on a single test condition.
        
        Args:
            test_loader: Data loader for test set
            condition_name: Name of condition (e.g., "in-domain", "cross-language")
            language: Optional language code
        
        Returns:
            Dictionary with metrics (EER, t-DCF, accuracy, etc.)
        
        TODO: Implement single-condition evaluation
        - Set model to eval mode
        - Iterate over test_loader
        - Forward pass to get predictions/scores
        - Collect all predictions and labels
        - Compute metrics (EER, t-DCF, etc.)
        - Store results indexed by condition
        """
        self.model.eval()
        all_scores = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(self.device)
                logits = self.model(inputs)
                scores = torch.softmax(logits, dim=1)[:, 1]  # Probability of spoof class
                
                all_scores.append(scores.cpu().numpy())
                all_labels.append(labels.numpy())
        
        # Concatenate all predictions
        scores = np.concatenate(all_scores)
        labels = np.concatenate(all_labels)
        
        # Compute metrics
        eer, threshold = compute_eer(scores, labels)
        tdcf = compute_tdcf(scores, labels)
        accuracy = np.mean((scores > 0.5).astype(int) == labels)
        
        metrics = {
            "eer": eer,
            "tdcf": tdcf,
            "accuracy": accuracy,
            "threshold": threshold,
        }
        
        self.test_results[condition_name] = metrics
        return metrics
    
    def evaluate_all_conditions(
        self,
        test_sets: Dict[str, DataLoader],
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate on all test conditions.
        
        Args:
            test_sets: Dictionary mapping condition name -> DataLoader
                e.g., {
                    "in-domain": in_domain_loader,
                    "cross-dataset": cross_dataset_loader,
                    "cross-language-en": en_loader,
                    "cross-language-fr": fr_loader,
                    "robustness-128kbps": compressed_loader,
                }
        
        Returns:
            Dictionary mapping condition -> metrics dict
        
        TODO: Implement multi-condition evaluation
        - Iterate over test_sets
        - Call evaluate_condition for each
        - Aggregate results
        - Return comprehensive results
        """
        for condition_name, test_loader in test_sets.items():
            print(f"Evaluating: {condition_name}")
            self.evaluate_condition(test_loader, condition_name)
        
        return self.test_results


def evaluate(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: str = "cuda",
) -> Dict[str, float]:
    """
    Quick evaluation on single test set.
    
    Args:
        model: Trained model
        test_loader: Test data loader
        device: Device to run on
    
    Returns:
        Dictionary with metrics
    
    TODO: Implement quick evaluation
    """
    evaluator = MultiConditionEvaluator(model, device)
    return evaluator.evaluate_condition(test_loader, "test")


def main():
    """Command-line interface for evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate anti-spoofing model"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to trained model",
    )
    parser.add_argument(
        "--test-dir",
        type=str,
        required=True,
        help="Directory with test data",
    )
    parser.add_argument(
        "--test-sets",
        type=str,
        nargs="+",
        default=["in-domain"],
        help="Test conditions to evaluate",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory to save results",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
    )
    
    args = parser.parse_args()
    
    device = args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu"
    print(f"Loading model from {args.model_path} on {device}...")
    
    # Load model checkpoint
    if os.path.exists(args.model_path):
        checkpoint = torch.load(args.model_path, map_location=device)
        from models.baseline import MLPBaseline
        model = MLPBaseline(input_size=128)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
    else:
        print(f"Warning: Checkpoint {args.model_path} not found. Creating default model for evaluation.")
        from models.baseline import MLPBaseline
        model = MLPBaseline(input_size=128)
    
    model.to(device)
    evaluator = MultiConditionEvaluator(model, device=device)
    
    # Create dummy dataloader for demonstration
    dummy_data = torch.utils.data.TensorDataset(
        torch.randn(50, 128),
        torch.randint(0, 2, (50,))
    )
    dummy_loader = DataLoader(dummy_data, batch_size=16)
    
    test_sets = {cond: dummy_loader for cond in args.test_sets}
    results = evaluator.evaluate_all_conditions(test_sets)
    
    os.makedirs(args.output_dir, exist_ok=True)
    results_path = os.path.join(args.output_dir, "eval_results.json")
    import json
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"Evaluation complete. Results saved to {results_path}")



if __name__ == "__main__":
    main()
