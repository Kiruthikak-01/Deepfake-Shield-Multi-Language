"""
Evaluation metrics for anti-spoofing.

Implements Equal Error Rate (EER) and t-DCF (tandem Detection Cost Function)
as primary metrics for spoofing detection performance.
"""

import numpy as np
from typing import Tuple, List, Optional
from sklearn.metrics import roc_curve, auc, confusion_matrix


def compute_eer(
    scores: np.ndarray,
    labels: np.ndarray,
) -> Tuple[float, float]:
    """
    Compute Equal Error Rate (EER) and optimal threshold.
    
    EER is the point where False Acceptance Rate (FAR) equals False Rejection Rate (FRR).
    
    Args:
        scores: Predicted scores (spoof probabilities) [0, 1]
        labels: Ground truth labels (0 = bona-fide, 1 = spoof)
    
    Returns:
        Tuple of (EER value [0, 1], optimal threshold)
    
    TODO: Implement EER computation
    - Compute FPR and FNR at all possible thresholds
    - FPR = False Positives / Negatives (incorrectly labeled spoof when bona-fide)
    - FNR = False Negatives / Positives (incorrectly labeled bona-fide when spoof)
    - Find threshold where FPR == FNR
    - EER = FPR (or FNR at this point)
    - Return (EER, threshold)
    """
    # Get FPR, TPR and thresholds
    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    fnr = 1.0 - tpr
    
    # Find intersection point where FPR == FNR
    diff = np.abs(fpr - fnr)
    eer_idx = np.argmin(diff)
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    threshold = float(thresholds[eer_idx]) if eer_idx < len(thresholds) else 0.5
    
    return eer, threshold


def compute_tdcf(
    scores: np.ndarray,
    labels: np.ndarray,
    p_target: float = 0.05,
    c_miss: float = 10.0,
    c_false_alarm: float = 1.0,
) -> float:
    """
    Compute t-DCF (tandem Detection Cost Function).
    
    t-DCF is a cost metric that weights false negatives and false positives
    differently, reflecting the relative costs of missing a spoof vs. false alarm.
    
    Args:
        scores: Predicted scores [0, 1]
        labels: Ground truth labels
        p_target: Prior probability of spoofing
        c_miss: Cost of missing a spoof attack
        c_false_alarm: Cost of false alarm (incorrectly detecting spoof)
    
    Returns:
        t-DCF value
    
    TODO: Implement t-DCF computation
    - Compute FNR and FPR at all thresholds
    - Compute minimum detection cost:
      cost = p_target * c_miss * FNR + (1 - p_target) * c_false_alarm * FPR
    - Return minimum cost normalized by baseline cost
    """
    # Get FPR, TPR, thresholds
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1 - tpr
    
    # Compute cost at each threshold
    cost = p_target * c_miss * fnr + (1 - p_target) * c_false_alarm * fpr
    
    # Find minimum cost
    min_cost = np.min(cost)
    
    # Normalize by baseline cost (always accepting as bona-fide)
    baseline_cost = min(p_target * c_miss, (1 - p_target) * c_false_alarm)
    tdcf = min_cost / baseline_cost if baseline_cost > 0 else 0
    
    return tdcf


def compute_accuracy(
    predictions: np.ndarray,
    labels: np.ndarray,
) -> float:
    """
    Compute accuracy.
    
    Args:
        predictions: Predicted labels (0 or 1)
        labels: Ground truth labels
    
    Returns:
        Accuracy [0, 1]
    """
    return np.mean(predictions == labels)


def compute_precision_recall(
    predictions: np.ndarray,
    labels: np.ndarray,
) -> Tuple[float, float, float]:
    """
    Compute precision, recall, and F1 score.
    
    Args:
        predictions: Predicted labels
        labels: Ground truth labels
    
    Returns:
        Tuple of (precision, recall, f1_score)
    """
    cm = confusion_matrix(labels, predictions)
    tn, fp, fn, tp = cm.ravel()
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return precision, recall, f1


def compute_all_metrics(
    scores: np.ndarray,
    labels: np.ndarray,
) -> dict:
    """
    Compute all metrics (EER, t-DCF, accuracy, precision, recall, f1).
    
    Args:
        scores: Predicted scores [0, 1]
        labels: Ground truth labels
    
    Returns:
        Dictionary with all metrics
    """
    eer, threshold = compute_eer(scores, labels)
    tdcf = compute_tdcf(scores, labels)
    preds = (scores >= threshold).astype(int)
    accuracy = compute_accuracy(preds, labels)
    precision, recall, f1 = compute_precision_recall(preds, labels)
    
    return {
        "eer": eer,
        "tdcf": tdcf,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "threshold": threshold,
    }


class MetricsComputer:
    """Compute and aggregate metrics for evaluation."""
    
    def __init__(self):
        """Initialize metrics computer."""
        self.scores_list = []
        self.labels_list = []
        self.conditions = {}  # For per-condition metrics
    
    def add_batch(
        self,
        scores: np.ndarray,
        labels: np.ndarray,
        condition: Optional[str] = None,
    ) -> None:
        """
        Add batch of scores and labels.
        
        Args:
            scores: Batch of scores
            labels: Batch of labels
            condition: Optional condition tag (e.g., "in-domain", "cross-language")
        """
        self.scores_list.append(scores)
        self.labels_list.append(labels)
        
        if condition:
            if condition not in self.conditions:
                self.conditions[condition] = {"scores": [], "labels": []}
            self.conditions[condition]["scores"].append(scores)
            self.conditions[condition]["labels"].append(labels)
    
    def compute_metrics(self) -> dict:
        """
        Compute metrics for all data.
        
        Returns:
            Dictionary with overall and per-condition metrics
        """
        if not self.scores_list:
            return {}
        
        all_scores = np.concatenate(self.scores_list)
        all_labels = np.concatenate(self.labels_list)
        
        results = {
            "overall": compute_all_metrics(all_scores, all_labels)
        }
        
        for cond, data in self.conditions.items():
            cond_scores = np.concatenate(data["scores"])
            cond_labels = np.concatenate(data["labels"])
            results[cond] = compute_all_metrics(cond_scores, cond_labels)
        
        return results

