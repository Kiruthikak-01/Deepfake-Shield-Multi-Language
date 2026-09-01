"""Unit tests for evaluation metrics and reporting."""

import pytest
import numpy as np
from pathlib import Path
from eval.metrics import (
    compute_eer,
    compute_tdcf,
    compute_accuracy,
    compute_precision_recall,
    compute_all_metrics,
    MetricsComputer,
)
from eval.reporters import (
    EvaluationReporter,
    PerConditionReporter,
    format_metrics_table,
    compare_models,
)


class TestMetrics:
    """Test suite for anti-spoofing evaluation metrics."""

    def test_compute_eer_perfect(self):
        """Test EER with perfectly separated scores."""
        scores = np.array([0.05, 0.1, 0.15, 0.85, 0.9, 0.95])
        labels = np.array([0, 0, 0, 1, 1, 1])
        eer, threshold = compute_eer(scores, labels)
        assert 0.0 <= eer <= 0.05
        assert 0.15 <= threshold <= 0.85

    def test_compute_tdcf(self):
        """Test t-DCF computation."""
        scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
        labels = np.array([0, 0, 0, 1, 1, 1])
        tdcf = compute_tdcf(scores, labels)
        assert isinstance(tdcf, (float, np.floating))
        assert tdcf >= 0.0

    def test_compute_accuracy(self):
        """Test accuracy calculation."""
        preds = np.array([0, 1, 1, 0])
        labels = np.array([0, 1, 0, 0])
        acc = compute_accuracy(preds, labels)
        assert acc == 0.75

    def test_compute_precision_recall(self):
        """Test precision, recall, and F1 calculation."""
        preds = np.array([0, 1, 1, 0])
        labels = np.array([0, 1, 0, 0])
        precision, recall, f1 = compute_precision_recall(preds, labels)
        assert precision == 0.5
        assert recall == 1.0
        assert round(f1, 2) == 0.67

    def test_compute_all_metrics(self):
        """Test all metrics aggregator."""
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        labels = np.array([0, 0, 1, 1])
        metrics = compute_all_metrics(scores, labels)
        for key in ["eer", "tdcf", "accuracy", "precision", "recall", "f1", "threshold"]:
            assert key in metrics

    def test_metrics_computer(self):
        """Test MetricsComputer batch and per-condition aggregation."""
        computer = MetricsComputer()
        scores1 = np.array([0.1, 0.9])
        labels1 = np.array([0, 1])
        scores2 = np.array([0.2, 0.8])
        labels2 = np.array([0, 1])
        
        computer.add_batch(scores1, labels1, condition="clean")
        computer.add_batch(scores2, labels2, condition="noisy")
        
        results = computer.compute_metrics()
        assert "overall" in results
        assert "clean" in results
        assert "noisy" in results


class TestReporters:
    """Test suite for evaluation reporters."""

    def test_evaluation_reporter(self, tmp_path):
        """Test text, JSON, and CSV report generation."""
        reporter = EvaluationReporter(output_dir=str(tmp_path))
        results = {
            "in-domain": {"eer": 0.02, "accuracy": 0.98, "tdcf": 0.05},
            "cross-dataset": {"eer": 0.08, "accuracy": 0.92, "tdcf": 0.15},
        }

        # Text
        text_report = reporter.generate_text_report(results, output_file="report.txt")
        assert "AI Voice Deepfake Shield Evaluation Report" in text_report
        assert (tmp_path / "report.txt").exists()

        # CSV
        reporter.generate_csv_report(results, output_file="report.csv")
        assert (tmp_path / "report.csv").exists()

        # JSON
        reporter.generate_json_report(results, output_file="report.json")
        assert (tmp_path / "report.json").exists()

    def test_format_metrics_table(self):
        """Test ASCII table formatting."""
        results = {
            "in-domain": {"eer": 0.02, "accuracy": 0.98, "tdcf": 0.05},
        }
        table = format_metrics_table(results)
        assert "Condition" in table
        assert "in-domain" in table

    def test_compare_models(self):
        """Test comparing multiple models."""
        comparison = {
            "Baseline-LFCC": {"in-domain": {"eer": 0.05, "accuracy": 0.95, "tdcf": 0.1}},
            "Wav2Vec2-FT": {"in-domain": {"eer": 0.01, "accuracy": 0.99, "tdcf": 0.02}},
        }
        output = compare_models(comparison)
        assert "Baseline-LFCC" in output
        assert "Wav2Vec2-FT" in output
