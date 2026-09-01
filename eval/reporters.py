"""Report generation for evaluation results."""

import json
import csv
from typing import Dict, Any, List, Optional
from pathlib import Path
from datetime import datetime


class EvaluationReporter:
    """Generate evaluation reports."""
    
    def __init__(self, output_dir: str = "results"):
        """
        Initialize reporter.
        
        Args:
            output_dir: Directory to save reports
        """
        self.output_dir = output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    def generate_text_report(
        self,
        results: Dict[str, Dict[str, float]],
        output_file: Optional[str] = None,
    ) -> str:
        """Generate text report of results."""
        lines = [
            "=" * 60,
            f"AI Voice Deepfake Shield Evaluation Report - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 60,
            "",
        ]
        
        for condition, metrics in results.items():
            lines.append(f"Condition: {condition}")
            lines.append("-" * 40)
            for k, v in metrics.items():
                if isinstance(v, float):
                    lines.append(f"  {k:15s}: {v:.4f}")
                else:
                    lines.append(f"  {k:15s}: {v}")
            lines.append("")
        
        report_str = "\n".join(lines)
        if output_file:
            filepath = Path(self.output_dir) / output_file
            with open(filepath, "w") as f:
                f.write(report_str)
        return report_str
    
    def generate_csv_report(
        self,
        results: Dict[str, Dict[str, float]],
        output_file: Optional[str] = None,
    ) -> None:
        """Generate CSV report of results."""
        filepath = Path(self.output_dir) / (output_file or "report.csv")
        if not results:
            return
        
        fieldnames = ["condition"] + list(next(iter(results.values())).keys())
        with open(filepath, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for cond, metrics in results.items():
                row = {"condition": cond}
                row.update(metrics)
                writer.writerow(row)
    
    def generate_json_report(
        self,
        results: Dict[str, Dict[str, float]],
        output_file: Optional[str] = None,
    ) -> None:
        """Generate JSON report of results."""
        filepath = Path(self.output_dir) / (output_file or "report.json")
        data = {
            "timestamp": datetime.now().isoformat(),
            "results": results,
        }
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)


class PerConditionReporter:
    """Generate per-condition and per-language reports."""
    
    def __init__(self):
        """Initialize per-condition reporter."""
        self.condition_results = {}
        self.language_results = {}
    
    def add_condition_result(
        self,
        condition: str,
        dataset: str,
        language: str,
        metrics: Dict[str, float],
    ) -> None:
        """Add result for a condition."""
        if condition not in self.condition_results:
            self.condition_results[condition] = []
        self.condition_results[condition].append(metrics)
        
        if language not in self.language_results:
            self.language_results[language] = []
        self.language_results[language].append(metrics)
    
    def get_language_summary(self, language: str) -> Dict[str, float]:
        """Get summary metrics for a language."""
        if language not in self.language_results or not self.language_results[language]:
            return {}
        
        res_list = self.language_results[language]
        summary = {}
        for key in res_list[0].keys():
            vals = [r[key] for r in res_list if key in r and isinstance(r[key], (int, float))]
            if vals:
                summary[key] = float(sum(vals) / len(vals))
        return summary
    
    def get_condition_summary(self, condition: str) -> Dict[str, float]:
        """Get summary metrics for a condition."""
        if condition not in self.condition_results or not self.condition_results[condition]:
            return {}
        
        res_list = self.condition_results[condition]
        summary = {}
        for key in res_list[0].keys():
            vals = [r[key] for r in res_list if key in r and isinstance(r[key], (int, float))]
            if vals:
                summary[key] = float(sum(vals) / len(vals))
        return summary


def format_metrics_table(
    results: Dict[str, Dict[str, float]],
    metrics_to_show: List[str] = ["eer", "tdcf", "accuracy"],
) -> str:
    """Format results as ASCII table."""
    header = f"| {'Condition':<25} | " + " | ".join([f"{m.upper():<10}" for m in metrics_to_show]) + " |"
    separator = "|" + "-" * 27 + "|" + "|".join(["-" * 12 for _ in metrics_to_show]) + "|"
    lines = [header, separator]
    
    for cond, metrics in results.items():
        vals = []
        for m in metrics_to_show:
            val = metrics.get(m, metrics.get(m.lower(), "N/A"))
            if isinstance(val, float):
                vals.append(f"{val:<10.4f}")
            else:
                vals.append(f"{str(val):<10}")
        lines.append(f"| {cond:<25} | " + " | ".join(vals) + " |")
    
    return "\n".join(lines)


def compare_models(
    model_results: Dict[str, Dict[str, Dict[str, float]]],
) -> str:
    """Compare results across multiple models."""
    lines = ["Model Comparison Summary:", "=" * 50]
    for model_name, results in model_results.items():
        lines.append(f"\nModel: {model_name}")
        lines.append(format_metrics_table(results))
    return "\n".join(lines)

