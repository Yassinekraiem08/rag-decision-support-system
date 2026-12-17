#!/usr/bin/env python3
"""
Ablation Studies Framework

Plan configuration variants for a future evaluation. This script does not
run a model or measure quality, latency or cost. For the measured reranking
experiment, see evaluation/scripts/reranker_ablation.py.

Usage:
    python evaluation/pipelines/ablation_studies.py --experiments all
    python evaluation/pipelines/ablation_studies.py --experiments reranking chunk_size
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import argparse
import json
from pathlib import Path
from typing import Dict, Callable
import pandas as pd


class AblationStudy:
    """Configuration planner for ablation experiments"""

    def __init__(self, dataset_path: str, output_dir: str):
        self.dataset_path = Path(dataset_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.results = {}
        self.baseline_config = self._get_baseline_config()

    def _get_baseline_config(self) -> Dict:
        """Get the reference configuration for the plan"""
        return {
            "use_reranking": True,
            "rerank_top_k": 6,
            "rerank_output_k": 3,
            "use_keyword_boost": True,
            "keyword_boost_weight": 0.1,
            "chunk_size": 200,
            "chunk_overlap": 40,
            "score_threshold": 0.5,
            "embedding_model": "text-embedding-3-small",
            "llm_model": "gpt-4.1-mini"
        }

    def run_experiment(
        self,
        name: str,
        config_modifier: Callable[[Dict], Dict]
    ) -> Dict:
        """
        Prepare an experiment without running inference.

        Args:
            name: Experiment name
            config_modifier: Function that modifies config dict

        Returns:
            Configuration with an explicit unmeasured status and empty metrics
        """
        print(f"\n{'='*80}")
        print(f"Planned variant: {name}")
        print(f"{'='*80}")

        # Apply config modification
        config = config_modifier(self.baseline_config.copy())

        print(f"Configuration:")
        for key, value in config.items():
            if value != self.baseline_config[key]:
                print(f"  ✨ {key}: {value} (changed from {self.baseline_config[key]})")
            else:
                print(f"     {key}: {value}")

        results = {
            "experiment_name": name,
            "config": config,
            "status": "not_evaluated",
            "metrics": {},
        }

        self.results[name] = results
        return results

    def compare_results(self) -> pd.DataFrame:
        """
        Compare results across all experiments.

        Returns:
            DataFrame with comparison table
        """
        if not self.results:
            return pd.DataFrame()

        rows = []
        baseline_metrics = self.results.get("baseline", {}).get("metrics", {})

        for name, result in self.results.items():
            metrics = result["metrics"]
            if not metrics:
                rows.append({"Experiment": name, "Status": "Not evaluated"})
                continue

            # Calculate deltas from baseline
            deltas = {}
            if baseline_metrics:
                for metric, value in metrics.items():
                    baseline_val = baseline_metrics.get(metric, value)
                    if baseline_val != 0:
                        delta_pct = ((value - baseline_val) / baseline_val) * 100
                        deltas[metric] = delta_pct

            row = {
                "Experiment": name,
                "P@3": f"{metrics.get('precision_at_3', 0):.3f}",
                "Latency (ms)": f"{metrics.get('avg_latency_ms', 0):.0f}",
                "Cost/Query": f"${metrics.get('cost_per_query_usd', 0):.4f}",
            }

            # Add delta columns
            if deltas:
                row["ΔP@3 (%)"] = f"{deltas.get('precision_at_3', 0):+.1f}%"
                row["ΔLatency (%)"] = f"{deltas.get('avg_latency_ms', 0):+.1f}%"
                row["ΔCost (%)"] = f"{deltas.get('cost_per_query_usd', 0):+.1f}%"

            rows.append(row)

        return pd.DataFrame(rows)

    def generate_report(self) -> str:
        """Describe the planned variants without inferring performance."""
        lines = [
            "# Ablation plan",
            "",
            "No model calls were made. This file contains configurations only.",
            "",
        ]
        for name, result in self.results.items():
            changes = [
                f"{key}={value}"
                for key, value in result["config"].items()
                if self.baseline_config.get(key) != value
            ]
            details = ", ".join(changes) or "reference configuration"
            lines.append(f"- `{name}` · {details}")
        return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Plan ablation variants without running inference")
    parser.add_argument(
        "--dataset",
        default="evaluation/datasets/base_eval.json",
        help="Path to evaluation dataset"
    )
    parser.add_argument(
        "--output",
        default="evaluation/results/ablation",
        help="Output directory"
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=["all"],
        help="Experiments to run (all, reranking, chunk_size, top_k, threshold)"
    )

    args = parser.parse_args()

    study = AblationStudy(args.dataset, args.output)

    # Define experiments
    experiments = {}

    # Baseline
    experiments["baseline"] = lambda cfg: cfg

    # No reranking
    experiments["no_reranking"] = lambda cfg: {
        **cfg,
        "use_reranking": False,
        "rerank_output_k": 3  # Retrieve directly
    }

    # No keyword boost
    experiments["no_keyword_boost"] = lambda cfg: {
        **cfg,
        "use_keyword_boost": False,
        "keyword_boost_weight": 0.0
    }

    # Different chunk sizes
    experiments["chunk_size_100"] = lambda cfg: {
        **cfg,
        "chunk_size": 100,
        "chunk_overlap": 20
    }

    experiments["chunk_size_500"] = lambda cfg: {
        **cfg,
        "chunk_size": 500,
        "chunk_overlap": 50
    }

    experiments["chunk_size_1000"] = lambda cfg: {
        **cfg,
        "chunk_size": 1000,
        "chunk_overlap": 100
    }

    # Different top-K values
    experiments["top_k_10"] = lambda cfg: {
        **cfg,
        "rerank_top_k": 10,
        "rerank_output_k": 3
    }

    experiments["top_k_20"] = lambda cfg: {
        **cfg,
        "rerank_top_k": 20,
        "rerank_output_k": 3
    }

    # Different score thresholds
    experiments["threshold_0.3"] = lambda cfg: {
        **cfg,
        "score_threshold": 0.3
    }

    experiments["threshold_0.7"] = lambda cfg: {
        **cfg,
        "score_threshold": 0.7
    }

    # Determine which experiments to run
    if "all" in args.experiments:
        experiments_to_run = experiments
    else:
        experiments_to_run = {
            name: modifier
            for name, modifier in experiments.items()
            if any(exp in name for exp in args.experiments)
        }

    # Run experiments
    print(f"\nPlanning {len(experiments_to_run)} configurations...")

    for name, modifier in experiments_to_run.items():
        study.run_experiment(name, modifier)

    # Generate report
    print(f"\n{'='*80}")
    print("CONFIGURATION PLAN ONLY")
    print(f"{'='*80}\n")

    print(study.generate_report())

    # Save results
    output_file = study.output_dir / "ablation_results.json"
    with open(output_file, "w") as f:
        json.dump(study.results, f, indent=2)

    print(f"\nUnmeasured configurations saved to: {output_file}")


if __name__ == "__main__":
    main()
