"""CLI entrypoint for multi-model 3-class benchmark comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

from healthcare_sentiment.config import load_train_config
from healthcare_sentiment.models.benchmark import BENCHMARK_MODELS, run_benchmark


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for benchmark CLI."""
    parser = argparse.ArgumentParser(
        description="Run side-by-side 3-class benchmark (BioBERT, Bio_ClinicalBERT, RoBERTa-base)."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="uci_drug_review",
        help="Processed dataset name under data/processed/ (default: uci_drug_review).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/base.yaml"),
        help="Path to YAML training configuration.",
    )
    parser.add_argument(
        "--fast-dev",
        action="store_true",
        help="Run a fast 2-step smoke benchmark on a tiny subset.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(BENCHMARK_MODELS.keys()),
        choices=list(BENCHMARK_MODELS.keys()),
        help="Model slugs to benchmark (default: all 3).",
    )
    return parser


def main() -> None:
    """Run multi-model benchmark CLI."""
    parser = build_parser()
    args = parser.parse_args()
    config = load_train_config(args.config)
    result = run_benchmark(
        dataset_name=args.dataset,
        config=config,
        models=args.models,
        fast_dev=args.fast_dev,
        epochs=args.epochs,
    )
    print(f"Benchmark complete. Metrics saved to {result['metrics_path']}")


if __name__ == "__main__":
    main()
