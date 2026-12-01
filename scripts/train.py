"""CLI entrypoint for BioBERT fine-tuning and clinical evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

from healthcare_sentiment.config import load_train_config
from healthcare_sentiment.models.evaluate import evaluate_and_save
from healthcare_sentiment.models.trainer import train_biobert

ALLOWED_DATASETS = {"sample", "uci_drug_review", "cleveland_clinic"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune BioBERT on healthcare sentiment data.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="sample",
        help="Processed dataset name under data/processed/ (e.g. sample, uci_drug_review).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/base.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--fast-dev",
        action="store_true",
        help="Run a tiny 2-step smoke training pass on a small subset.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Override max training steps (-1 uses epochs).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs.",
    )
    parser.add_argument(
        "--unweighted",
        action="store_true",
        help="Disable class_weights.json and use unweighted CrossEntropyLoss.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dataset not in ALLOWED_DATASETS and not Path("data/processed", args.dataset).exists():
        raise ValueError(
            f"Unknown dataset '{args.dataset}'. Expected one of {sorted(ALLOWED_DATASETS)} "
            "or an existing directory under data/processed/."
        )

    config = load_train_config(args.config)
    trainer, _train_result, val_ds, label_names = train_biobert(
        args.dataset,
        config,
        fast_dev=args.fast_dev,
        max_steps=args.max_steps,
        epochs=args.epochs,
        unweighted=args.unweighted,
    )
    report_dir = Path(config.reports_dir) / f"{args.dataset}_biobert"
    metrics = evaluate_and_save(trainer, val_ds, label_names, report_dir)
    print(
        f"Training complete for '{args.dataset}' ({len(val_ds)} val rows, "
        f"macro_f1={metrics['macro_f1']:.4f}, accuracy={metrics['accuracy']:.4f})."
    )


if __name__ == "__main__":
    main()
