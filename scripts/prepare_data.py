"""CLI entrypoint for preparing reproducible train/validation splits."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from healthcare_sentiment.config import load_config, set_seed
from healthcare_sentiment.data.loaders import load_sample_consultations
from healthcare_sentiment.data.preprocessing import preprocess_dataframe
from healthcare_sentiment.data.splits import (
    compute_balanced_class_weights,
    save_processed,
    stratified_split,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare cleaned, deduplicated, stratified healthcare sentiment splits."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="sample",
        choices=["sample"],
        help="Dataset to prepare (default: sample).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run strictly offline without network/Kaggle downloads.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/base.yaml",
        help="Path to YAML configuration file.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config)
    set_seed(cfg.seed)

    logger.info(
        "Preparing dataset=%s offline=%s seed=%d val_size=%.2f",
        args.dataset,
        args.offline,
        cfg.seed,
        cfg.val_size,
    )

    raw_df = load_sample_consultations(cfg.sample_path)
    clean_df = preprocess_dataframe(raw_df, text_col="text", label_col="sentiment_label")
    train_df, val_df = stratified_split(
        clean_df,
        label_col="label",
        val_size=cfg.val_size,
        seed=cfg.seed,
        text_col="clean_text",
    )
    class_weights = compute_balanced_class_weights(train_df["label"])

    output_dir = Path(cfg.processed_dir) / args.dataset
    save_processed(
        train_df=train_df,
        val_df=val_df,
        class_weights=class_weights,
        output_dir=output_dir,
        dataset_name=args.dataset,
        seed=cfg.seed,
    )
    logger.info("Done. Processed artifacts written to %s", output_dir)


if __name__ == "__main__":
    main()
