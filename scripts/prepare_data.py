"""CLI entrypoint for preparing reproducible train/validation splits."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from healthcare_sentiment.config import DataConfig, load_config, set_seed
from healthcare_sentiment.data.loaders import (
    load_cleveland_clinic,
    load_sample_consultations,
    load_uci_drug_review,
)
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
        choices=["sample", "uci_drug_review", "cleveland_clinic", "all"],
        help="Dataset to prepare (default: sample).",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Use full UCI Drug Review dataset instead of the default 24K stratified subset.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run strictly offline without network/Kaggle downloads.",
    )
    parser.add_argument(
        "--local-path",
        type=str,
        default=None,
        help="Optional local CSV/TSV/Parquet path for uci_drug_review or cleveland_clinic.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/base.yaml",
        help="Path to YAML configuration file.",
    )
    return parser.parse_args(argv)


def _prepare_single_dataset(
    dataset_name: str,
    cfg: DataConfig,
    *,
    full: bool,
    offline: bool,
    local_path: str | None,
) -> Path:
    if dataset_name == "sample":
        raw_df = load_sample_consultations(cfg.sample_path)
        clean_df = preprocess_dataframe(raw_df, text_col="text", label_col="sentiment_label")
    elif dataset_name == "uci_drug_review":
        clean_df = load_uci_drug_review(
            cfg,
            full=full,
            offline=offline,
            local_path=local_path,
        )
    elif dataset_name == "cleveland_clinic":
        clean_df = load_cleveland_clinic(
            cfg,
            offline=offline,
            local_path=local_path,
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    train_df, val_df = stratified_split(
        clean_df,
        label_col="label",
        val_size=cfg.val_size,
        seed=cfg.seed,
        text_col="clean_text",
    )
    class_weights = compute_balanced_class_weights(train_df["label"])

    output_dir = Path(cfg.processed_dir) / dataset_name
    save_processed(
        train_df=train_df,
        val_df=val_df,
        class_weights=class_weights,
        output_dir=output_dir,
        dataset_name=dataset_name,
        seed=cfg.seed,
    )
    logger.info("Done preparing %s. Processed artifacts written to %s", dataset_name, output_dir)
    return output_dir


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config)
    set_seed(cfg.seed)

    logger.info(
        "Preparing dataset=%s full=%s offline=%s seed=%d val_size=%.2f",
        args.dataset,
        args.full,
        args.offline,
        cfg.seed,
        cfg.val_size,
    )

    datasets_to_run = (
        ["sample", "uci_drug_review", "cleveland_clinic"]
        if args.dataset == "all"
        else [args.dataset]
    )
    for ds_name in datasets_to_run:
        _prepare_single_dataset(
            ds_name,
            cfg,
            full=args.full,
            offline=args.offline,
            local_path=args.local_path if args.dataset != "all" else None,
        )


if __name__ == "__main__":
    main()
