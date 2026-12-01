"""CLI entrypoint for checkpoint-based single-text and batch CSV sentiment inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from healthcare_sentiment.models.predict import SentimentPredictor


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for sentiment prediction."""
    parser = argparse.ArgumentParser(
        description="Run BioBERT sentiment inference from a saved checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to saved HuggingFace model checkpoint directory.",
    )
    parser.add_argument(
        "--text",
        default=None,
        help="Single input text to classify.",
    )
    parser.add_argument(
        "--input-csv",
        default=None,
        help="Path to input CSV containing a 'text' or 'clean_text' column.",
    )
    parser.add_argument(
        "--output-csv",
        default=None,
        help="Optional path to write batch predictions CSV.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for inference (default: 32).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run single-text or batch CSV sentiment prediction."""
    args = parse_args(argv)
    if not args.text and not args.input_csv:
        raise ValueError("Provide either --text or --input-csv.")

    predictor = SentimentPredictor(args.checkpoint)

    if args.text is not None:
        result = predictor.predict(args.text)
        print(json.dumps(result, indent=2))
        return 0

    input_path = Path(args.input_csv)
    df = pd.read_csv(input_path, encoding="utf-8")
    text_col = (
        "text"
        if "text" in df.columns
        else "clean_text"
        if "clean_text" in df.columns
        else None
    )
    if text_col is None:
        raise ValueError(
            f"Input CSV {input_path} must contain a 'text' or 'clean_text' column."
        )

    texts = df[text_col].fillna("").astype(str).tolist()
    predictions = predictor.predict_batch(texts, batch_size=args.batch_size)

    df["predicted_label"] = [pred["label"] for pred in predictions]
    df["confidence"] = [pred["confidence"] for pred in predictions]
    if predictions:
        for label_name in predictions[0]["probabilities"]:
            df[f"prob_{label_name}"] = [
                pred["probabilities"][label_name] for pred in predictions
            ]

    if args.output_csv:
        output_path = Path(args.output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False, encoding="utf-8")
    else:
        print(df[["predicted_label", "confidence"]].to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
