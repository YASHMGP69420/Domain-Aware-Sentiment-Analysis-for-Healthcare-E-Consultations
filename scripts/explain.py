"""CLI entrypoint for single-text SHAP token-level sentiment explanation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from healthcare_sentiment.explainability import SentimentExplainer
from healthcare_sentiment.models.predict import SentimentPredictor


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for single-text SHAP explanation."""
    parser = argparse.ArgumentParser(
        description="Run BioBERT sentiment prediction with word-level SHAP explainability."
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to saved HuggingFace model checkpoint directory.",
    )
    parser.add_argument(
        "--text",
        required=True,
        help="Input consultation text to classify and explain.",
    )
    parser.add_argument(
        "--max-evals",
        type=int,
        default=None,
        help="Optional maximum SHAP evaluations (capped on CPU by default).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
        help="Maximum sequence length for tokenization (default: 128).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional torch device override (e.g., cpu, cuda).",
    )
    parser.add_argument(
        "--output-html",
        default=None,
        help="Optional path to write SHAP text explanation HTML.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run single-text SHAP explanation and print JSON summary."""
    args = parse_args(argv)
    predictor = SentimentPredictor(
        args.checkpoint,
        max_length=args.max_length,
        device=args.device,
    )
    explainer = SentimentExplainer(predictor)
    result = explainer.explain(args.text, max_evals=args.max_evals)

    if args.output_html:
        output_path = Path(args.output_html)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(result["html"], encoding="utf-8")

    sorted_words = sorted(
        result["word_attributions"],
        key=lambda item: abs(item["score"]),
        reverse=True,
    )
    summary = {
        "label": result["label"],
        "confidence": result["confidence"],
        "max_evals_used": result["max_evals_used"],
        "probabilities": result["probabilities"],
        "top_word_attributions": sorted_words,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
