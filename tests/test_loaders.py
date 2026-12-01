"""Unit tests for UCI Drug Review and Cleveland Clinic dataset loaders."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from healthcare_sentiment.config import DataConfig
from healthcare_sentiment.data import loaders


def test_uci_rating_mapping_and_cleaning() -> None:
    raw_df = pd.DataFrame(
        [
            {"review": "Severe rash &amp; nausea.<br />", "rating": 1},
            {"review": "Did not help at all.", "rating": 4},
            {"review": "Moderate effect, &#039;okay&#039; overall.", "rating": 5},
            {"review": "Mixed results so far.", "rating": 6},
            {"review": "IV therapy worked well.", "rating": 7},
            {"review": "IV therapy worked well.", "rating": 7},  # exact duplicate
            {"review": "Complete recovery!", "rating": 10},
        ]
    )
    cfg = DataConfig(uci_subset_size=24000, seed=42)
    out = loaders.load_uci_drug_review(cfg, raw_df=raw_df)

    assert len(out) == 6
    assert out["label"].tolist() == [0, 0, 1, 1, 2, 2]
    assert out.loc[0, "clean_text"] == "Severe rash & nausea."
    assert out.loc[2, "clean_text"] == "Moderate effect, 'okay' overall."
    assert "IV therapy worked well." in out["clean_text"].tolist()


def test_uci_stratified_subsetting_and_full_mode() -> None:
    rows = []
    ratings_by_class = [2, 5, 9]  # Neg=0, Neu=1, Pos=2
    for idx in range(120):
        rows.append(
            {
                "review": f"Unique clinical drug review #{idx}",
                "rating": ratings_by_class[idx % 3],
            }
        )
    # Add 10 duplicates that must be removed BEFORE subsetting
    for idx in range(10):
        rows.append(
            {
                "review": f"Unique clinical drug review #{idx}",
                "rating": ratings_by_class[idx % 3],
            }
        )
    raw_df = pd.DataFrame(rows)
    cfg = DataConfig(uci_subset_size=60, seed=42)

    subset_a = loaders.load_uci_drug_review(cfg, full=False, raw_df=raw_df)
    subset_b = loaders.load_uci_drug_review(cfg, full=False, raw_df=raw_df)
    full_df = loaders.load_uci_drug_review(cfg, full=True, raw_df=raw_df)

    assert len(subset_a) == 60
    assert subset_a["clean_text"].tolist() == subset_b["clean_text"].tolist()
    assert subset_a["label"].value_counts().to_dict() == {0: 20, 1: 20, 2: 20}
    assert len(full_df) == 120


def test_uci_invalid_rating_raises_value_error() -> None:
    bad_df = pd.DataFrame([{"review": "Some text", "rating": 11}])
    with pytest.raises(ValueError, match="rating"):
        loaders.load_uci_drug_review(DataConfig(), raw_df=bad_df)


def test_cleveland_clinic_column_alias_normalization() -> None:
    df_strings = pd.DataFrame(
        [
            {"feedback": "Wait time was terrible &amp; staff rushed.", "sentiment": "Negative"},
            {"feedback": "Dr. Patel explained every step clearly!", "sentiment": "Positive"},
        ]
    )
    out_strings = loaders.load_cleveland_clinic(DataConfig(), raw_df=df_strings)
    assert out_strings["label"].tolist() == [0, 1]
    assert out_strings.loc[0, "clean_text"] == "Wait time was terrible & staff rushed."

    df_ratings = pd.DataFrame(
        [
            {"comment": "Very poor follow-up.", "rating": 1},
            {"comment": "Excellent telehealth consult.", "rating": 5},
        ]
    )
    out_ratings = loaders.load_cleveland_clinic(DataConfig(), raw_df=df_ratings)
    assert out_ratings["label"].tolist() == [0, 1]


def test_cleveland_clinic_local_csv_loading(tmp_path: Path) -> None:
    csv_path = tmp_path / "cleveland.csv"
    pd.DataFrame(
        [
            {"review": "Long delay at pharmacy.", "label": 0},
            {"review": "Prompt diagnosis and care.", "label": 1},
        ]
    ).to_csv(csv_path, index=False, encoding="utf-8")

    out = loaders.load_cleveland_clinic(DataConfig(), local_path=csv_path)
    assert len(out) == 2
    assert out["label"].tolist() == [0, 1]


def test_loaders_offline_and_remote_failure_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = DataConfig(
        raw_dir=str(tmp_path / "empty_raw"),
        sample_path="data/sample/sample_consultations.csv",
        cleveland_kaggle_slug="org/cleveland-feedback",
    )

    uci_offline = loaders.load_uci_drug_review(cfg, offline=True)
    assert len(uci_offline) == 42
    assert set(uci_offline["label"].unique()) == {0, 1, 2}

    cleveland_offline = loaders.load_cleveland_clinic(cfg, offline=True)
    assert len(cleveland_offline) == 28
    assert set(cleveland_offline["label"].unique()) == {0, 1}

    def _fail(*_args: object, **_kwargs: object) -> pd.DataFrame:
        raise RuntimeError("Simulated network outage")

    monkeypatch.setattr(loaders, "_download_kaggle_tabular", _fail)
    monkeypatch.setattr(loaders, "_download_hf_uci_drug_review", _fail)

    uci_fallback = loaders.load_uci_drug_review(cfg, offline=False)
    cleveland_fallback = loaders.load_cleveland_clinic(cfg, offline=False)
    assert len(uci_fallback) == 42
    assert len(cleveland_fallback) == 28
