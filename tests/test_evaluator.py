"""Unit tests for clinical evaluation metrics and ROC/CM plot generation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from healthcare_sentiment.models.evaluate import (
    compute_classification_metrics,
    evaluate_and_save,
)


def test_compute_classification_metrics_binary_and_multiclass():
    # Binary
    y_true_bin = np.array([0, 0, 1, 1])
    y_pred_bin = np.array([0, 1, 1, 1])
    y_prob_bin = np.array([[0.9, 0.1], [0.4, 0.6], [0.2, 0.8], [0.1, 0.9]])
    m_bin = compute_classification_metrics(
        y_true_bin, y_pred_bin, y_prob_bin, ["Negative", "Positive"]
    )
    assert m_bin["accuracy"] == 0.75
    assert 0.0 <= m_bin["macro_f1"] <= 1.0
    assert 0.0 <= m_bin["weighted_f1"] <= 1.0
    assert m_bin["roc_auc_macro"] is not None
    assert set(m_bin["per_class_roc_auc"].keys()) == {"Negative", "Positive"}

    # 3-class
    y_true_3 = np.array([0, 1, 2, 0, 1, 2])
    y_pred_3 = np.array([0, 1, 2, 0, 2, 2])
    y_prob_3 = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.7, 0.2, 0.1],
            [0.1, 0.3, 0.6],
            [0.1, 0.2, 0.7],
        ]
    )
    m_3 = compute_classification_metrics(
        y_true_3, y_pred_3, y_prob_3, ["Negative", "Neutral", "Positive"]
    )
    assert m_3["accuracy"] == 5 / 6
    assert m_3["roc_auc_macro"] is not None
    assert set(m_3["per_class_roc_auc"].keys()) == {"Negative", "Neutral", "Positive"}


def test_evaluate_and_save_writes_all_artifacts(tmp_path: Path):
    class _DummyTrainer:
        state = SimpleNamespace(log_history=[{"epoch": 1.0, "eval_macro_f1": 0.85}])

        def predict(self, _ds):
            logits = np.array(
                [
                    [2.0, -1.0, -1.0],
                    [-1.0, 2.0, -1.0],
                    [-1.0, -1.0, 2.0],
                    [2.0, -1.0, -1.0],
                ]
            )
            labels = np.array([0, 1, 2, 0])
            return SimpleNamespace(predictions=logits, label_ids=labels)

    report_dir = tmp_path / "reports" / "sample_biobert"
    metrics = evaluate_and_save(
        _DummyTrainer(),
        val_dataset=None,
        label_names=["Negative", "Neutral", "Positive"],
        report_dir=report_dir,
    )
    assert metrics["accuracy"] == 1.0
    assert (report_dir / "metrics.json").exists()
    assert (report_dir / "training_history.json").exists()
    assert (report_dir / "roc_curve.png").exists()
    assert (report_dir / "confusion_matrix.png").exists()

    loaded = json.loads((report_dir / "metrics.json").read_text(encoding="utf-8"))
    assert loaded["macro_f1"] == 1.0
