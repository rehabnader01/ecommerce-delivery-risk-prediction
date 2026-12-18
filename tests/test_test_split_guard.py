"""The held-out test split must never be read by the modeling layer."""

from __future__ import annotations

import pandas as pd
import pytest

from ecommerce_delivery_risk_prediction.modeling import evaluate as evaluate_module
from ecommerce_delivery_risk_prediction.modeling import train as train_module
from ecommerce_delivery_risk_prediction.modeling.model_factory import guard_against_test_split


def test_guard_rejects_a_test_split_path(tmp_path):
    """A file named X_test.csv is refused."""
    with pytest.raises(ValueError, match="test split"):
        guard_against_test_split(tmp_path / "X_test.csv")


def test_guard_allows_train_and_validation_paths(tmp_path):
    """Training and validation paths pass."""
    guard_against_test_split(tmp_path / "X_train.csv", tmp_path / "X_validation.csv")


def test_train_model_refuses_the_test_split(synthetic_splits, tmp_path):
    """Training cannot be pointed at the held-out split."""
    test_features = tmp_path / "X_test.csv"
    pd.read_csv(synthetic_splits["validation_features"]).to_csv(test_features, index=False)

    with pytest.raises(ValueError, match="test split"):
        train_module.train_model(
            model_name="dummy",
            features_path=test_features,
            labels_path=synthetic_splits["train_labels"],
            model_path=tmp_path / "model.joblib",
            echo=lambda *args, **kwargs: None,
        )


def test_comparison_refuses_the_test_split(synthetic_splits, tmp_path):
    """The comparison cannot be pointed at the held-out split."""
    test_labels = tmp_path / "y_test.csv"
    pd.read_csv(synthetic_splits["validation_labels"]).to_csv(test_labels, index=False)

    with pytest.raises(ValueError, match="test split"):
        evaluate_module.run_comparison(
            train_features_path=synthetic_splits["train_features"],
            train_labels_path=synthetic_splits["train_labels"],
            validation_features_path=synthetic_splits["validation_features"],
            validation_labels_path=test_labels,
            models=["dummy"],
            echo=lambda *args, **kwargs: None,
        )


def test_comparison_writes_a_table(synthetic_splits, tmp_path):
    """A short comparison returns the agreed columns and writes CSV plus Markdown."""
    table = evaluate_module.run_comparison(
        train_features_path=synthetic_splits["train_features"],
        train_labels_path=synthetic_splits["train_labels"],
        validation_features_path=synthetic_splits["validation_features"],
        validation_labels_path=synthetic_splits["validation_labels"],
        models=["logistic_regression", "dummy"],
        output_dir=tmp_path / "reports",
        echo=lambda *args, **kwargs: None,
    )

    assert set(table["model"]) == {"logistic_regression", "dummy"}
    for column in ("average_precision", "precision", "recall", "f1", "roc_auc", "threshold"):
        assert column in table.columns
    assert (tmp_path / "reports" / "model_comparison.csv").exists()
    assert (tmp_path / "reports" / "model_comparison.md").exists()
