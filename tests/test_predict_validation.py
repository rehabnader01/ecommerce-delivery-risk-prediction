"""Predict must refuse an input whose columns do not match the saved model."""

from __future__ import annotations

import pandas as pd
import pytest

from ecommerce_delivery_risk_prediction.modeling import train as train_module
from ecommerce_delivery_risk_prediction.modeling.model_factory import EXCLUDED_FEATURES
from ecommerce_delivery_risk_prediction.modeling.predict import load_artifact, predict_frame


@pytest.fixture
def trained_model(synthetic_splits, tmp_path):
    """A trained artifact plus the metadata and a frame to score."""
    model_path = tmp_path / "model.joblib"
    train_module.train_model(
        model_name="logistic_regression",
        features_path=synthetic_splits["train_features"],
        labels_path=synthetic_splits["train_labels"],
        model_path=model_path,
        echo=lambda *args, **kwargs: None,
    )
    pipeline, metadata = load_artifact(model_path)
    return pipeline, metadata, pd.read_csv(synthetic_splits["validation_features"])


def test_missing_column_raises_and_names_it(trained_model):
    """A dropped feature is named in the error."""
    pipeline, metadata, features = trained_model
    broken = features.drop(columns=["estimated_delivery_days"])

    with pytest.raises(ValueError, match="estimated_delivery_days"):
        predict_frame(pipeline, metadata, broken)


def test_unexpected_column_raises_and_names_it(trained_model):
    """A stray column is named in the error."""
    pipeline, metadata, features = trained_model
    broken = features.assign(customer_city="sao paulo")

    with pytest.raises(ValueError, match="customer_city"):
        predict_frame(pipeline, metadata, broken)


def test_excluded_column_is_allowed_and_dropped(trained_model):
    """The excluded delivery-window column may arrive and is ignored."""
    pipeline, metadata, features = trained_model

    assert all(column in features.columns for column in EXCLUDED_FEATURES)
    predictions = predict_frame(pipeline, metadata, features)

    assert len(predictions) == len(features)
