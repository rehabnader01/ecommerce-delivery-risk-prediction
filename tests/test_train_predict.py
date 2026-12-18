"""End-to-end: train on a small synthetic slice, then predict with the saved artifact."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from ecommerce_delivery_risk_prediction.modeling import predict as predict_module
from ecommerce_delivery_risk_prediction.modeling import train as train_module
from ecommerce_delivery_risk_prediction.modeling.model_factory import (
    available_models,
    positive_scores,
    select_features,
    to_binary_target,
)


def test_train_model_saves_a_pipeline_and_metadata(synthetic_splits, tmp_path):
    """Training writes the fitted pipeline next to a readable metadata JSON."""
    model_path = tmp_path / "models" / "late_delivery_lr.joblib"

    metadata = train_module.train_model(
        model_name="logistic_regression",
        features_path=synthetic_splits["train_features"],
        labels_path=synthetic_splits["train_labels"],
        model_path=model_path,
        validation_features_path=synthetic_splits["validation_features"],
        validation_labels_path=synthetic_splits["validation_labels"],
        echo=lambda *args, **kwargs: None,
    )

    assert model_path.exists()
    artifact = joblib.load(model_path)
    assert "pipeline" in artifact and "metadata" in artifact

    metadata_path = model_path.with_name("late_delivery_lr_metadata.json")
    saved = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert saved["model_name"] == "logistic_regression"
    assert len(saved["features"]) == 18
    assert saved["threshold_source"] == "validation_f1"
    assert 0.0 <= saved["threshold"] <= 1.0
    assert saved["validation_metrics"]["average_precision"] >= 0.0
    assert metadata["train_rows"] == 200


def test_train_model_accepts_a_directory_as_model_path(synthetic_splits, tmp_path):
    """A directory path stores the artifact as <model_name>.joblib inside it."""
    metadata = train_module.train_model(
        model_name="dummy",
        features_path=synthetic_splits["train_features"],
        labels_path=synthetic_splits["train_labels"],
        model_path=tmp_path / "models",
        echo=lambda *args, **kwargs: None,
    )

    assert (tmp_path / "models" / "dummy.joblib").exists()
    assert metadata["threshold_source"] == "default"


def test_predict_frame_returns_a_probability_column(synthetic_splits, tmp_path):
    """Predictions carry the late probability and the thresholded label."""
    model_path = tmp_path / "model.joblib"
    train_module.train_model(
        model_name="logistic_regression",
        features_path=synthetic_splits["train_features"],
        labels_path=synthetic_splits["train_labels"],
        model_path=model_path,
        validation_features_path=synthetic_splits["validation_features"],
        validation_labels_path=synthetic_splits["validation_labels"],
        echo=lambda *args, **kwargs: None,
    )
    pipeline, metadata = predict_module.load_artifact(model_path)
    features = pd.read_csv(synthetic_splits["validation_features"])

    predictions = predict_module.predict_frame(pipeline, metadata, features)

    assert len(predictions) == len(features)
    assert list(predictions.columns) == [
        "row_number",
        "late_probability",
        "predicted_delivery_risk",
        "threshold",
    ]
    assert predictions["late_probability"].between(0, 1).all()
    assert set(predictions["predicted_delivery_risk"]).issubset({"Late", "On-time"})


def test_predict_cli_writes_a_csv(synthetic_splits, tmp_path):
    """The predict entry point writes one row per input row."""
    model_path = tmp_path / "model.joblib"
    train_module.train_model(
        model_name="linear_svm",
        features_path=synthetic_splits["train_features"],
        labels_path=synthetic_splits["train_labels"],
        model_path=model_path,
        echo=lambda *args, **kwargs: None,
    )
    predictions_path = tmp_path / "predictions.csv"

    predict_module.main(
        features_path=synthetic_splits["validation_features"],
        model_path=model_path,
        predictions_path=predictions_path,
    )

    written = pd.read_csv(predictions_path)
    assert len(written) == len(pd.read_csv(synthetic_splits["validation_features"]))
    # The linear SVM has no predict_proba, so the score column is named late_score.
    assert "late_score" in written.columns
    assert "predicted_delivery_risk" in written.columns


@pytest.mark.parametrize("model_name", available_models())
def test_every_registered_model_fits_and_scores(
    model_name, tiny_pipeline, synthetic_frame, synthetic_labels
):
    """Each pipeline in the registry trains on the same frame and scores it."""
    pipeline = tiny_pipeline(model_name)
    features = select_features(synthetic_frame)
    target = to_binary_target(synthetic_labels)

    pipeline.fit(features, target)
    scores = positive_scores(pipeline, features)

    assert scores.shape == (len(features),)
    assert np.isfinite(scores).all()
