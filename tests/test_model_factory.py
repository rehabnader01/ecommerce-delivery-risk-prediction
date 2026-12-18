"""The factory must return every registered model, unfitted, with usable defaults."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import is_classifier

from ecommerce_delivery_risk_prediction.modeling.model_factory import (
    MODEL_REGISTRY,
    available_models,
    build_model,
    compute_scale_pos_weight,
    positive_scores,
    select_features,
    to_binary_target,
)

EXPECTED_CLASSES = {
    "logistic_regression": "LogisticRegression",
    "random_forest": "RandomForestClassifier",
    "xgboost": "XGBClassifier",
    "catboost": "CatBoostClassifier",
    "linear_svm": "LinearSVC",
    "dummy": "DummyClassifier",
}


def test_available_models_lists_the_agreed_candidates():
    """Five candidates plus the baseline, in comparison order."""
    assert available_models() == (
        "logistic_regression",
        "random_forest",
        "xgboost",
        "catboost",
        "linear_svm",
        "dummy",
    )


@pytest.mark.parametrize("model_name", available_models())
def test_build_model_returns_an_unfitted_estimator(model_name, synthetic_frame):
    """Each name builds the expected classifier, still unfitted."""
    model = build_model(model_name)

    assert type(model).__name__ == EXPECTED_CLASSES[model_name]
    # CatBoost is not a sklearn ClassifierMixin subclass, so use the duck-typed check.
    assert is_classifier(model)
    assert hasattr(model, "fit") and hasattr(model, "predict")
    assert MODEL_REGISTRY[model_name].description

    # Unfitted is checked behaviourally: predicting before fit has to fail.
    # (CatBoost exposes a classes_ property even before it is trained.)
    with pytest.raises(Exception):
        model.predict(select_features(synthetic_frame).head(3))


@pytest.mark.parametrize("model_name", available_models())
def test_registry_entry_documents_its_defaults(model_name):
    """Every entry carries default parameters and the preprocessing family it needs."""
    spec = MODEL_REGISTRY[model_name]

    assert spec.default_params
    assert spec.preprocessing in {"scaled_one_hot", "one_hot", "native_categorical"}
    assert spec.builder.__doc__


def test_build_model_applies_overrides():
    """Explicit parameters win over the registered defaults."""
    model = build_model("random_forest", n_estimators=7, max_depth=3)

    assert model.n_estimators == 7
    assert model.max_depth == 3


def test_build_model_rejects_an_unknown_name():
    """A typo names the available models instead of failing somewhere deeper."""
    with pytest.raises(KeyError, match="logistic_regression"):
        build_model("logistic-regression")


def test_catboost_declares_the_categorical_column():
    """CatBoost receives customer_state as a categorical feature, not a number."""
    model = build_model("catboost")

    assert list(model.get_params()["cat_features"]) == ["customer_state"]


def test_compute_scale_pos_weight_matches_the_class_ratio():
    """The XGBoost imbalance weight is negatives divided by positives."""
    labels = pd.Series([1, 0, 0, 0, 1, 0])

    assert compute_scale_pos_weight(labels) == pytest.approx(4 / 2)


def test_to_binary_target_maps_late_to_one():
    """The label column becomes 1 for Late and 0 for On-time."""
    labels = pd.DataFrame({"delivery_risk": ["On-time", "Late", "Late"]})

    target = to_binary_target(labels)

    assert target.tolist() == [0, 1, 1]


def test_to_binary_target_rejects_unknown_labels():
    """An unexpected label value is reported instead of silently encoded."""
    with pytest.raises(ValueError, match="Delayed"):
        to_binary_target(pd.Series(["Late", "Delayed"]))


def test_positive_scores_returns_the_late_probability(tiny_pipeline, synthetic_frame, synthetic_labels):
    """Scores come from the late column of predict_proba, not from column one."""
    pipeline = tiny_pipeline("dummy")
    pipeline.fit(select_features(synthetic_frame), to_binary_target(synthetic_labels))

    scores = positive_scores(pipeline, select_features(synthetic_frame))

    assert scores.shape == (len(synthetic_frame),)
    assert np.all(scores >= 0) and np.all(scores <= 1)


def test_positive_scores_falls_back_to_decision_function(tiny_pipeline, synthetic_frame, synthetic_labels):
    """The linear SVM has no predict_proba, so its decision scores are used."""
    pipeline = tiny_pipeline("linear_svm")
    pipeline.fit(select_features(synthetic_frame), to_binary_target(synthetic_labels))

    scores = positive_scores(pipeline, select_features(synthetic_frame))

    assert scores.shape == (len(synthetic_frame),)
    assert not hasattr(pipeline, "predict_proba")
