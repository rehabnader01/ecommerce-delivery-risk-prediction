"""The preprocessing pipeline must fit on train and transform cleanly."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ecommerce_delivery_risk_prediction.modeling.model_factory import (
    CATEGORICAL_FEATURES,
    EXCLUDED_FEATURES,
    NUMERIC_FEATURES,
    PREPROCESSING_NATIVE_CATEGORICAL,
    available_models,
    build_preprocessing,
    get_spec,
    select_features,
)


@pytest.mark.parametrize("model_name", available_models())
def test_preprocessing_fits_and_transforms_without_missing_values(model_name, synthetic_frame):
    """Every family fits on train and produces a complete, same-length matrix."""
    transformer = build_preprocessing(model_name)
    features = select_features(synthetic_frame)
    transformer.fit(features)
    transformed = transformer.transform(features)

    assert len(transformed) == len(features)
    if isinstance(transformed, pd.DataFrame):
        assert not transformed.isna().any().any()
    else:
        assert not np.isnan(np.asarray(transformed, dtype=float)).any()


@pytest.mark.parametrize(
    "model_name",
    [
        name
        for name in available_models()
        if get_spec(name).preprocessing != PREPROCESSING_NATIVE_CATEGORICAL
    ],
)
def test_one_hot_families_ignore_unseen_categories(model_name, synthetic_frame):
    """An unseen state at transform time is ignored instead of crashing."""
    transformer = build_preprocessing(model_name)
    features = select_features(synthetic_frame)
    transformer.fit(features)

    unseen = features.copy()
    unseen["customer_state"] = "ZZ"
    transformed = transformer.transform(unseen)

    assert np.asarray(transformed, dtype=float).shape[0] == len(unseen)


def test_scaled_family_standardises_the_transformed_columns(synthetic_frame):
    """The logistic-regression and SVM family ends with a fitted StandardScaler."""
    transformer = build_preprocessing("logistic_regression")
    features = select_features(synthetic_frame)
    transformed = np.asarray(transformer.fit_transform(features), dtype=float)

    assert np.allclose(transformed.mean(axis=0), 0.0, atol=1e-8)


def test_native_categorical_family_keeps_the_state_column_as_strings(synthetic_frame):
    """CatBoost's preprocessing passes customer_state through instead of one-hot encoding it."""
    transformer = build_preprocessing("catboost")
    features = select_features(synthetic_frame)
    transformed = transformer.fit_transform(features)

    assert isinstance(transformed, pd.DataFrame)
    assert list(transformed.columns) == list(NUMERIC_FEATURES) + list(CATEGORICAL_FEATURES)
    assert transformed["customer_state"].dtype == object
    assert not transformed.isna().any().any()


def test_one_hot_family_expands_the_categorical_column(synthetic_frame):
    """The one-hot families produce more columns than the input features."""
    transformer = build_preprocessing("random_forest")
    features = select_features(synthetic_frame)
    transformed = transformer.fit_transform(features)

    assert transformed.shape[1] > len(features.columns)


def test_select_features_drops_the_excluded_window_column(synthetic_frame):
    """The excluded delivery-window column never reaches a model."""
    selected = select_features(synthetic_frame)

    assert len(selected.columns) == 18
    for column in EXCLUDED_FEATURES:
        assert column not in selected.columns


def test_select_features_names_missing_columns(synthetic_frame):
    """A missing feature is reported by name."""
    broken = synthetic_frame.drop(columns=["total_price"])

    with pytest.raises(ValueError, match="total_price"):
        select_features(broken)
