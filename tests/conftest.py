"""Shared fixtures: small synthetic order data that mimics the real feature table.

The synthetic frame has the same 18 features as the project's reduced set, plus
the excluded delivery-window column and a few missing values, so the tests
exercise the real column handling without touching the project's data files.
Nothing here reads ``data/processed/splits``, and no fixture path contains
"test" in its file name.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ecommerce_delivery_risk_prediction.modeling.model_factory import (  # noqa: E402
    REDUCED_FEATURE_SET,
    build_model,
    build_preprocessing,
)

STATES = ["SP", "RJ", "MG", "RS", "BA", "PR", "CE", "PE"]

# Deliberately small hyperparameters so the tests run in seconds.
SMALL_PARAMS = {
    "logistic_regression": {"max_iter": 200},
    "random_forest": {"n_estimators": 10, "n_jobs": 1},
    "xgboost": {"n_estimators": 10, "n_jobs": 1},
    "catboost": {"iterations": 10, "thread_count": 1},
    "linear_svm": {"max_iter": 1000},
    "dummy": {},
}


def make_synthetic_frame(rows: int = 240, seed: int = 7) -> pd.DataFrame:
    """Build a synthetic features frame with the real column names and dtypes."""
    rng = np.random.default_rng(seed)
    estimated_days = rng.integers(3, 30, rows).astype(float)
    frame = pd.DataFrame(
        {
            "item_count": rng.integers(1, 5, rows).astype(float),
            "unique_products": rng.integers(1, 4, rows).astype(float),
            "unique_sellers": rng.integers(1, 3, rows).astype(float),
            "unique_categories": rng.integers(1, 3, rows).astype(float),
            "total_price": rng.lognormal(4.0, 0.6, rows).round(2),
            "total_freight_value": rng.lognormal(2.5, 0.5, rows).round(2),
            "total_product_weight": rng.lognormal(6.0, 0.8, rows).round(1),
            "average_product_weight": rng.lognormal(5.5, 0.7, rows).round(1),
            "total_product_volume": rng.lognormal(7.0, 0.9, rows).round(1),
            "average_product_volume": rng.lognormal(6.5, 0.8, rows).round(1),
            "seller_states": rng.integers(1, 4, rows).astype(float),
            "purchase_hour": rng.integers(0, 24, rows),
            "purchase_day_of_week": rng.integers(0, 7, rows),
            "purchase_month": rng.integers(1, 13, rows),
            "purchase_day": rng.integers(1, 29, rows),
            "approval_delay_minutes": rng.gamma(2.0, 60.0, rows).round(1),
            "estimated_delivery_days": estimated_days,
            "purchase_to_estimated_delivery_days": estimated_days
            + rng.gamma(2.0, 60.0, rows) / 1440,
            "customer_state": rng.choice(STATES, rows),
        }
    )
    # A few missing values, like the real table.
    for column in ("total_product_weight", "approval_delay_minutes", "estimated_delivery_days"):
        frame.loc[frame.sample(3, random_state=seed).index, column] = np.nan
    return frame


def make_synthetic_labels(frame: pd.DataFrame, seed: int = 11) -> pd.Series:
    """Build a Late/On-time label with a real signal and both classes present."""
    rng = np.random.default_rng(seed)
    window = frame["estimated_delivery_days"].fillna(frame["estimated_delivery_days"].median())
    risk = 1.0 / (1.0 + np.exp(-(window - 22.0) / 4.0))
    late = rng.random(len(frame)) < risk
    return pd.Series(np.where(late, "Late", "On-time"), name="delivery_risk")


@pytest.fixture
def synthetic_frame() -> pd.DataFrame:
    """A synthetic features frame with the real column names."""
    return make_synthetic_frame()


@pytest.fixture
def synthetic_labels(synthetic_frame: pd.DataFrame) -> pd.Series:
    """A synthetic label column aligned with ``synthetic_frame``."""
    return make_synthetic_labels(synthetic_frame)


@pytest.fixture
def synthetic_splits(tmp_path: Path) -> dict:
    """Write synthetic train and validation splits to CSV and return their paths."""
    frame = make_synthetic_frame(rows=300, seed=3)
    labels = make_synthetic_labels(frame, seed=5)
    split_point = 200

    train_features = tmp_path / "train_features.csv"
    train_labels = tmp_path / "train_labels.csv"
    validation_features = tmp_path / "validation_features.csv"
    validation_labels = tmp_path / "validation_labels.csv"

    frame.iloc[:split_point].to_csv(train_features, index=False)
    labels.iloc[:split_point].to_frame().to_csv(train_labels, index=False)
    frame.iloc[split_point:].to_csv(validation_features, index=False)
    labels.iloc[split_point:].to_frame().to_csv(validation_labels, index=False)

    return {
        "train_features": train_features,
        "train_labels": train_labels,
        "validation_features": validation_features,
        "validation_labels": validation_labels,
    }


@pytest.fixture
def tiny_pipeline():
    """Return a factory that builds a fast pipeline for any registered model."""

    def _make(model_name: str, **overrides):
        params = dict(SMALL_PARAMS[model_name])
        params.update(overrides)
        return Pipeline(
            [
                ("preprocess", build_preprocessing(model_name)),
                ("model", build_model(model_name, **params)),
            ]
        )

    return _make


@pytest.fixture
def reduced_features():
    """The project's 18-feature reduced set."""
    return REDUCED_FEATURE_SET
