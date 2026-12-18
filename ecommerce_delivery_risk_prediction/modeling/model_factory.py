"""Registry of the candidate models and the preprocessing each family needs.

This module is the single place that knows which algorithms are part of the
comparison, which hyperparameters they start from, and how their inputs must be
prepared. ``train.py`` and ``evaluate.py`` build every pipeline from here, so all
candidates see the same 18 features, the same splits and the same preprocessing
rules, and the comparison measures the algorithms rather than the setup.

Registered models: ``logistic_regression``, ``random_forest``, ``xgboost``,
``catboost``, ``linear_svm`` and ``dummy`` (baseline only, never a deployment
candidate).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RANDOM_STATE = 42

POSITIVE_LABEL = "Late"
NEGATIVE_LABEL = "On-time"

# The shared feature set for the first comparison: the 19 engineered columns
# minus the total delivery window, which is excluded because it restates the
# target window at prediction time.
EXCLUDED_FEATURES: Tuple[str, ...] = ("purchase_to_estimated_delivery_days",)

REDUCED_FEATURE_SET: Tuple[str, ...] = (
    "item_count",
    "unique_products",
    "unique_sellers",
    "unique_categories",
    "total_price",
    "total_freight_value",
    "total_product_weight",
    "average_product_weight",
    "total_product_volume",
    "average_product_volume",
    "seller_states",
    "purchase_hour",
    "purchase_day_of_week",
    "purchase_month",
    "purchase_day",
    "approval_delay_minutes",
    "estimated_delivery_days",
    "customer_state",
)

CATEGORICAL_FEATURES: Tuple[str, ...] = ("customer_state",)
NUMERIC_FEATURES: Tuple[str, ...] = tuple(
    feature for feature in REDUCED_FEATURE_SET if feature not in CATEGORICAL_FEATURES
)

# Preprocessing families. The name says what the estimator expects, not which
# algorithm is inside it, so a new candidate only has to pick one of these.
PREPROCESSING_SCALED_ONE_HOT = "scaled_one_hot"
PREPROCESSING_ONE_HOT = "one_hot"
PREPROCESSING_NATIVE_CATEGORICAL = "native_categorical"


@dataclass(frozen=True)
class ModelSpec:
    """One registered candidate: how to build it, its defaults and its preprocessing."""

    name: str
    builder: Callable[..., Any]
    default_params: Mapping[str, Any]
    preprocessing: str
    description: str


def _build_logistic_regression(**params: Any) -> Any:
    """Logistic regression: a linear model that squashes a weighted sum into a probability.

    It is in the comparison as the linear reference. It is cheap, stable and
    readable, and it shows how much accuracy the non-linear models actually add
    over a plain linear boundary on these features.
    """
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(**params)


def _build_random_forest(**params: Any) -> Any:
    """Random forest: many decision trees on bootstrap samples with random feature subsets.

    It is in the comparison as the bagged-trees baseline. It captures non-linear
    interactions, needs no feature scaling, tolerates the mixed numeric and
    categorical columns, and is hard to beat without real tuning.
    """
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(**params)


def _build_xgboost(**params: Any) -> Any:
    """XGBoost: gradient-boosted trees with regularised leaf weights.

    It is in the comparison because boosted trees are the usual strongest
    default on tabular data, and because the imbalance is handled directly with
    ``scale_pos_weight`` instead of resampling.
    """
    from xgboost import XGBClassifier

    return XGBClassifier(**params)


def _build_catboost(**params: Any) -> Any:
    """CatBoost: gradient boosting that treats categorical columns natively.

    It is in the comparison because ``customer_state`` is categorical. CatBoost
    learns ordered target statistics for it instead of expanding it into
    one-hot columns, and it applies class weights through
    ``auto_class_weights``.
    """
    from catboost import CatBoostClassifier

    return CatBoostClassifier(**params)


def _build_linear_svm(**params: Any) -> Any:
    """Linear SVM: the maximum-margin separating hyperplane.

    It is in the comparison as a second linear model, to see whether the margin
    objective beats the logistic loss on the same features. It has no
    ``predict_proba``; scores come from ``decision_function``, so its threshold
    is on a score scale rather than a probability scale.
    """
    from sklearn.svm import LinearSVC

    return LinearSVC(**params)


def _build_dummy(**params: Any) -> Any:
    """Dummy classifier: predicts from the class prior and ignores the features.

    It is the baseline only, never a deployment candidate. It fixes the floor
    the real models have to clear: with about 6.4% late orders, its Average
    Precision equals the late rate and its ROC-AUC is 0.5.
    """
    from sklearn.dummy import DummyClassifier

    return DummyClassifier(**params)


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    spec.name: spec
    for spec in (
        ModelSpec(
            name="logistic_regression",
            builder=_build_logistic_regression,
            default_params={
                "solver": "lbfgs",
                "max_iter": 2000,
                "class_weight": "balanced",
                "random_state": RANDOM_STATE,
            },
            preprocessing=PREPROCESSING_SCALED_ONE_HOT,
            description="Linear model; the reference every non-linear model has to beat.",
        ),
        ModelSpec(
            name="random_forest",
            builder=_build_random_forest,
            default_params={
                "n_estimators": 400,
                "class_weight": "balanced",
                "random_state": RANDOM_STATE,
                "n_jobs": -1,
            },
            preprocessing=PREPROCESSING_ONE_HOT,
            description="Bagged decision trees; non-linear baseline with no scaling.",
        ),
        ModelSpec(
            name="xgboost",
            builder=_build_xgboost,
            default_params={
                "n_estimators": 400,
                "learning_rate": 0.05,
                "max_depth": 6,
                "min_child_weight": 1,
                "subsample": 0.9,
                "colsample_bytree": 0.8,
                # Replaced by the train-split negative/positive ratio in
                # ``train.py`` and ``evaluate.py``; the value here is only a
                # placeholder so the factory works on its own.
                "scale_pos_weight": 1.0,
                "eval_metric": "aucpr",
                "tree_method": "hist",
                "random_state": RANDOM_STATE,
                "n_jobs": -1,
            },
            preprocessing=PREPROCESSING_ONE_HOT,
            description="Gradient-boosted trees; the reference of the boosting family.",
        ),
        ModelSpec(
            name="catboost",
            builder=_build_catboost,
            default_params={
                "iterations": 500,
                "learning_rate": 0.05,
                "depth": 6,
                "l2_leaf_reg": 3.0,
                "auto_class_weights": "Balanced",
                "eval_metric": "PRAUC",
                "random_seed": RANDOM_STATE,
                "verbose": False,
                "thread_count": -1,
                "allow_writing_files": False,
            },
            preprocessing=PREPROCESSING_NATIVE_CATEGORICAL,
            description="Gradient boosting with native categorical handling for customer_state.",
        ),
        ModelSpec(
            name="linear_svm",
            builder=_build_linear_svm,
            default_params={
                "C": 1.0,
                "class_weight": "balanced",
                "max_iter": 5000,
                "tol": 1e-4,
                "dual": "auto",
                "random_state": RANDOM_STATE,
            },
            preprocessing=PREPROCESSING_SCALED_ONE_HOT,
            description="Maximum-margin linear classifier; scores from decision_function.",
        ),
        ModelSpec(
            name="dummy",
            builder=_build_dummy,
            default_params={"strategy": "prior", "random_state": RANDOM_STATE},
            preprocessing=PREPROCESSING_ONE_HOT,
            description="Class-prior baseline only; not a deployment candidate.",
        ),
    )
}


def available_models() -> Tuple[str, ...]:
    """Return the registered model names in comparison order."""
    return tuple(MODEL_REGISTRY)


def get_spec(name: str) -> ModelSpec:
    """Return the registry entry for ``name``, or raise a readable error."""
    try:
        return MODEL_REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"Unknown model {name!r}. Available models: {', '.join(available_models())}."
        ) from None


def build_model(name: str, **params: Any) -> Any:
    """Return an unfitted estimator for a registered model name.

    Registered defaults are used for every hyperparameter that ``params`` does
    not override. CatBoost also receives ``cat_features`` pointing at the
    categorical column, because the preprocessing pipeline hands it that column
    as strings rather than one-hot encoded.
    """
    spec = get_spec(name)
    merged: Dict[str, Any] = dict(spec.default_params)
    merged.update(params)
    if name == "catboost" and "cat_features" not in merged:
        merged["cat_features"] = list(CATEGORICAL_FEATURES)
    return spec.builder(**merged)


def model_descriptions() -> Dict[str, str]:
    """Return each registered model's one-line description, for reports."""
    return {name: spec.description for name, spec in MODEL_REGISTRY.items()}


def _one_hot_columns(
    numeric_features: Sequence[str], categorical_features: Sequence[str]
) -> ColumnTransformer:
    """Impute both column groups and one-hot encode the categorical ones."""
    numeric_steps = Pipeline([("impute", SimpleImputer(strategy="median"))])
    categorical_steps = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_steps, list(numeric_features)),
            ("categorical", categorical_steps, list(categorical_features)),
        ],
        verbose_feature_names_out=False,
    )


def _cast_categoricals_to_object(frame: pd.DataFrame) -> pd.DataFrame:
    """Return ``frame`` with its categorical columns cast to ``object``.

    pandas 3 defaults string columns to ``StringDtype``, but CatBoost addresses
    ``customer_state`` as a categorical feature and has always been handed
    ``object``. Casting explicitly keeps that contract stable instead of letting
    it drift with a pandas upgrade.
    """
    return frame.astype(
        {name: object for name in CATEGORICAL_FEATURES if name in frame.columns}
    )


def build_preprocessing(
    model_name: str,
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
) -> Any:
    """Return the unfitted preprocessing transformer for a model's family.

    * ``scaled_one_hot`` (logistic regression, linear SVM): median/most-frequent
      imputation, one-hot encoding of the categorical columns, then
      ``StandardScaler`` over everything.
    * ``one_hot`` (random forest, XGBoost, dummy): the same imputation and
      one-hot encoding without scaling, since trees do not need it.
    * ``native_categorical`` (CatBoost): imputation only; ``customer_state`` is
      passed through as strings and declared as a categorical feature, so
      CatBoost builds its own target statistics instead of one-hot columns.

    The transformer is unfitted on purpose: the caller fits it on the training
    split only, inside the model pipeline.
    """
    spec = get_spec(model_name)
    numeric = list(numeric_features)
    categorical = list(categorical_features)

    if spec.preprocessing == PREPROCESSING_NATIVE_CATEGORICAL:
        columns = ColumnTransformer(
            [
                ("numeric", Pipeline([("impute", SimpleImputer(strategy="median"))]), numeric),
                (
                    "categorical",
                    Pipeline([("impute", SimpleImputer(strategy="most_frequent"))]),
                    categorical,
                ),
            ],
            verbose_feature_names_out=False,
        )
        # Keep column names and dtypes so CatBoost can address the categorical
        # column by name.
        columns.set_output(transform="pandas")
        return Pipeline(
            [
                ("columns", columns),
                ("cast", FunctionTransformer(_cast_categoricals_to_object)),
            ]
        )

    columns = _one_hot_columns(numeric, categorical)
    if spec.preprocessing == PREPROCESSING_SCALED_ONE_HOT:
        return Pipeline([("columns", columns), ("scale", StandardScaler())])
    return columns


def select_features(
    frame: pd.DataFrame, features: Sequence[str] = REDUCED_FEATURE_SET
) -> pd.DataFrame:
    """Return only the shared feature set, in a fixed order.

    Columns outside the set, including ``EXCLUDED_FEATURES``, are dropped.
    Raises a ``ValueError`` naming every missing column.
    """
    missing = [column for column in features if column not in frame.columns]
    if missing:
        raise ValueError(
            f"Missing required feature column(s): {', '.join(missing)}. "
            f"Expected the {len(features)}-feature reduced set."
        )
    return frame.loc[:, list(features)].copy()


def to_binary_target(labels: pd.Series | pd.DataFrame) -> pd.Series:
    """Convert the ``On-time``/``Late`` label column into 1 for Late and 0 otherwise."""
    series = labels.iloc[:, 0] if isinstance(labels, pd.DataFrame) else labels
    series = series.astype("string").str.strip()
    if series.isna().any():
        raise ValueError("The label column contains missing values.")
    unknown = sorted(set(series.unique()) - {POSITIVE_LABEL, NEGATIVE_LABEL})
    if unknown:
        raise ValueError(
            f"Unexpected label value(s): {', '.join(unknown)}. "
            f"Expected {POSITIVE_LABEL!r} or {NEGATIVE_LABEL!r}."
        )
    return (series == POSITIVE_LABEL).astype(int).rename("late")


def compute_scale_pos_weight(labels: pd.Series) -> float:
    """Return the negative/positive ratio of a binary label vector.

    This is the ``scale_pos_weight`` XGBoost needs, computed from the training
    split only.
    """
    target = pd.Series(labels)
    positives = int((target == 1).sum())
    negatives = int((target == 0).sum())
    if positives == 0:
        raise ValueError("Cannot compute scale_pos_weight: no positive (Late) labels.")
    return negatives / positives


def positive_scores(fitted: Any, features: pd.DataFrame) -> np.ndarray:
    """Return one score per row for the positive (Late) class.

    Uses ``predict_proba`` when the estimator has it and ``decision_function``
    otherwise (the linear SVM). Both are monotone in the late risk, so
    Average Precision, ROC-AUC and the threshold search work the same way.
    """
    if hasattr(fitted, "predict_proba"):
        probabilities = np.asarray(fitted.predict_proba(features))
        classes = list(getattr(fitted, "classes_", [0, 1]))
        index = classes.index(1) if 1 in classes else probabilities.shape[1] - 1
        return probabilities[:, index]
    if hasattr(fitted, "decision_function"):
        return np.asarray(fitted.decision_function(features)).ravel()
    raise TypeError(
        f"{type(fitted).__name__} provides neither predict_proba nor decision_function."
    )


def guard_against_test_split(*paths: Any) -> None:
    """Refuse to touch the held-out test split.

    Every path that reaches training, comparison or prediction is checked by
    file name. A path whose stem mentions ``test`` (for example
    ``X_test.csv``) raises instead of being read, so the test split cannot leak
    into model selection by accident.
    """
    offenders = [
        str(path)
        for path in paths
        if path is not None and "test" in Path(str(path)).stem.lower()
    ]
    if offenders:
        raise ValueError(
            "Refusing to read the held-out test split: "
            + ", ".join(offenders)
            + ". Use the training and validation splits only."
        )
