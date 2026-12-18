"""Train one named candidate model on the training split and save it.

The three original arguments are unchanged (features path, labels path, model
path) so the existing Makefile target keeps working; every other option is
optional. The pipeline that gets fitted is the model plus its preprocessing
family from ``model_factory``, so the imputer, the encoder and the scaler all
learn from the training split only.

Typical use::

    python -m ecommerce_delivery_risk_prediction.modeling.train \\
        --features-path data/processed/splits/X_train.csv \\
        --labels-path data/processed/splits/y_train.csv \\
        --model-path models/late_delivery_lr.joblib \\
        --model-name logistic_regression \\
        --validation-features-path data/processed/splits/X_validation.csv \\
        --validation-labels-path data/processed/splits/y_validation.csv
"""

from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import pandas as pd
import typer
from sklearn.pipeline import Pipeline

from .evaluate import choose_threshold, compute_metrics, load_features, load_labels
from .model_factory import (
    CATEGORICAL_FEATURES,
    EXCLUDED_FEATURES,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    REDUCED_FEATURE_SET,
    available_models,
    build_model,
    build_preprocessing,
    compute_scale_pos_weight,
    guard_against_test_split,
    positive_scores,
)

app = typer.Typer(
    add_completion=False, help="Train one candidate model and save the fitted pipeline."
)

PIPELINE_SUFFIXES = {".joblib", ".pkl", ".pickle", ".bin"}


def resolve_artifact_path(model_path: Path, model_name: str) -> Path:
    """Return the file the fitted pipeline is written to.

    A path with a known model-file suffix is used as is. A directory path (or a
    path with no suffix) gets ``<model_name>.joblib`` inside it.
    """
    model_path = Path(model_path)
    if model_path.suffix.lower() in PIPELINE_SUFFIXES:
        return model_path
    return model_path / f"{model_name}.joblib"


def build_pipeline(model_name: str, labels: pd.Series) -> Pipeline:
    """Return the unfitted preprocessing-plus-model pipeline for one candidate."""
    params: Dict[str, Any] = {}
    if model_name == "xgboost":
        # The imbalance is corrected with the train-split ratio, never with a
        # constant or a validation-derived number.
        params["scale_pos_weight"] = compute_scale_pos_weight(labels)
    return Pipeline(
        [
            ("preprocess", build_preprocessing(model_name)),
            ("model", build_model(model_name, **params)),
        ]
    )


def library_versions() -> Dict[str, str]:
    """Record the versions the fitted artifact depends on."""
    versions = {
        "python": platform.python_version(),
        "scikit-learn": _version("sklearn"),
        "pandas": _version("pandas"),
        "numpy": _version("numpy"),
    }
    for package, module in (("xgboost", "xgboost"), ("catboost", "catboost")):
        version = _version(module)
        if version:
            versions[package] = version
    return versions


def _version(module_name: str) -> str:
    """Return an installed package's version, or an empty string if absent."""
    try:
        module = __import__(module_name)
    except ImportError:
        return ""
    return str(getattr(module, "__version__", ""))


def train_model(
    model_name: str,
    features_path: Path,
    labels_path: Path,
    model_path: Path,
    validation_features_path: Optional[Path] = None,
    validation_labels_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    echo=typer.echo,
) -> Dict[str, Any]:
    """Fit one named model on the training split, save it, and return its metadata."""
    if model_name not in available_models():
        raise ValueError(
            f"Unknown model {model_name!r}. Available models: {', '.join(available_models())}."
        )
    guard_against_test_split(
        features_path,
        labels_path,
        validation_features_path,
        validation_labels_path,
    )
    if (validation_features_path is None) != (validation_labels_path is None):
        raise ValueError(
            "Pass both --validation-features-path and --validation-labels-path, or neither."
        )

    features = load_features(Path(features_path))
    labels = load_labels(Path(labels_path))
    if len(features) != len(labels):
        raise ValueError(
            f"Training features and labels differ in length: {len(features)} vs {len(labels)}."
        )

    pipeline = build_pipeline(model_name, labels)
    echo(
        f"Training {model_name} on {len(features):,} rows "
        f"({int(labels.sum()):,} late, {labels.mean():.2%}) with {len(REDUCED_FEATURE_SET)} features."
    )
    started = time.perf_counter()
    pipeline.fit(features, labels)
    train_seconds = time.perf_counter() - started

    has_probabilities = hasattr(pipeline, "predict_proba")
    threshold = 0.5 if has_probabilities else 0.0
    threshold_source = "default"
    validation_metrics: Optional[Dict[str, float]] = None

    if validation_features_path is not None and validation_labels_path is not None:
        validation_features = load_features(Path(validation_features_path))
        validation_labels = load_labels(Path(validation_labels_path))
        if len(validation_features) != len(validation_labels):
            raise ValueError(
                f"Validation features and labels differ in length: "
                f"{len(validation_features)} vs {len(validation_labels)}."
            )
        scores = positive_scores(pipeline, validation_features)
        threshold = choose_threshold(validation_labels, scores)
        threshold_source = "validation_f1"
        validation_metrics = compute_metrics(validation_labels, scores, threshold)
        echo(
            f"Validation: AP={validation_metrics['average_precision']:.4f} "
            f"F1={validation_metrics['f1']:.4f} "
            f"precision={validation_metrics['precision']:.4f} "
            f"recall={validation_metrics['recall']:.4f} at threshold {threshold:.4f}"
        )

    artifact_path = resolve_artifact_path(Path(model_path), model_name)
    metadata: Dict[str, Any] = {
        "model_name": model_name,
        "feature_set": "reduced_18",
        "features": list(REDUCED_FEATURE_SET),
        "excluded_features": list(EXCLUDED_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "target": {"positive_label": POSITIVE_LABEL, "negative_label": NEGATIVE_LABEL},
        "threshold": float(threshold),
        "threshold_source": threshold_source,
        "has_probabilities": has_probabilities,
        "score_type": "probability" if has_probabilities else "decision_function",
        "model_params": _jsonable_params(pipeline.named_steps["model"]),
        "train_rows": int(len(features)),
        "train_positive_rate": float(labels.mean()),
        "train_seconds": float(train_seconds),
        "validation_metrics": validation_metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "artifact_path": str(artifact_path),
        "library_versions": library_versions(),
    }

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "metadata": metadata}, artifact_path)
    metadata_path = artifact_path.with_name(f"{artifact_path.stem}_metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"{model_name}_training_summary.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

    echo(f"Saved pipeline to {artifact_path}")
    echo(f"Saved metadata to {metadata_path}")
    echo(f"Training took {train_seconds:.1f}s")
    return metadata


def _jsonable_params(estimator: Any) -> Dict[str, Any]:
    """Return the estimator's constructor parameters as JSON-friendly values."""
    params = estimator.get_params(deep=False)
    clean: Dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            clean[key] = value
        elif isinstance(value, (list, tuple)):
            clean[key] = list(value)
        else:
            clean[key] = repr(value)
    return clean


@app.command()
def main(
    features_path: Path = typer.Option(
        ..., "--features-path", exists=True, dir_okay=False, help="Training features CSV."
    ),
    labels_path: Path = typer.Option(
        ..., "--labels-path", exists=True, dir_okay=False, help="Training labels CSV."
    ),
    model_path: Path = typer.Option(
        ...,
        "--model-path",
        help="Where to save the fitted pipeline: a .joblib file, or a directory.",
    ),
    model_name: str = typer.Option(
        "logistic_regression",
        "--model-name",
        help=f"Model to train. One of: {', '.join(available_models())}.",
    ),
    validation_features_path: Optional[Path] = typer.Option(
        None,
        "--validation-features-path",
        exists=True,
        dir_okay=False,
        help="Optional validation features CSV, used to pick the threshold and report metrics.",
    ),
    validation_labels_path: Optional[Path] = typer.Option(
        None,
        "--validation-labels-path",
        exists=True,
        dir_okay=False,
        help="Optional validation labels CSV.",
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir",
        help="Optional directory for the training summary JSON.",
    ),
) -> None:
    """Train one named model on the training split and save the fitted pipeline."""
    train_model(
        model_name=model_name,
        features_path=features_path,
        labels_path=labels_path,
        model_path=model_path,
        validation_features_path=validation_features_path,
        validation_labels_path=validation_labels_path,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    app()
