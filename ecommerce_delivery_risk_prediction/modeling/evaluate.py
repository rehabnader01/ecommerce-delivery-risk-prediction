"""Compare the registered models on the validation split.

Every candidate is fitted on the training split only and scored on the
validation split only. The comparison reports Average Precision (PR-AUC) first,
because the late class is small and accuracy would flatter a model that never
flags anything, and then precision, recall, F1 and ROC-AUC at the threshold that
maximises F1 on the validation split, plus training and prediction time.

Run it as a module::

    python -m ecommerce_delivery_risk_prediction.modeling.evaluate \\
        --train-features-path data/processed/splits/X_train.csv \\
        --train-labels-path data/processed/splits/y_train.csv \\
        --validation-features-path data/processed/splits/X_validation.csv \\
        --validation-labels-path data/processed/splits/y_validation.csv
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import typer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .model_factory import (
    REDUCED_FEATURE_SET,
    available_models,
    build_model,
    build_preprocessing,
    compute_scale_pos_weight,
    guard_against_test_split,
    model_descriptions,
    positive_scores,
    select_features,
    to_binary_target,
)

app = typer.Typer(
    add_completion=False, help="Compare the candidate models on the validation split."
)

COMPARISON_COLUMNS: Sequence[str] = (
    "model",
    "average_precision",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "threshold",
    "predicted_positive_rate",
    "train_seconds",
    "predict_seconds",
)


def load_features(path: Path) -> pd.DataFrame:
    """Read a features CSV and keep only the shared feature set."""
    return select_features(pd.read_csv(path))


def load_labels(path: Path) -> pd.Series:
    """Read a labels CSV and convert it to 1 for Late, 0 for On-time."""
    return to_binary_target(pd.read_csv(path))


def choose_threshold(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """Return the threshold with the highest F1 on these scores.

    ``precision_recall_curve`` sweeps every distinct score value, so the result
    is the best F1 reachable by this ranking. Constant scores (the dummy
    baseline) have no meaningful split point, so 0.5 is returned.
    """
    labels = np.asarray(y_true).astype(int)
    values = np.asarray(scores, dtype=float)
    if np.unique(values).size < 2:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(labels, values)
    if thresholds.size == 0:
        return 0.5
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    best_index = int(np.argmax(f1[: thresholds.size]))
    return float(thresholds[best_index])


def compute_metrics(
    y_true: Sequence[int], scores: Sequence[float], threshold: float
) -> Dict[str, float]:
    """Score one model's rankings and the predictions at ``threshold``."""
    labels = np.asarray(y_true).astype(int)
    values = np.asarray(scores, dtype=float)
    predicted = (values >= threshold).astype(int)

    roc_auc = float("nan")
    if np.unique(labels).size > 1:
        roc_auc = float(roc_auc_score(labels, values))

    return {
        "average_precision": float(average_precision_score(labels, values)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "roc_auc": roc_auc,
        "threshold": float(threshold),
        "predicted_positive_rate": float(predicted.mean()),
        "actual_positive_rate": float(labels.mean()),
        "n_rows": int(labels.size),
        "n_positives": int(labels.sum()),
    }


def fit_candidate(
    model_name: str, features: pd.DataFrame, labels: pd.Series
) -> tuple:
    """Fit one candidate pipeline on the training split and return it with timings."""
    params = {}
    if model_name == "xgboost":
        params["scale_pos_weight"] = compute_scale_pos_weight(labels)
    pipeline = Pipeline(
        [
            ("preprocess", build_preprocessing(model_name)),
            ("model", build_model(model_name, **params)),
        ]
    )
    started = time.perf_counter()
    pipeline.fit(features, labels)
    train_seconds = time.perf_counter() - started
    return pipeline, train_seconds


def run_comparison(
    train_features_path: Path,
    train_labels_path: Path,
    validation_features_path: Path,
    validation_labels_path: Path,
    models: Optional[Sequence[str]] = None,
    output_dir: Optional[Path] = None,
    echo=typer.echo,
) -> pd.DataFrame:
    """Fit every candidate on train, score it on validation, and return the table."""
    guard_against_test_split(
        train_features_path,
        train_labels_path,
        validation_features_path,
        validation_labels_path,
    )

    train_features = load_features(Path(train_features_path))
    train_labels = load_labels(Path(train_labels_path))
    validation_features = load_features(Path(validation_features_path))
    validation_labels = load_labels(Path(validation_labels_path))

    if len(train_features) != len(train_labels):
        raise ValueError(
            f"Training features and labels differ in length: "
            f"{len(train_features)} vs {len(train_labels)}."
        )
    if len(validation_features) != len(validation_labels):
        raise ValueError(
            f"Validation features and labels differ in length: "
            f"{len(validation_features)} vs {len(validation_labels)}."
        )

    names = list(models) if models else list(available_models())
    echo(
        f"Comparing {len(names)} models on {len(train_features):,} training rows "
        f"and {len(validation_features):,} validation rows "
        f"({len(REDUCED_FEATURE_SET)} features)."
    )

    rows: List[Dict[str, float]] = []
    for name in names:
        pipeline, train_seconds = fit_candidate(name, train_features, train_labels)
        started = time.perf_counter()
        scores = positive_scores(pipeline, validation_features)
        predict_seconds = time.perf_counter() - started

        threshold = choose_threshold(validation_labels, scores)
        metrics = compute_metrics(validation_labels, scores, threshold)
        row = {
            "model": name,
            "average_precision": metrics["average_precision"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "roc_auc": metrics["roc_auc"],
            "threshold": metrics["threshold"],
            "predicted_positive_rate": metrics["predicted_positive_rate"],
            "train_seconds": train_seconds,
            "predict_seconds": predict_seconds,
        }
        rows.append(row)
        echo(
            f"  {name:<20} AP={row['average_precision']:.4f}  F1={row['f1']:.4f}  "
            f"train={train_seconds:.1f}s"
        )

    table = (
        pd.DataFrame(rows, columns=list(COMPARISON_COLUMNS))
        .sort_values("average_precision", ascending=False)
        .reset_index(drop=True)
    )

    if output_dir is not None:
        write_comparison(table, Path(output_dir), echo=echo)

    return table


def write_comparison(table: pd.DataFrame, output_dir: Path, echo=typer.echo) -> None:
    """Write the comparison as CSV and as a readable Markdown report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / "model_comparison.csv", index=False)
    (output_dir / "model_comparison.md").write_text(
        render_markdown(table), encoding="utf-8"
    )
    echo(f"Wrote {output_dir / 'model_comparison.csv'} and {output_dir / 'model_comparison.md'}")


def render_markdown(table: pd.DataFrame) -> str:
    """Render the comparison table and the model notes as Markdown."""
    descriptions = model_descriptions()
    lines = [
        "# Model comparison",
        "",
        "Fitted on the training split only, scored on the validation split only.",
        "The threshold for each model is the one that maximises F1 on validation.",
        "Average Precision (PR-AUC) is the primary metric; accuracy is not reported",
        "because the late class is a small minority.",
        "",
        "| Model | Average Precision | Precision | Recall | F1 | ROC-AUC | Threshold | Train (s) | Predict (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in table.itertuples(index=False):
        lines.append(
            f"| {row.model} | {row.average_precision:.4f} | {row.precision:.4f} | "
            f"{row.recall:.4f} | {row.f1:.4f} | {row.roc_auc:.4f} | "
            f"{row.threshold:.4f} | {row.train_seconds:.1f} | {row.predict_seconds:.2f} |"
        )
    lines += ["", "## What each model is doing here", ""]
    for row in table.itertuples(index=False):
        lines.append(f"- **{row.model}**: {descriptions.get(row.model, '')}")
    lines += [
        "",
        "Notes:",
        "",
        "- `linear_svm` has no `predict_proba`; its scores are `decision_function`",
        "  values, so its threshold is on the score scale, not a probability scale.",
        "- `dummy` predicts a constant class prior, so at any threshold it either",
        "  flags every order or none. Its Average Precision equals the late rate.",
        "",
    ]
    return "\n".join(lines)


@app.command()
def main(
    train_features_path: Path = typer.Option(
        ..., "--train-features-path", exists=True, dir_okay=False, help="Training features CSV."
    ),
    train_labels_path: Path = typer.Option(
        ..., "--train-labels-path", exists=True, dir_okay=False, help="Training labels CSV."
    ),
    validation_features_path: Path = typer.Option(
        ...,
        "--validation-features-path",
        exists=True,
        dir_okay=False,
        help="Validation features CSV.",
    ),
    validation_labels_path: Path = typer.Option(
        ...,
        "--validation-labels-path",
        exists=True,
        dir_okay=False,
        help="Validation labels CSV.",
    ),
    output_dir: Path = typer.Option(
        Path("reports/model-comparison"),
        "--output-dir",
        help="Directory for model_comparison.csv and model_comparison.md.",
    ),
    models: Optional[str] = typer.Option(
        None,
        "--models",
        help=(
            "Comma-separated subset of models to compare, for example "
            "--models logistic_regression,dummy. "
            f"Default: all of {', '.join(available_models())}."
        ),
    ),
) -> None:
    """Run the full model comparison and write the results."""
    table = run_comparison(
        train_features_path=train_features_path,
        train_labels_path=train_labels_path,
        validation_features_path=validation_features_path,
        validation_labels_path=validation_labels_path,
        models=[name.strip() for name in models.split(",") if name.strip()]
        if models
        else None,
        output_dir=output_dir,
    )
    typer.echo("")
    typer.echo(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    app()
