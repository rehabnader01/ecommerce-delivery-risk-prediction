"""Load a saved pipeline and score new orders.

The input columns are checked against the feature list stored with the model, so
a column that went missing or a stray column that arrived is reported by name
before any prediction is written. The output carries one risk score per order
and the label implied by the threshold saved at training time.

Typical use::

    python -m ecommerce_delivery_risk_prediction.modeling.predict \\
        --features-path data/processed/splits/X_validation.csv \\
        --model-path models/late_delivery_lr.joblib \\
        --predictions-path reports/validation_predictions.csv
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import json

import joblib
import numpy as np
import pandas as pd
import typer

from .model_factory import (
    EXCLUDED_FEATURES,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    REDUCED_FEATURE_SET,
    guard_against_test_split,
    positive_scores,
)

app = typer.Typer(add_completion=False, help="Score orders with a saved pipeline.")

PROBABILITY_COLUMN = "late_probability"
SCORE_COLUMN = "late_score"
LABEL_COLUMN = "predicted_delivery_risk"


# The metadata file may spell the decision threshold any of these ways. The
# order matches app.py so the CLI and the API cannot disagree about which key
# wins when more than one is present.
THRESHOLD_KEYS = ("threshold", "decision_threshold", "optimal_threshold", "best_threshold")


def _decision_threshold(metadata: Dict[str, Any]) -> float:
    """Return the saved decision threshold, falling back to 0.5."""
    for key in THRESHOLD_KEYS:
        if key in metadata:
            return float(metadata[key])
    return 0.5


def load_artifact(model_path: Path) -> Tuple[Any, Dict[str, Any]]:
    """Return the fitted pipeline and its metadata from a saved artifact.

    Accepts the dict written by ``train.py`` (``{"pipeline": ..., "metadata": ...}``),
    and a bare pickled pipeline, in which case ``model_metadata.json`` beside it is
    read when present. With neither, the default feature set and a 0.5 threshold
    are assumed.
    """
    model_path = Path(model_path)
    artifact = joblib.load(model_path)

    if isinstance(artifact, dict) and "pipeline" in artifact:
        return artifact["pipeline"], dict(artifact.get("metadata") or {})

    metadata_path = model_path.with_name("model_metadata.json")
    if metadata_path.exists():
        with metadata_path.open(encoding="utf-8") as handle:
            return artifact, json.load(handle)

    return artifact, {}


def validate_columns(
    frame: pd.DataFrame,
    expected: Sequence[str],
    ignored: Sequence[str] = (),
) -> List[str]:
    """Check the input columns against the model's feature list.

    Raises a ``ValueError`` naming every missing column and every unexpected
    column. Columns in ``ignored`` (the excluded engineered features) are
    allowed and reported as dropped.
    """
    present = list(frame.columns)
    missing = [column for column in expected if column not in present]
    allowed = set(expected) | set(ignored)
    unexpected = [column for column in present if column not in allowed]
    problems = []
    if missing:
        problems.append(f"missing column(s): {', '.join(missing)}")
    if unexpected:
        problems.append(f"unexpected column(s): {', '.join(unexpected)}")
    if problems:
        raise ValueError(
            "Input features do not match the saved model "
            f"({len(expected)} expected columns). Found " + " and ".join(problems) + "."
        )
    return [column for column in present if column in set(ignored)]


def predict_frame(
    pipeline: Any,
    metadata: Dict[str, Any],
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Score a features frame and return predictions with a risk score column."""
    expected = list(metadata.get("features") or REDUCED_FEATURE_SET)
    ignored = list(metadata.get("excluded_features") or EXCLUDED_FEATURES)
    dropped = validate_columns(frame, expected, ignored)

    threshold = _decision_threshold(metadata)
    scores = positive_scores(pipeline, frame.loc[:, expected])
    has_probabilities = hasattr(pipeline, "predict_proba")

    predictions = pd.DataFrame(
        {
            "row_number": np.arange(len(frame)),
            PROBABILITY_COLUMN if has_probabilities else SCORE_COLUMN: scores,
            LABEL_COLUMN: np.where(scores >= threshold, POSITIVE_LABEL, NEGATIVE_LABEL),
            "threshold": threshold,
        }
    )
    if dropped:
        typer.echo(f"Ignored excluded column(s): {', '.join(dropped)}")
    return predictions


@app.command()
def main(
    features_path: Path = typer.Option(
        ..., "--features-path", exists=True, dir_okay=False, help="Features CSV to score."
    ),
    model_path: Path = typer.Option(
        ..., "--model-path", exists=True, dir_okay=False, help="Saved pipeline (.joblib)."
    ),
    predictions_path: Path = typer.Option(
        ..., "--predictions-path", help="Where to write the predictions CSV."
    ),
    allow_test_split: bool = typer.Option(
        False,
        "--allow-test-split",
        help=(
            "Score the held-out test split. Off by default: the test split stays "
            "unread until the final evaluation of the chosen model."
        ),
    ),
) -> None:
    """Load a saved pipeline and write one prediction row per input row."""
    if not allow_test_split:
        guard_against_test_split(features_path)
    else:
        typer.echo(
            "WARNING: scoring the held-out test split. Use it once, for the final evaluation."
        )

    pipeline, metadata = load_artifact(model_path)
    frame = pd.read_csv(features_path)
    predictions = predict_frame(pipeline, metadata, frame)

    predictions_path = Path(predictions_path)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(predictions_path, index=False)

    model_name = metadata.get("model_name", "model")
    flagged = int((predictions[LABEL_COLUMN] == POSITIVE_LABEL).sum())
    typer.echo(
        f"Scored {len(predictions):,} rows with {model_name} at threshold "
        f"{_decision_threshold(metadata):.4f}; "
        f"{flagged:,} flagged {POSITIVE_LABEL} ({flagged / max(len(predictions), 1):.2%})."
    )
    typer.echo(f"Wrote {predictions_path}")


if __name__ == "__main__":
    app()
