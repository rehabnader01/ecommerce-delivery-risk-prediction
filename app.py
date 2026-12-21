"""Serving layer for the e-commerce delivery-risk classifier.

The saved scikit-learn Pipeline already contains every preprocessing step
(median imputation, standardisation, one-hot encoding of customer_state), so
this file does no preprocessing of its own: it validates the request, passes
the 18 raw values to the pipeline, and reads the score back.

It also explains the score, per order and in aggregate. The pipeline's last step
is a logistic regression, so its logit is a weighted sum of the transformed
features:

    logit = intercept + sum(coefficient_j * transformed_j)

Each term is computed from the fitted coefficients, and the one-hot block for
customer_state is summed back into that single feature, so the explanation is
stated in the 18 values the caller actually typed. Nothing is sampled or
approximated: the shares plus the intercept add up to the logit, and
sigmoid(logit) is the score this API returns. score() checks that identity on
every request and, if the loaded pipeline is ever not linear, says so instead
of printing numbers it cannot stand behind.

Run from the repo root:

    uvicorn app:app --reload
"""

from __future__ import annotations

import json
import logging
import math
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError

from schemas import PredictionRequest, PredictionResponse

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "final_pipeline.joblib"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

logger = logging.getLogger(__name__)

# Key names the metadata file may use for the three values we need. The first
# one present wins, so the app works with any of these spellings.
FEATURE_KEYS = ("features", "feature_names", "feature_order", "feature_columns", "columns")
THRESHOLD_KEYS = ("threshold", "decision_threshold", "optimal_threshold", "best_threshold")

# How closely the per-feature shares have to reproduce the model's own score
# before we are willing to show them. This is a check against a bug in the
# decomposition, not a modelling tolerance: float64 arithmetic lands around
# 1e-16, so anything above this means the arithmetic is wrong.
IDENTITY_TOLERANCE = 1e-9

# A share smaller than this is reported as neutral rather than given a
# direction it cannot support.
NEUTRAL_TOLERANCE = 1e-12

# How GET /importance reduces a feature's transformed columns to one number.
# Named in the response so a reader never has to guess what the bar means.
IMPORTANCE_AGGREGATION = "sum_of_absolute_coefficients"

BRAZILIAN_STATES = (
    "AC", "AL", "AP", "AM", "BA", "CE", "DF", "ES", "GO", "MA", "MT", "MS", "MG",
    "PA", "PB", "PR", "PE", "PI", "RJ", "RN", "RS", "RO", "RR", "SC", "SP", "SE", "TO",
)

# Pre-filled values for the HTML form, so the page opens on a realistic order.
# They are demo defaults only: the API still requires all 18 fields.
FORM_DEFAULTS = {
    "item_count": 1,
    "unique_products": 1,
    "unique_sellers": 1,
    "unique_categories": 1,
    "seller_states": 1,
    "total_price": 129.90,
    "total_freight_value": 15.10,
    "total_product_weight": 850.0,
    "average_product_weight": 850.0,
    "total_product_volume": 9000.0,
    "average_product_volume": 9000.0,
    "purchase_hour": 14,
    "purchase_day_of_week": 2,
    "purchase_month": 6,
    "purchase_day": 15,
    "approval_delay_minutes": 45.0,
    "estimated_delivery_days": 12.0,
    "customer_state": "SP",
}

# Filled once at startup by load_model().
STATE: dict = {}


def _pick(metadata: dict, keys: tuple[str, ...], what: str):
    """Return the first key present in the metadata, or fail with a clear message."""
    for key in keys:
        if key in metadata:
            return metadata[key]
    raise RuntimeError(
        f"{METADATA_PATH.name} has no {what}. Looked for any of {list(keys)} but the "
        f"file has {sorted(metadata)}. Add the matching name to {keys} in app.py."
    )


# ---------------------------------------------------------------------------
# Per-order explanation
# ---------------------------------------------------------------------------


def _sigmoid(value: float) -> float:
    """The logistic function, written so it stays finite for large inputs."""
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def _model_input(values: dict, features: list[str], use_frame: bool):
    """Build the one-row frame or array the pipeline expects for a request."""
    if use_frame:
        return pd.DataFrame([{name: values[name] for name in features}], columns=features)
    return [[values[name] for name in features]]


def _linear_parts(pipeline):
    """Split a fitted pipeline into its preprocessing steps and a linear model.

    Returns (preprocessor, coefficients, intercept). The preprocessor is None
    when the pipeline is a bare estimator. Raises ValueError with a short
    reason when the pipeline is not something that can be split exactly.
    """
    steps = getattr(pipeline, "steps", None)
    if steps:
        preprocessor = pipeline[:-1] if len(steps) > 1 else None
        final = steps[-1][1]
    else:
        preprocessor, final = None, pipeline

    coefficients = getattr(final, "coef_", None)
    intercept = getattr(final, "intercept_", None)
    if coefficients is None or intercept is None:
        raise ValueError(
            f"its final step ({type(final).__name__}) is not a linear model, so a score "
            f"cannot be split into per-feature shares"
        )

    coefficients = np.asarray(coefficients, dtype=float)
    intercept = np.asarray(intercept, dtype=float).ravel()
    if coefficients.ndim != 2 or coefficients.shape[0] != 1:
        raise ValueError(
            f"its final step ({type(final).__name__}) has coefficients of shape "
            f"{coefficients.shape}, not one row of weights for a single logit"
        )
    if intercept.size != 1:
        raise ValueError(
            f"its final step ({type(final).__name__}) has {intercept.size} intercepts, "
            f"so there is no single logit to split"
        )
    return preprocessor, coefficients[0], float(intercept[0])


def _transform(preprocessor, model_input) -> np.ndarray:
    """Apply every pipeline step except the final estimator."""
    if preprocessor is None:
        return np.asarray(model_input, dtype=float).reshape(1, -1)
    return np.asarray(preprocessor.transform(model_input), dtype=float).reshape(1, -1)


def _owner_of(column_name: str, features: list[str]) -> str | None:
    """The request feature a transformed column came from, or None."""
    best = None
    for feature in features:
        if (
            column_name == feature
            or column_name.endswith("__" + feature)
            or column_name.startswith(feature + "__")
            or f"__{feature}_" in column_name
            or column_name.endswith("_" + feature)
            # A one-hot column named without a prefix, as this project's
            # ColumnTransformer produces (verbose_feature_names_out=False):
            # customer_state becomes customer_state_SP, customer_state_RJ, ...
            or column_name.startswith(feature + "_")
        ):
            # Longest match wins, so purchase_day_of_week is not read as purchase_day.
            if best is None or len(feature) > len(best):
                best = feature
    return best


def _column_owners(preprocessor, features: list[str], column_count: int) -> list[str] | None:
    """Map each transformed column back to one of the request's 18 features.

    Returns None when the mapping cannot be established, which makes the
    explanation unavailable rather than mis-attributed.
    """
    if preprocessor is not None:
        try:
            names = list(preprocessor.get_feature_names_out(features))
        except Exception:  # a step that does not name its outputs
            names = []
        if len(names) == column_count:
            owners = [_owner_of(str(name), features) for name in names]
            if all(owner is not None for owner in owners):
                return owners
    if column_count == len(features):
        # Nothing was expanded, so the columns line up with the request fields.
        return list(features)
    return None


def _shares(plan: dict, transformed: np.ndarray, features: list[str]) -> dict:
    """Split one transformed row into per-feature shares of the logit."""
    shares = plan["coefficients"] * transformed.reshape(-1)
    totals = {feature: 0.0 for feature in features}
    for owner, share in zip(plan["owners"], shares):
        totals[owner] += float(share)
    logit = float(shares.sum() + plan["intercept"])
    return {"logit": logit, "probability": _sigmoid(logit), "totals": totals}


def build_explanation(pipeline, features: list[str], use_frame: bool) -> dict:
    """Work out how to split this pipeline's logit into per-feature shares.

    Returns a plan for score() to use, or {"unavailable": reason} when the
    shares cannot be computed exactly. A probe request is scored at startup and
    the decomposition has to reproduce it, so a model that cannot be explained
    exactly is reported as such instead of being explained approximately.
    """
    try:
        preprocessor, coefficients, intercept = _linear_parts(pipeline)
    except ValueError as exc:
        return {
            "unavailable": f"Per-feature explanations are unavailable for this model: {exc}."
        }

    try:
        probe_input = _model_input(FORM_DEFAULTS, features, use_frame)
        probe_transformed = _transform(preprocessor, probe_input)
        probe_probability = float(pipeline.predict_proba(probe_input)[0, 1])
    except Exception as exc:  # a pipeline that cannot even score the defaults
        return {
            "unavailable": (
                f"Per-feature explanations are unavailable for this model: its own "
                f"preprocessing could not be replayed on a probe order ({exc})."
            )
        }

    column_count = probe_transformed.shape[1]
    if coefficients.size != column_count:
        return {
            "unavailable": (
                f"Per-feature explanations are unavailable for this model: it has "
                f"{coefficients.size} coefficients but its preprocessing produces "
                f"{column_count} values."
            )
        }

    owners = _column_owners(preprocessor, features, column_count)
    if owners is None:
        return {
            "unavailable": (
                "Per-feature explanations are unavailable for this model: its "
                "transformed columns could not be mapped back to the 18 order fields."
            )
        }

    plan = {
        "preprocessor": preprocessor,
        "coefficients": coefficients,
        "intercept": intercept,
        "owners": owners,
    }
    probe = _shares(plan, probe_transformed, features)
    if abs(probe["probability"] - probe_probability) > IDENTITY_TOLERANCE:
        logger.warning(
            "Explanation self-check failed at startup: the shares give %r but the "
            "model scored %r",
            probe["probability"],
            probe_probability,
        )
        return {
            "unavailable": (
                "Per-feature explanations are unavailable for this model: its own "
                "score could not be reproduced from the fitted coefficients."
            )
        }
    return plan


def explain(values: dict, probability: float, model_input) -> tuple[dict, str | None]:
    """Build the contribution fields for one scored request.

    Returns (fields, note). When the shares cannot be computed exactly the
    fields are empty and the note says why, so the response never carries
    numbers the API cannot derive from the model.
    """
    plan = STATE.get("explanation") or {}
    note = plan.get("unavailable")
    if note:
        return {}, note

    features = STATE["features"]
    try:
        transformed = _transform(plan["preprocessor"], model_input)
    except Exception as exc:
        logger.warning("Explaining one request failed during preprocessing: %s", exc)
        return {}, (
            "Per-feature explanations are unavailable for this order: the model's "
            "preprocessing could not be replayed for these values."
        )

    explained = _shares(plan, transformed, features)
    if abs(explained["probability"] - probability) > IDENTITY_TOLERANCE:
        logger.warning(
            "Explanation identity failed on a request: the shares give %r but the "
            "model scored %r",
            explained["probability"],
            probability,
        )
        return {}, (
            "Per-feature explanations are unavailable for this order: they did not add "
            "up to the model's own score."
        )

    ordered = sorted(
        explained["totals"].items(), key=lambda item: (-abs(item[1]), item[0])
    )
    contributions = []
    for feature, share in ordered:
        if share > NEUTRAL_TOLERANCE:
            direction = "increases"
        elif share < -NEUTRAL_TOLERANCE:
            direction = "decreases"
        else:
            direction = "neutral"
        contributions.append(
            {
                "feature": feature,
                "value": values[feature],
                "contribution": share,
                "direction": direction,
            }
        )

    return {
        "contributions": contributions,
        "intercept": plan["intercept"],
        "logit": explained["logit"],
    }, None


def build_importance(features: list[str], plan: dict) -> dict:
    """Rank the 18 order fields by how much weight the model gives them overall.

    This is the global counterpart of the per-order shares: it uses the same
    coefficients and the same column-to-feature mapping, so a field cannot be
    attributed one way in one view and another way in the other.

    A field's weight is the sum of the absolute coefficients of the transformed
    columns it owns. For a field with one column that is simply its own
    |coefficient|; the one-hot block for customer_state is summed back into the
    single field, so the ranking speaks in the same 18 fields the caller types.
    Because the pipeline standardises every column before the model sees it, a
    coefficient is the change in the logit per one standard deviation of its
    column, which is what makes the fields comparable to each other.

    Returns {"available": False, "note": reason} when the coefficients cannot be
    mapped, exactly like the per-order explanation, rather than a guessed ranking.
    """
    note = plan.get("unavailable")
    if note:
        return {"available": False, "features": [], "note": note}

    weights = {feature: 0.0 for feature in features}
    signed = {feature: 0.0 for feature in features}
    columns = {feature: 0 for feature in features}
    for owner, coefficient in zip(plan["owners"], plan["coefficients"]):
        value = float(coefficient)
        weights[owner] += abs(value)
        signed[owner] += value
        columns[owner] += 1

    ranked = []
    for feature in features:
        if columns[feature] == 1:
            # One column, so the sign of its coefficient is the field's direction.
            if signed[feature] > NEUTRAL_TOLERANCE:
                direction = "increases"
            elif signed[feature] < -NEUTRAL_TOLERANCE:
                direction = "decreases"
            else:
                direction = "neutral"
        else:
            # An encoded block has one coefficient per category, so the field as a
            # whole has no single direction; the ranking still has one weight.
            direction = "mixed"
        ranked.append(
            {
                "feature": feature,
                "importance": weights[feature],
                "direction": direction,
                "columns": columns[feature],
            }
        )

    ranked.sort(key=lambda item: (-item["importance"], item["feature"]))
    return {
        "available": True,
        "aggregation": IMPORTANCE_AGGREGATION,
        "features": ranked,
        "note": None,
    }


def top_reasons(result: dict, limit: int = 5) -> list[dict]:
    """The strongest contributions, shaped for the HTML page's bars."""
    contributions = result.get("contributions") or []
    if not contributions:
        return []
    strongest = contributions[:limit]
    largest = max(abs(item["contribution"]) for item in strongest) or 1.0
    return [
        {
            "feature": item["feature"],
            "label": item["feature"].replace("_", " ").capitalize(),
            "value": item["value"],
            "contribution": item["contribution"],
            "direction": item["direction"],
            "pct": round(abs(item["contribution"]) / largest * 100.0, 1),
        }
        for item in strongest
    ]


# ---------------------------------------------------------------------------
# Model loading and scoring
# ---------------------------------------------------------------------------


def _restore_removed_attributes(pipeline) -> None:
    """Make a pipeline pickled by a newer scikit-learn usable on an older one.

    scikit-learn 1.10 removed ``LogisticRegression.multi_class``, so an artifact
    it saved loads here with the attribute missing and ``predict_proba`` raises
    AttributeError. The attribute only ever chose the multiclass strategy, and a
    two-class model has none to choose, so restoring the old default is enough
    for the pipeline to score again. Nothing else about the fitted model changes.
    """
    final = pipeline[-1] if hasattr(pipeline, "__getitem__") else pipeline
    if type(final).__name__ == "LogisticRegression" and not hasattr(final, "multi_class"):
        final.multi_class = "auto"


def load_model() -> None:
    """Load the pipeline and its metadata once, or raise a clear startup error."""
    for path in (MODEL_PATH, METADATA_PATH):
        if not path.is_file():
            raise RuntimeError(
                f"Missing model file: {path}. Both models/final_pipeline.joblib and "
                f"models/model_metadata.json must sit in the repo's models/ folder."
            )

    with METADATA_PATH.open(encoding="utf-8") as handle:
        metadata = json.load(handle)

    features = list(_pick(metadata, FEATURE_KEYS, "feature list"))
    if len(features) != 18:
        raise RuntimeError(
            f"{METADATA_PATH.name} lists {len(features)} features, but the request "
            f"schema has 18: {features}"
        )

    threshold = float(_pick(metadata, THRESHOLD_KEYS, "decision threshold"))
    if not 0.0 < threshold < 1.0:
        raise RuntimeError(
            f"The decision threshold in {METADATA_PATH.name} is {threshold}, which is "
            f"not a probability between 0 and 1."
        )

    pipeline = joblib.load(MODEL_PATH)
    _restore_removed_attributes(pipeline)

    fitted = getattr(pipeline, "n_features_in_", None)
    if fitted is not None and fitted != len(features):
        raise RuntimeError(
            f"The saved pipeline expects {fitted} input features but "
            f"{METADATA_PATH.name} lists {len(features)}."
        )

    # A pipeline fitted on a DataFrame wants column names, so we hand it a frame
    # in the metadata order. One fitted on a plain array wants a plain array.
    fitted_names = getattr(pipeline, "feature_names_in_", None)
    if fitted_names is not None and list(fitted_names) != features:
        raise RuntimeError(
            f"The pipeline was fitted on columns {list(fitted_names)} but "
            f"{METADATA_PATH.name} lists {features}. Fix the metadata order."
        )

    # The score is read from column 1 of predict_proba, so column 1 has to be the
    # Late class. Verify that rather than assume it: a pipeline whose classes are
    # reversed would invert every decision while still returning a plausible number
    # between 0 and 1, and nothing downstream would notice.
    final_step = pipeline[-1] if hasattr(pipeline, "__getitem__") else pipeline
    classes = getattr(final_step, "classes_", None)
    if classes is None:
        raise RuntimeError(
            "The saved pipeline's final step exposes no classes_ attribute, so the "
            "positive-class position cannot be verified. Refusing to serve."
        )
    if list(classes) != [0, 1]:
        raise RuntimeError(
            f"The classifier's classes are {list(classes)}. This app assumes [0, 1] "
            f"with 1 meaning Late; any other order or labelling would invert the "
            f"decision, so startup stops here."
        )

    documented_positive = (metadata.get("target") or {}).get("positive_value")
    if documented_positive is None:
        raise RuntimeError(
            f"{METADATA_PATH.name} does not record target.positive_value, so the "
            f"positive class cannot be confirmed. Add it (1 for Late) rather than "
            f"letting the app assume it."
        )
    if documented_positive != 1:
        raise RuntimeError(
            f"{METADATA_PATH.name} records positive_value {documented_positive!r} for "
            f"the Late class, but this app reads column 1. Fix the metadata or the app."
        )

    # The name of the positive class comes from the metadata too, so the app holds
    # no vocabulary of its own. Deliberately not pinned to the literal "Late":
    # requiring that string would put the project's wording back into the code,
    # which is the thing reading it from metadata is meant to avoid.
    documented_label = (metadata.get("target") or {}).get("positive_class")
    if not isinstance(documented_label, str) or not documented_label.strip():
        raise RuntimeError(
            f"{METADATA_PATH.name} does not name target.positive_class, so the app has "
            f"nothing to call the flagged class. Add it (for example \"Late\")."
        )

    # The request schema and the metadata have to agree on names and order. Checking
    # only the count lets a renamed or reordered field through, and that would surface
    # as a confusing failure on the first request instead of at startup.
    # Names must match as a set: score() builds the model frame from the metadata
    # order and pulls each value by name, so the schema's own declaration order is
    # free to group fields for the reader. A missing or extra name, though, would
    # surface as a failure on the first request instead of at startup.
    schema_fields = set(PredictionRequest.model_fields)
    if schema_fields != set(features):
        only_schema = sorted(schema_fields - set(features))
        only_metadata = sorted(set(features) - schema_fields)
        raise RuntimeError(
            f"The request schema and {METADATA_PATH.name} disagree on the feature list. "
            f"Only in the schema: {only_schema}. Only in the metadata: {only_metadata}."
        )

    use_frame = fitted_names is not None

    # Explanations are a bonus, never a reason to fail: a model that cannot be
    # split exactly still serves its score, and the response says why it carries
    # no per-feature shares.
    explanation = build_explanation(pipeline, features, use_frame)

    # The global ranking reuses that plan, so it is available exactly when the
    # per-order explanation is, and says the same thing when it is not.
    importance = build_importance(features, explanation)

    STATE.update(
        pipeline=pipeline,
        features=features,
        threshold=threshold,
        use_frame=use_frame,
        model_name=str(metadata.get("model_name") or metadata.get("name") or MODEL_PATH.stem),
        label=documented_label.strip(),
        classes=[int(value) for value in classes],
        explanation=explanation,
        importance=importance,
    )


def score(values: dict) -> dict:
    """Pass raw feature values through the pipeline and read the result."""
    features = STATE["features"]
    model_input = _model_input(values, features, STATE["use_frame"])

    try:
        probability = float(STATE["pipeline"].predict_proba(model_input)[0, 1])
    except Exception as exc:  # e.g. a state the encoder has never seen
        raise HTTPException(
            status_code=422, detail=f"The model could not score these values: {exc}"
        ) from exc

    threshold = STATE["threshold"]
    flagged = probability >= threshold
    label = STATE["label"]
    reading = (
        f"{probability:.1%} risk score, at or above the {threshold} threshold, so the "
        f"model flags this order as {label}."
        if flagged
        else f"{probability:.1%} risk score, below the {threshold} threshold, so the "
        f"model does not flag this order as {label}."
    )
    result = {
        "score": probability,
        "threshold": threshold,
        "decision": flagged,
        "label": label,
        "reading": reading,
    }

    fields, note = explain(values, probability, model_input)
    result.update(fields)
    if note is not None:
        result["explanation_note"] = note
    return result


def form_fields() -> list[dict]:
    """Describe the form inputs from the request schema so the two cannot drift."""
    fields = []
    for name, info in PredictionRequest.model_fields.items():
        minimum = maximum = None
        for constraint in info.metadata:
            if hasattr(constraint, "ge"):
                minimum = constraint.ge
            elif hasattr(constraint, "gt"):
                minimum = constraint.gt
            if hasattr(constraint, "le"):
                maximum = constraint.le
            elif hasattr(constraint, "lt"):
                maximum = constraint.lt
        integer = info.annotation is int
        fields.append(
            {
                "name": name,
                "label": name.replace("_", " ").capitalize(),
                "kind": "state" if name == "customer_state" else ("int" if integer else "float"),
                "min": minimum,
                "max": maximum,
                "step": "1" if integer else "any",
                "default": FORM_DEFAULTS.get(name, "" if not integer else 0),
            }
        )
    return fields


def field_errors(exc: ValidationError) -> dict[str, str]:
    """Turn a Pydantic error into one short message per form field."""
    errors: dict[str, str] = {}
    for error in exc.errors():
        field = str(error["loc"][-1]) if error["loc"] else "form"
        errors.setdefault(field, error["msg"])
    return errors


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="E-commerce Delivery Risk API",
    description="Scores an order's risk of late delivery with the saved sklearn pipeline.",
    version="1.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    """Report that the service is up and which model it is serving."""
    loaded = "pipeline" in STATE
    explanation = STATE.get("explanation") or {}
    return {
        "status": "ok" if loaded else "degraded",
        "model_loaded": loaded,
        "model_name": STATE.get("model_name"),
        "threshold": STATE.get("threshold"),
        "explanations_available": bool(loaded and not explanation.get("unavailable")),
    }


@app.get("/importance")
def importance() -> dict:
    """Rank the 18 fields by the weight the model gives them overall.

    Read-only and additive: nothing in /predict or /health depends on it. The
    ranking comes from the same fitted coefficients the per-order explanation
    uses, with the customer_state one-hot block summed back into that one field.
    When the loaded model cannot be split exactly, `available` is false and
    `note` says why, rather than serving a ranking it cannot stand behind.
    """
    payload = STATE.get("importance")
    if payload is None:
        return {
            "available": False,
            "features": [],
            "note": (
                "The model has not finished loading, so there is no ranking yet. "
                "The terminal running uvicorn shows why."
            ),
        }
    return payload


@app.post("/predict", response_model=PredictionResponse, response_model_exclude_none=True)
def predict(payload: PredictionRequest) -> dict:
    """Score one order and explain the score. The pipeline does all preprocessing."""
    return score(payload.model_dump())


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    """The single-page form."""
    return templates.TemplateResponse(
        request,
        "index.html",
        {"fields": form_fields(), "states": BRAZILIAN_STATES, "values": FORM_DEFAULTS,
         "result": None, "reasons": [], "errors": {}},
    )


@app.post("/", response_class=HTMLResponse)
async def index_submit(request: Request):
    """Handle the form and show the score on the same page."""
    form = await request.form()
    # /predict rejects unknown fields, so the form must too, or the two paths
    # would disagree about the contract.
    submitted = set(form.keys())
    known = set(STATE["features"])
    if submitted - known:
        unexpected = ", ".join(sorted(submitted - known))
        return templates.TemplateResponse(
            request,
            "index.html",
            {"fields": form_fields(), "states": BRAZILIAN_STATES, "values": {},
             "result": None, "reasons": [],
             "errors": {"form": f"Unexpected field(s): {unexpected}"}},
        )
    raw = {name: form.get(name) for name in STATE["features"]}
    try:
        payload = PredictionRequest.model_validate(raw)
    except ValidationError as exc:
        return templates.TemplateResponse(
            request,
            "index.html",
            {"fields": form_fields(), "states": BRAZILIAN_STATES, "values": raw,
             "result": None, "reasons": [], "errors": field_errors(exc)},
            status_code=422,
        )

    values = payload.model_dump()
    result = score(values)
    return templates.TemplateResponse(
        request,
        "index.html",
        {"fields": form_fields(), "states": BRAZILIAN_STATES, "values": values,
         "result": result, "reasons": top_reasons(result), "errors": {}},
    )
