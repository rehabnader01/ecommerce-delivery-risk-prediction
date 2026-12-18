"""Request and response schemas for the delivery-risk scoring API.

Every one of the 18 features the saved pipeline expects is required. Values
are constrained where a bad value would silently produce a meaningless score.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# The 27 Brazilian states the model was trained on. The form offers these as a
# dropdown, but /predict can be called directly, so the set is enforced here as
# well rather than only in the page.
BrazilianState = Literal[
    "AC", "AL", "AP", "AM", "BA", "CE", "DF", "ES", "GO", "MA", "MT", "MS", "MG",
    "PA", "PB", "PR", "PE", "PI", "RJ", "RN", "RS", "RO", "RR", "SC", "SP", "SE", "TO",
]


class PredictionRequest(BaseModel):
    """The 18 raw order features, in the order the pipeline was fitted on."""

    # Reject anything the pipeline does not know about instead of ignoring it.
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    # Counts
    item_count: int = Field(ge=0, description="Number of items in the order")
    unique_products: int = Field(ge=0, description="Distinct products in the order")
    unique_sellers: int = Field(ge=0, description="Distinct sellers in the order")
    unique_categories: int = Field(ge=0, description="Distinct product categories")
    seller_states: int = Field(ge=0, description="Distinct seller states")

    # Money and size
    total_price: float = Field(ge=0, description="Sum of item prices")
    total_freight_value: float = Field(ge=0, description="Sum of freight charges")
    total_product_weight: float = Field(ge=0, description="Total weight in grams")
    average_product_weight: float = Field(ge=0, description="Mean weight in grams")
    total_product_volume: float = Field(ge=0, description="Total volume in cm3")
    average_product_volume: float = Field(ge=0, description="Mean volume in cm3")

    # When the order was placed
    purchase_hour: int = Field(ge=0, le=23, description="Hour of purchase, 0-23")
    purchase_day_of_week: int = Field(ge=0, le=6, description="0 = Monday, 6 = Sunday")
    purchase_month: int = Field(ge=1, le=12, description="Month of purchase, 1-12")
    purchase_day: int = Field(ge=1, le=31, description="Day of month, 1-31")

    # Fulfilment timing
    approval_delay_minutes: float = Field(
        ge=0, description="Minutes between purchase and payment approval"
    )
    estimated_delivery_days: float = Field(
        ge=0, description="Estimated delivery window in days"
    )

    # Geography
    customer_state: BrazilianState = Field(
        description="Two-letter Brazilian state code, one of the 27 the model was fitted on"
    )


class FeatureContribution(BaseModel):
    """One feature's exact share of the model's logit for a single order."""

    feature: str = Field(description="Feature name, spelled as in PredictionRequest")
    value: float | str = Field(description="The value this order was scored with")
    contribution: float = Field(
        description=(
            "Signed share of the model's logit, in logit units. Positive pushes the "
            "order toward the flagged class, negative away from it. The shares of all "
            "features plus `intercept` equal `logit` exactly."
        )
    )
    direction: Literal["increases", "decreases", "neutral"] = Field(
        description=(
            "Which way this feature pushed the order: 'increases' toward the flagged "
            "class, 'decreases' away from it, 'neutral' for a share of zero"
        )
    )


class PredictionResponse(BaseModel):
    """What /predict returns: the score, the decision, and how to read it."""

    score: float = Field(
        ge=0,
        le=1,
        description=(
            "Uncalibrated model score for the positive class, 0-1. It ranks orders; "
            "it is not a calibrated probability of late delivery."
        ),
    )
    threshold: float = Field(description="Decision threshold taken from model metadata")
    decision: bool = Field(description="True when score is at or above the threshold")
    label: str = Field(description="Plain name for the positive class")
    reading: str = Field(description="One sentence explaining the score")

    # Everything below is additive: a caller that ignores it sees exactly the
    # same response as before, and all four fields are absent when the loaded
    # model cannot be split exactly.
    contributions: list[FeatureContribution] | None = Field(
        default=None,
        description=(
            "Every feature's exact share of the logit, largest absolute share first. "
            "Present only when the loaded model is linear, so the shares can be "
            "computed exactly; `explanation_note` says why when they are absent."
        ),
    )
    intercept: float | None = Field(
        default=None,
        description=(
            "The model's starting point on the logit scale, before any feature is "
            "added. sum(contribution) + intercept = logit."
        ),
    )
    logit: float | None = Field(
        default=None,
        description="The linear score behind `score`: sigmoid(logit) = score.",
    )
    explanation_note: str | None = Field(
        default=None,
        description=(
            "Present only when per-feature explanations could not be computed for the "
            "loaded model, saying why in one sentence. The score is unaffected."
        ),
    )
