"""Tests for the delivery-risk scoring API.

Run from the repo root, where models/final_pipeline.joblib lives:

    python -m pytest tests/ -v
"""

import math
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Make the repo root importable when pytest is run from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import app  # noqa: E402

# One ordinary order: a single item bought on a Tuesday afternoon.
VALID_PAYLOAD = {
    "item_count": 1,
    "unique_products": 1,
    "unique_sellers": 1,
    "unique_categories": 1,
    "total_price": 129.90,
    "total_freight_value": 15.10,
    "total_product_weight": 850.0,
    "average_product_weight": 850.0,
    "total_product_volume": 9000.0,
    "average_product_volume": 9000.0,
    "seller_states": 1,
    "purchase_hour": 14,
    "purchase_day_of_week": 2,
    "purchase_month": 6,
    "purchase_day": 15,
    "approval_delay_minutes": 45.0,
    "estimated_delivery_days": 12.0,
    "customer_state": "SP",
}

# Orders chosen to move the score in different directions, so the explanation
# identity is checked on more than one point of the feature space.
OTHER_ORDERS = [
    {"customer_state": "AM", "estimated_delivery_days": 34.0},
    {"customer_state": "RR", "item_count": 3, "unique_products": 3, "total_price": 890.0,
     "total_freight_value": 74.5, "total_product_weight": 9000.0,
     "average_product_weight": 3000.0, "total_product_volume": 48000.0,
     "average_product_volume": 16000.0},
    {"total_price": 24.9, "total_freight_value": 6.2, "approval_delay_minutes": 2.0,
     "estimated_delivery_days": 4.0, "purchase_month": 3, "customer_state": "SP"},
    {"approval_delay_minutes": 2400.0, "purchase_month": 12, "purchase_hour": 23,
     "customer_state": "PA"},
]


@pytest.fixture(scope="module")
def client():
    # The context manager runs startup, which loads the model artifact.
    with TestClient(app) as test_client:
        yield test_client


def test_predict_returns_a_score_between_zero_and_one(client):
    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["score"] <= 1.0
    assert 0.0 < body["threshold"] < 1.0
    assert isinstance(body["decision"], bool)
    assert body["decision"] is (body["score"] >= body["threshold"])
    assert body["reading"]


def test_missing_field_returns_422_naming_the_field(client):
    payload = dict(VALID_PAYLOAD)
    del payload["purchase_hour"]

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert "purchase_hour" in response.text


def test_extra_field_returns_422(client):
    payload = dict(VALID_PAYLOAD, surprise=1)

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert "surprise" in response.text


def test_out_of_range_purchase_hour_returns_422(client):
    payload = dict(VALID_PAYLOAD, purchase_hour=24)

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert "purchase_hour" in response.text


def test_health_returns_200_with_model_details(client):
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_name"]
    assert 0.0 < body["threshold"] < 1.0


def test_health_reports_whether_explanations_are_available(client):
    body = client.get("/health").json()

    # The stand-in is linear, so this must be true; it turns false only when a
    # non-linear pipeline is loaded.
    assert body["explanations_available"] is True


def test_index_renders_the_form(client):
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    for name in VALID_PAYLOAD:
        assert f'name="{name}"' in response.text


def test_form_submit_shows_the_score_on_the_page(client):
    response = client.post("/", data={k: str(v) for k, v in VALID_PAYLOAD.items()})

    assert response.status_code == 200
    assert "Raw score" in response.text
    assert "Threshold" in response.text


def test_form_submit_shows_the_reasons_on_the_page(client):
    response = client.post("/", data={k: str(v) for k, v in VALID_PAYLOAD.items()})

    assert response.status_code == 200
    assert "Why this score" in response.text
    assert 'class="reason ' in response.text


def test_form_submit_with_a_bad_value_shows_a_field_error(client):
    form = {k: str(v) for k, v in VALID_PAYLOAD.items()}
    form["purchase_hour"] = "25"

    response = client.post("/", data=form)

    assert response.status_code == 422
    # The message itself, not just the CSS class name that also appears in the
    # page's style block.
    assert "Input should be less than or equal to 23" in response.text
    assert "needs fixing" in response.text


def test_unknown_state_returns_422(client):
    # The dropdown offers the 27 Brazilian states, but /predict can be called
    # directly, so the set has to be enforced in the schema too.
    payload = dict(VALID_PAYLOAD, customer_state="ZZ")

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert "customer_state" in response.text


def test_form_with_an_extra_field_is_refused(client):
    # /predict rejects unknown fields, so the form must agree rather than ignore them.
    data = {name: str(value) for name, value in VALID_PAYLOAD.items()}
    data["surprise"] = "1"

    response = client.post("/", data=data)

    assert "Unexpected field(s): surprise" in response.text


# ---------------------------------------------------------------------------
# Per-feature explanations
# ---------------------------------------------------------------------------


def test_predict_explains_every_one_of_the_eighteen_fields(client):
    body = client.post("/predict", json=VALID_PAYLOAD).json()

    contributions = body["contributions"]
    assert len(contributions) == len(VALID_PAYLOAD)
    assert {item["feature"] for item in contributions} == set(VALID_PAYLOAD)


def test_contributions_are_sorted_by_size_largest_first(client):
    body = client.post("/predict", json=VALID_PAYLOAD).json()

    shares = [item["contribution"] for item in body["contributions"]]
    assert shares == sorted(shares, key=abs, reverse=True)


def test_contributions_report_the_values_the_order_was_scored_with(client):
    body = client.post("/predict", json=VALID_PAYLOAD).json()

    by_feature = {item["feature"]: item for item in body["contributions"]}
    assert by_feature["customer_state"]["value"] == VALID_PAYLOAD["customer_state"]
    assert by_feature["estimated_delivery_days"]["value"] == VALID_PAYLOAD["estimated_delivery_days"]
    assert by_feature["purchase_hour"]["value"] == VALID_PAYLOAD["purchase_hour"]


def test_each_direction_matches_the_sign_of_its_contribution(client):
    body = client.post("/predict", json=VALID_PAYLOAD).json()

    for item in body["contributions"]:
        share = item["contribution"]
        if share > 0:
            assert item["direction"] == "increases"
        elif share < 0:
            assert item["direction"] == "decreases"
        else:
            assert item["direction"] == "neutral"


def test_shares_plus_the_intercept_are_the_logit_and_its_sigmoid_is_the_score(client):
    # The whole claim of the explanation, checked against the model's own output.
    body = client.post("/predict", json=VALID_PAYLOAD).json()

    total = sum(item["contribution"] for item in body["contributions"]) + body["intercept"]
    assert total == pytest.approx(body["logit"], abs=1e-9)
    assert 1.0 / (1.0 + math.exp(-body["logit"])) == pytest.approx(body["score"], abs=1e-9)


@pytest.mark.parametrize("override", OTHER_ORDERS)
def test_the_identity_holds_on_orders_far_from_the_default(client, override):
    body = client.post("/predict", json=dict(VALID_PAYLOAD, **override)).json()

    total = sum(item["contribution"] for item in body["contributions"]) + body["intercept"]
    assert total == pytest.approx(body["logit"], abs=1e-9)
    assert 1.0 / (1.0 + math.exp(-body["logit"])) == pytest.approx(body["score"], abs=1e-9)


def test_customer_state_is_explained_as_one_field(client):
    # The one-hot block has 27 columns; the response must still speak in terms of
    # the single state field the caller typed.
    body = client.post("/predict", json=dict(VALID_PAYLOAD, customer_state="AM")).json()

    by_feature = {item["feature"]: item for item in body["contributions"]}
    assert "customer_state" in by_feature
    assert by_feature["customer_state"]["value"] == "AM"
    assert not [name for name in by_feature if name.startswith("customer_state_")]
