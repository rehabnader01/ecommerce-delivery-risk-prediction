"""DeliverIQ dashboard: score one order, and read the analysis behind the model.

This file is a client and nothing else. It holds no model and does no
preprocessing: every score, every reason and every field weight it shows comes
from the FastAPI service in app.py, which owns models/final_pipeline.joblib. The
page and the API therefore cannot disagree about the model.

The page has two tabs. "Score an order" scores one order and explains the score.
"Data analysis" reads analysis_sample.csv, a small sample of the prepared
splits written by export_analysis_sample.py, and shows what drives late
delivery across those orders. The sample is a CSV, not the model, so the
analysis works with the API stopped, except for the field ranking, which is the
model's own coefficients and comes from GET /importance.

Start the API first, then this app, both from the repo root:

    uvicorn app:app --reload          # terminal 1
    streamlit run streamlit_app.py    # terminal 2

The API's address comes from API_BASE_URL, default http://127.0.0.1:8000.
"""

from __future__ import annotations

import html
import os
from dataclasses import dataclass
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT_SECONDS = 10

# The 27 state codes the model was fitted on, so the dropdown offers exactly
# those. The API validates them again on its side.
STATES = [
    "AC", "AL", "AP", "AM", "BA", "CE", "DF", "ES", "GO", "MA", "MT", "MS", "MG",
    "PA", "PB", "PR", "PE", "PI", "RJ", "RN", "RS", "RO", "RR", "SC", "SP", "SE", "TO",
]

# How many reasons the chart shows. The full list of 18 is one click away.
TOP_REASONS = 5

# The analysis sample sits next to this file, so the app finds it wherever the
# repo is cloned.
SAMPLE_FILENAME = "analysis_sample.csv"
SAMPLE_PATH = Path(__file__).resolve().parent / SAMPLE_FILENAME

# How many fields the global ranking shows. The API ranks all 18.
TOP_IMPORTANCE = 10

# One palette for the whole app, taken from the project's defense deck so the
# dashboard and the slides match. #C92A33 means late or raises risk, #73A89A
# means on-time or lowers risk, and the muted grey is only ever a caption or a
# second, non-semantic series. Both tabs use these constants, so a colour never
# changes meaning between the score panel and the analysis.
LATE_COLOUR = "#C92A33"
ONTIME_COLOUR = "#73A89A"
NEUTRAL_COLOUR = "#8E8A8B"
TEXT_COLOUR = "#251F21"
CLASS_COLOURS = {"Late": LATE_COLOUR, "On-time": ONTIME_COLOUR}

# Model metrics are neither late nor on-time, so they get the two neutral tones
# rather than borrowing a colour that already means something.
METRIC_COLOURS = {"AUC": TEXT_COLOUR, "Average precision": NEUTRAL_COLOUR}
AXIS_TEXT_COLOUR = NEUTRAL_COLOUR

# The verdict card: a tint of the semantic colour plus a bar of it on the left,
# with body text on top, so the colour carries the meaning and the words stay
# readable.
VERDICT_STYLES = {
    True: ("#FBECEC", LATE_COLOUR),
    False: ("#EDF5F3", ONTIME_COLOUR),
}

# A small style block, applied once. It only adds room and card shape; every
# colour still comes from the theme and the constants above. If a selector ever
# stops matching, the page simply falls back to Streamlit's own spacing.
PAGE_CSS = """
<style>
  .dq-verdict {
    border-left: 4px solid;
    border-radius: 6px;
    padding: 0.85rem 1.1rem;
    margin: 0.15rem 0 1rem;
    font-size: 1.02rem;
    font-weight: 600;
    color: #251F21;
  }
  [data-baseweb="notification"][kind="info"] {
    background: #F6F5F5;
    border-left: 3px solid #8E8A8B;
    color: #251F21;
  }
  .dq-note {
    background: #F6F5F5;
    border-left: 3px solid #8E8A8B;
    border-radius: 6px;
    padding: 0.7rem 1rem;
    margin: 0.15rem 0 0.6rem;
    color: #251F21;
    font-size: 0.94rem;
  }
  .dq-eyebrow {
    text-transform: uppercase;
    letter-spacing: 0.14em;
    font-size: 0.72rem;
    font-weight: 600;
    color: #8E8A8B;
    margin: 0.2rem 0 0.35rem;
  }
</style>
"""


@dataclass(frozen=True)
class Field:
    """One input on the form."""

    label: str
    kind: str  # "int", "float" or "state"
    default: float | int | str
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    help: str = ""


# Defaults describe one ordinary single-item order, so the page opens on
# something realistic instead of a wall of zeros.
FIELDS: dict[str, Field] = {
    "item_count": Field("Items in the order", "int", 1, 0, None, 1, "How many items the order contains."),
    "unique_products": Field("Distinct products", "int", 1, 0, None, 1, "How many different products."),
    "unique_sellers": Field("Distinct sellers", "int", 1, 0, None, 1, "How many different sellers ship it."),
    "unique_categories": Field("Distinct categories", "int", 1, 0, None, 1, "How many product categories."),
    "seller_states": Field("Distinct seller states", "int", 1, 0, None, 1, "How many Brazilian states the sellers sit in."),
    "total_price": Field("Total price (BRL)", "float", 129.90, 0.0, None, 0.01, "Sum of the item prices."),
    "total_freight_value": Field("Total freight (BRL)", "float", 15.10, 0.0, None, 0.01, "Sum of the freight charges."),
    "total_product_weight": Field("Total weight (g)", "float", 850.0, 0.0, None, 1.0, "Weight of everything in the order, in grams."),
    "average_product_weight": Field("Average weight (g)", "float", 850.0, 0.0, None, 1.0, "Mean weight per product, in grams."),
    "total_product_volume": Field("Total volume (cm3)", "float", 9000.0, 0.0, None, 1.0, "Volume of everything in the order."),
    "average_product_volume": Field("Average volume (cm3)", "float", 9000.0, 0.0, None, 1.0, "Mean volume per product."),
    "purchase_hour": Field("Hour of purchase", "int", 14, 0, 23, 1, "0 to 23."),
    "purchase_day_of_week": Field("Day of week", "int", 2, 0, 6, 1, "0 is Monday, 6 is Sunday."),
    "purchase_month": Field("Month", "int", 6, 1, 12, 1, "1 to 12."),
    "purchase_day": Field("Day of month", "int", 15, 1, 31, 1, "1 to 31."),
    "approval_delay_minutes": Field("Approval delay (minutes)", "float", 45.0, 0.0, None, 1.0, "Minutes between purchase and payment approval."),
    "estimated_delivery_days": Field("Estimated delivery (days)", "float", 12.0, 0.0, None, 1.0, "The delivery window promised to the customer."),
    "customer_state": Field("Customer state", "state", "SP", help="Brazilian state the order ships to."),
}

# The same five groups schemas.py uses, in the same order.
GROUPS: list[tuple[str, list[str]]] = [
    ("Counts", ["item_count", "unique_products", "unique_sellers", "unique_categories", "seller_states"]),
    ("Money and size", ["total_price", "total_freight_value", "total_product_weight",
                        "average_product_weight", "total_product_volume", "average_product_volume"]),
    ("When the order was placed", ["purchase_hour", "purchase_day_of_week", "purchase_month", "purchase_day"]),
    ("Fulfilment timing", ["approval_delay_minutes", "estimated_delivery_days"]),
    ("Geography", ["customer_state"]),
]

# The 18 fields in the order the form shows them, which is also the order the
# analysis sample stores them in.
FEATURE_NAMES: list[str] = [name for _, group in GROUPS for name in group]

# One colour per direction, and the words a non-technical reader needs.
EFFECT_WORDS = {"increases": "raises risk", "decreases": "lowers risk", "neutral": "no effect"}
EFFECT_COLOURS = {"raises risk": LATE_COLOUR, "lowers risk": ONTIME_COLOUR, "no effect": NEUTRAL_COLOUR}

# The field ranking has one more case than a single order does: an encoded
# field such as customer_state has a coefficient per category, so it has no one
# direction. It gets its own word and the neutral grey rather than a false red.
IMPORTANCE_WORDS = dict(EFFECT_WORDS, mixed="mixed direction")
IMPORTANCE_COLOURS = dict(EFFECT_COLOURS, **{"mixed direction": NEUTRAL_COLOUR})


def stretch() -> dict:
    """The keyword that makes a widget fill its column, on this Streamlit version.

    Streamlit renamed use_container_width to width="stretch" in 1.49, so pick
    whichever this install accepts.
    """
    try:
        major, minor = (int(part) for part in st.__version__.split(".")[:2])
    except ValueError:
        return {"use_container_width": True}
    return {"width": "stretch"} if (major, minor) >= (1, 49) else {"use_container_width": True}


def format_value(value) -> str:
    """Show a value the way the order was entered."""
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    if isinstance(value, float) and not float(value).is_integer():
        return f"{value:,.2f}"
    return f"{int(value):,}"


def field_label(name: str) -> str:
    """The page's own name for a field, so both tabs say the same thing."""
    field = FIELDS.get(name)
    return field.label if field else name.replace("_", " ").capitalize()


def inject_style() -> None:
    """Add the page's own spacing and card shape, once per rerun."""
    st.markdown(PAGE_CSS, unsafe_allow_html=True)


def verdict_card(text: str, flagged: bool) -> None:
    """Draw the verdict as a card, in red when flagged and teal when not."""
    background, accent = VERDICT_STYLES[bool(flagged)]
    st.markdown(
        f'<div class="dq-verdict" style="background:{background};'
        f'border-left-color:{accent}">{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def plain_line(text: str) -> None:
    """One plain line in the app's neutral card: an empty state, or a note."""
    st.markdown(f'<div class="dq-note">{html.escape(text)}</div>', unsafe_allow_html=True)


def eyebrow(text: str) -> None:
    """A small caps label above a section, as the project's deck uses them."""
    st.markdown(f'<p class="dq-eyebrow">{html.escape(text)}</p>', unsafe_allow_html=True)


def metric_cards(items: list[tuple[str, str]]) -> None:
    """Draw headline numbers as a row of cards rather than bare figures."""
    for column, (label, value) in zip(st.columns(len(items)), items):
        with column, st.container(border=True):
            st.metric(label, value)


def check_health() -> dict | None:
    """Return the health payload, or explain the problem and return None."""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
    except requests.RequestException:
        st.error(
            f"Can't reach the scoring API at {API_BASE_URL}. Start it from the repo "
            f"root in another terminal with `uvicorn app:app --reload`, then reload "
            f"this page."
        )
        return None

    if response.status_code != 200:
        st.error(
            f"The scoring API at {API_BASE_URL} answered with status "
            f"{response.status_code} instead of a health check. The terminal running "
            f"uvicorn shows why. Restart it, then reload this page."
        )
        return None

    try:
        health = response.json()
    except ValueError:
        st.error(
            f"The scoring API at {API_BASE_URL} did not answer with JSON, so this "
            f"page can't tell whether the model is ready. Check what is running on "
            f"that port, then reload."
        )
        return None

    if not health.get("model_loaded"):
        st.error(
            "The scoring API is running, but it reports the model isn't loaded. The "
            "terminal running uvicorn prints the reason at startup. Fix that, restart "
            "uvicorn, then reload this page."
        )
        return None

    return health


def render_input(name: str, field: Field):
    """Draw one input with the bounds the API enforces."""
    key = f"input_{name}"
    if field.kind == "state":
        return st.selectbox(
            field.label, STATES, index=STATES.index(str(field.default)), key=key, help=field.help
        )
    if field.kind == "int":
        return st.number_input(
            field.label,
            min_value=int(field.minimum),
            max_value=int(field.maximum) if field.maximum is not None else None,
            value=int(field.default),
            step=int(field.step),
            key=key,
            help=field.help,
        )
    return st.number_input(
        field.label,
        min_value=float(field.minimum),
        value=float(field.default),
        step=float(field.step),
        format="%.2f",
        key=key,
        help=field.help,
    )


def show_rejected_fields(response: requests.Response) -> None:
    """Show which field the API rejected and why, not a generic failure."""
    try:
        detail = response.json().get("detail")
    except ValueError:
        detail = None

    problems: list[tuple[str, str]] = []
    if isinstance(detail, list):
        for item in detail:
            if isinstance(item, dict):
                location = item.get("loc") or []
                problems.append((str(location[-1]) if location else "request", item.get("msg", "rejected")))
    elif isinstance(detail, str):
        problems.append(("request", detail))

    if not problems:
        st.error("The API rejected the input, but not in a shape this page understands.")
        with st.expander("What the API said"):
            st.code(response.text[:2000] or "(empty body)")
        return

    st.error("The API rejected these values. Fix them and score the order again.")
    st.table(
        [
            {"Field": FIELDS[name].label if name in FIELDS else name, "Why": message}
            for name, message in problems
        ]
    )


def request_score(values: dict) -> dict | None:
    """Post the order to the API and return its answer, or explain what went wrong."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/predict", json=values, timeout=TIMEOUT_SECONDS
        )
    except requests.ConnectionError:
        st.error(
            "Lost the connection to the scoring API. Check that uvicorn is still "
            "running, then score the order again."
        )
        return None
    except requests.RequestException:
        st.error(
            "The request to the scoring API failed before it got an answer. Check "
            "that uvicorn is still running, then try again."
        )
        return None

    if response.status_code == 422:
        show_rejected_fields(response)
        return None

    if response.status_code != 200:
        st.error(
            f"The API answered with status {response.status_code} instead of a score."
        )
        with st.expander("What the API said"):
            st.code(response.text[:2000] or "(empty body)")
        return None

    try:
        return response.json()
    except ValueError:
        st.error(
            "The API answered with something that is not JSON, so there is no score to "
            "show."
        )
        with st.expander("What the API said"):
            st.code(response.text[:2000] or "(empty body)")
        return None


def request_importance() -> tuple[list[dict] | None, str | None]:
    """Ask the API for the global field ranking.

    Returns (ranking, problem). The ranking is None when it cannot be shown, and
    problem is then one plain sentence saying why, never a traceback.
    """
    try:
        response = requests.get(f"{API_BASE_URL}/importance", timeout=TIMEOUT_SECONDS)
    except requests.RequestException:
        return None, (
            f"Can't reach the scoring API at {API_BASE_URL}, so the field ranking "
            f"(the model's own coefficients) is not shown. The rest of this tab reads "
            f"the sample and still works."
        )

    if response.status_code == 404:
        return None, (
            "This API has no /importance endpoint, so the field ranking is not shown. "
            "Restart uvicorn on the current app.py."
        )
    if response.status_code != 200:
        return None, (
            f"The API answered /importance with status {response.status_code}, so the "
            f"field ranking is not shown. The terminal running uvicorn shows why."
        )

    try:
        body = response.json()
    except ValueError:
        return None, (
            "The API's answer to /importance was not JSON, so the field ranking is not "
            "shown."
        )

    if not body.get("available"):
        return None, str(
            body.get("note")
            or "The loaded model cannot be split into per-field weights, so there is no ranking."
        )
    return list(body.get("features") or []), None


def reason_rows(result: dict) -> list[dict]:
    """The strongest reasons, with the labels the page uses."""
    contributions = result.get("contributions") or []
    rows = []
    for item in contributions[:TOP_REASONS]:
        feature = str(item["feature"])
        field = FIELDS.get(feature)
        label = field.label if field else feature.replace("_", " ").capitalize()
        direction = str(item.get("direction", "neutral"))
        rows.append(
            {
                "label": f"{label}: {format_value(item.get('value'))}",
                "contribution": float(item["contribution"]),
                "effect": EFFECT_WORDS.get(direction, "no effect"),
            }
        )
    return rows


def draw_reasons(rows: list[dict]) -> None:
    """Draw the top reasons as a horizontal bar chart, largest first."""
    frame = pd.DataFrame(rows)
    # The rows arrive largest share first, and this sort puts that first row at
    # the top of the chart.
    order = list(frame["label"])

    # The axis is the data's own span plus a little air, so the longest bar does not
    # touch the edge. Zero stays inside the domain because a signed bar is read
    # from the zero line.
    shares = [float(value) for value in frame["contribution"]]
    low = min(min(shares), 0.0)
    high = max(max(shares), 0.0)
    padding = max(high - low, 1e-6) * 0.06
    bars = alt.Chart(frame).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X(
            "contribution:Q",
            title="Push on this order's risk score",
            scale=alt.Scale(domain=[low - padding, high + padding], zero=False),
        ),
        y=alt.Y(
            "label:N",
            sort=order,
            title=None,
            # Without this, Vega-Lite cuts long field names off with an ellipsis.
            axis=alt.Axis(labelLimit=360, labelFontSize=12, labelPadding=10),
        ),
        color=alt.Color(
            "effect:N",
            scale=alt.Scale(
                domain=list(EFFECT_COLOURS), range=list(EFFECT_COLOURS.values())
            ),
            legend=alt.Legend(title=None, orient="top"),
        ),
        tooltip=[
            alt.Tooltip("label:N", title="Field"),
            alt.Tooltip("contribution:Q", title="Share of the score", format="+.4f"),
        ],
    )
    zero_line = alt.Chart(pd.DataFrame({"zero": [0.0]})).mark_rule(
        color="#6b7280", strokeDash=[4, 3]
    ).encode(x="zero:Q")

    st.altair_chart((bars + zero_line).properties(height=40 + 42 * len(rows)), **stretch())
    st.caption(
        "Each bar is one field's exact share of the model's score: the longer the bar, "
        "the more that field moved this order. Bars to the right raised the risk, bars "
        "to the left lowered it."
    )


def draw_all_shares(result: dict) -> None:
    """Every feature's share, in a table, for anyone who wants the whole list."""
    contributions = result.get("contributions") or []
    if not contributions:
        return
    table = pd.DataFrame(
        [
            {
                "Field": FIELDS[item["feature"]].label
                if item["feature"] in FIELDS
                else str(item["feature"]).replace("_", " ").capitalize(),
                "Value": format_value(item.get("value")),
                "Share of the score": round(float(item["contribution"]), 4),
                "Effect": EFFECT_WORDS.get(str(item.get("direction")), "no effect"),
            }
            for item in contributions
        ]
    )
    with st.expander(f"All {len(contributions)} fields, with their exact shares"):
        st.dataframe(table, hide_index=True, **stretch())
        st.caption(
            "Shares are in logit units and add up exactly. Positive shares pushed this "
            "order toward the flagged class, negative shares pushed it away."
        )


def draw_order_summary(values: dict) -> None:
    """Show the order as it was scored, compactly."""
    names = [name for _, group in GROUPS for name in group]
    with st.container(border=True):
        columns = st.columns(3)
        for position, name in enumerate(names):
            field = FIELDS.get(name)
            label = field.label if field else name.replace("_", " ").capitalize()
            columns[position % 3].markdown(
                f"**{label}**  \n{format_value(values.get(name))}"
            )


def render_result(result: dict, values: dict) -> None:
    """Render one scored order: the verdict, the reasons, the order, the reading."""
    score = float(result["score"])
    threshold = float(result["threshold"])
    label = result.get("label") or "the flagged class"
    flagged = bool(result["decision"])

    if flagged:
        verdict_card(f"High risk: the model flags this order as {label}.", True)
    else:
        verdict_card(f"Low risk: the model does not flag this order as {label}.", False)

    metric_cards(
        [
            ("Risk score", f"{score:.1%}"),
            ("Decision threshold", f"{threshold:.4f}"),
            ("Decision", "Flagged" if flagged else "Not flagged"),
        ]
    )

    st.caption(
        "The score ranks orders by risk. It is not a calibrated probability that this "
        "order arrives late."
    )

    st.divider()
    st.subheader("Why this score")
    rows = reason_rows(result)
    if rows:
        draw_reasons(rows)
        intercept = result.get("intercept")
        logit = result.get("logit")
        if intercept is not None and logit is not None:
            st.caption(
                f"The model starts from a baseline of {float(intercept):+.4f}. All 18 "
                f"shares together, added to that baseline, give the logit "
                f"{float(logit):+.4f}, which is exactly the {score:.1%} score above."
            )
        draw_all_shares(result)
    elif result.get("explanation_note"):
        plain_line(result["explanation_note"])
    else:
        plain_line(
            "This API version does not return per-feature reasons, so only the score "
            "is shown. The reasons come from the same response, so nothing here is "
            "estimated."
        )

    st.divider()
    st.subheader("The order as entered")
    draw_order_summary(values)

    st.divider()
    st.subheader("In one line")
    plain_line(result.get("reading", ""))


# ---------------------------------------------------------------------------
# Data analysis tab
# ---------------------------------------------------------------------------


def load_sample() -> tuple[pd.DataFrame | None, str | None]:
    """Read analysis_sample.csv, or say in one sentence why it cannot be read."""
    if not SAMPLE_PATH.is_file():
        return None, (
            f"There is no {SAMPLE_FILENAME} next to this app yet. Run "
            f"`python export_analysis_sample.py` from the repo root, then reload this "
            f"page."
        )
    try:
        frame = pd.read_csv(SAMPLE_PATH)
    except Exception:
        return None, (
            f"{SAMPLE_FILENAME} could not be read as a CSV. Run "
            f"`python export_analysis_sample.py` again to write it fresh."
        )
    if frame.empty:
        return None, (
            f"{SAMPLE_FILENAME} has no rows in it. Run "
            f"`python export_analysis_sample.py` again to write it fresh."
        )
    return frame, None


def late_flags(frame: pd.DataFrame) -> pd.Series | None:
    """One flag per order: 1 for Late, 0 for On-time, from whichever label column is there."""
    if "late" in frame.columns:
        return pd.to_numeric(frame["late"], errors="coerce")
    if "delivery_risk" in frame.columns:
        text = frame["delivery_risk"].astype(str).str.strip().str.lower()
        return text.map(
            {
                "late": 1.0,
                "1": 1.0,
                "true": 1.0,
                "on-time": 0.0,
                "on time": 0.0,
                "ontime": 0.0,
                "0": 0.0,
                "false": 0.0,
            }
        )
    return None


def month_labels(frame: pd.DataFrame) -> pd.Series | None:
    """The purchase month of each order as a sortable label, or None without a date.

    Deliberately not the `purchase_month` feature: that one is the calendar month
    as a number from 1 to 12, and grouping three years of orders by it would mix
    March 2017 with March 2018.
    """
    if "purchase_period" in frame.columns:
        periods = frame["purchase_period"].astype(str).str.strip()
        if periods.notna().any():
            return periods
    if "purchase_date" in frame.columns:
        parsed = pd.to_datetime(frame["purchase_date"], errors="coerce")
        if parsed.notna().any():
            return parsed.dt.strftime("%Y-%m")
    return None


def days_column(frame: pd.DataFrame) -> tuple[str | None, str]:
    """Which column holds delivery days, and how to describe it on the page.

    A sample that carries the real delivery time uses it. The reduced feature set
    does not, so the promised window is the honest second choice, and the labels
    say which one is being shown.
    """
    if "delivery_days" in frame.columns:
        return "delivery_days", "delivery days"
    if "estimated_delivery_days" in frame.columns:
        return "estimated_delivery_days", "promised delivery days"
    return None, "delivery days"


def rank_auc(labels: pd.Series, scores: pd.Series) -> float | None:
    """Area under the ROC curve, from ranks, so no extra package is needed.

    Ties in the scores share an average rank, which is what makes this agree with
    the usual AUC on a small sample.
    """
    frame = pd.DataFrame({"y": labels, "s": scores}).dropna()
    positives = int((frame["y"] == 1).sum())
    negatives = int((frame["y"] == 0).sum())
    if positives == 0 or negatives == 0:
        return None
    ranks = frame["s"].rank(method="average")
    auc = (ranks[frame["y"] == 1].sum() - positives * (positives + 1) / 2.0) / (
        positives * negatives
    )
    return float(auc)


def average_precision(labels: pd.Series, scores: pd.Series) -> float | None:
    """Average precision: the share of correct flags at every late order, averaged.

    Orders that share a score are one step, because no threshold can separate
    them; that is what keeps this number equal to the usual definition on a
    sample where the scores were rounded for the CSV.
    """
    frame = pd.DataFrame({"y": labels, "s": scores}).dropna()
    positives = int((frame["y"] == 1).sum())
    if positives == 0:
        return None
    steps = (
        frame.groupby("s", sort=False)
        .agg(hits=("y", "sum"), total=("y", "size"))
        .sort_index(ascending=False)
    )
    true_positives = steps["hits"].cumsum()
    flagged = steps["total"].cumsum()
    precision = true_positives / flagged
    return float((precision * (steps["hits"] / positives)).sum())


def draw_kpis(view: pd.DataFrame, days: str | None, days_label: str) -> None:
    """The three headline numbers for whatever the filters selected."""
    orders = len(view)
    late_rate = float(view["late"].mean()) if orders else 0.0
    items = [
        ("Orders", f"{orders:,}"),
        ("Late rate", f"{late_rate:.1%}"),
        (
            f"Mean {days_label}",
            f"{view[days].mean():.1f}" if days is not None else "not in sample",
        ),
    ]
    metric_cards(items)
    st.caption(
        "Late rate is the share of these orders that arrived after the promised date. "
        f"Mean {days_label} averages the "
        + ("delivered days" if days == "delivery_days" else "window promised at checkout")
        + "."
    )


def draw_late_rate_by_month(view: pd.DataFrame) -> None:
    """Late rate for each purchase month, with the value on every bar."""
    table = (
        view.groupby("month", as_index=False)
        .agg(orders=("late", "size"), late_rate=("late", "mean"))
        .sort_values("month")
    )
    top = float(table["late_rate"].max()) if not table.empty else 0.1
    overall = float(view["late"].mean())
    base = alt.Chart(table).encode(
        x=alt.X("month:N", title="Purchase month", axis=alt.Axis(labelAngle=-45)),
        y=alt.Y(
            "late_rate:Q",
            title="Late rate",
            axis=alt.Axis(format="%"),
            scale=alt.Scale(domain=[0, max(top, overall) * 1.25]),
        ),
    )
    bars = base.mark_bar(color=ONTIME_COLOUR, cornerRadiusEnd=3).encode(
        tooltip=[
            alt.Tooltip("month:N", title="Month"),
            alt.Tooltip("orders:Q", title="Orders"),
            alt.Tooltip("late_rate:Q", title="Late rate", format=".1%"),
        ]
    )
    labels = base.mark_text(dy=-8, color=AXIS_TEXT_COLOUR, fontSize=11).encode(
        text=alt.Text("late_rate:Q", format=".1%")
    )
    reference = (
        alt.Chart(pd.DataFrame({"overall": [overall]}))
        .mark_rule(color=NEUTRAL_COLOUR, strokeDash=[5, 4], strokeWidth=1.5)
        .encode(y="overall:Q")
    )
    # A label on every bar needs a wide enough bar: past about a dozen months the
    # numbers collide, so the axis and the tooltip carry them instead.
    chart = bars + labels if len(table) <= 12 else bars
    st.altair_chart((chart + reference).properties(height=280), **stretch())
    st.caption(
        "One series, so the bars carry the accent colour rather than the late red: "
        f"the dashed line is the overall late rate for this selection, {overall:.1%}. "
        "Each month is read against its own order count, which is in the tooltip."
    )


def draw_class_split(view: pd.DataFrame) -> None:
    """Late against on-time, as a ring, in the app's red and green."""
    counts = (
        view["status"].value_counts().rename_axis("status").reset_index(name="orders")
    )
    colours = alt.Scale(domain=list(CLASS_COLOURS), range=list(CLASS_COLOURS.values()))
    try:
        ring = (
            alt.Chart(counts)
            .mark_arc(innerRadius=72, outerRadius=112, stroke="#ffffff", strokeWidth=2)
            .encode(
                theta=alt.Theta("orders:Q"),
                color=alt.Color(
                    "status:N", scale=colours, legend=alt.Legend(title=None, orient="bottom")
                ),
                tooltip=[
                    alt.Tooltip("status:N", title="Outcome"),
                    alt.Tooltip("orders:Q", title="Orders"),
                ],
            )
        )
        st.altair_chart(ring.properties(height=280), **stretch())
    except (AttributeError, TypeError):
        # An Altair without arc marks: one stacked bar says the same thing, and a
        # chart that cannot be drawn must not become a traceback on the page.
        fallback = (
            alt.Chart(counts)
            .mark_bar()
            .encode(
                x=alt.X("orders:Q", title="Orders", stack="zero"),
                y=alt.Y("status:N", title=None),
                color=alt.Color("status:N", scale=colours, legend=None),
                tooltip=[
                    alt.Tooltip("status:N", title="Outcome"),
                    alt.Tooltip("orders:Q", title="Orders"),
                ],
            )
        )
        st.altair_chart(fallback.properties(height=140), **stretch())
    late = int((view["late"] == 1).sum())
    st.caption(
        f"{late:,} late and {len(view) - late:,} on-time of {len(view):,} orders. "
        "The split is uneven by nature: most orders do arrive on time."
    )


def draw_late_rate_by_state(view: pd.DataFrame) -> None:
    """Late rate per customer state, highest first, as one bar per state.

    Horizontal, because there are 27 state codes: laid out across a narrow column
    the codes collide, and this way every state keeps a readable label.
    """
    table = (
        view.groupby("customer_state", as_index=False)
        .agg(orders=("late", "size"), late_rate=("late", "mean"))
        .sort_values(["late_rate", "orders"], ascending=[False, False])
    )
    overall = float(view["late"].mean())
    table["side"] = [
        "Above the overall rate" if rate >= overall else "Below the overall rate"
        for rate in table["late_rate"]
    ]
    order = list(table["customer_state"])
    bars = alt.Chart(table).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y(
            "customer_state:N",
            sort=order,
            title=None,
            axis=alt.Axis(labelFontSize=11, labelPadding=6, ticks=False),
        ),
        x=alt.X(
            "late_rate:Q",
            title="Late rate",
            axis=alt.Axis(format="%"),
            scale=alt.Scale(domain=[0, max(float(table["late_rate"].max()), overall) * 1.12]),
        ),
        color=alt.Color(
            "side:N",
            scale=alt.Scale(
                domain=["Above the overall rate", "Below the overall rate"],
                range=[LATE_COLOUR, ONTIME_COLOUR],
            ),
            legend=alt.Legend(title=None, orient="bottom"),
        ),
        tooltip=[
            alt.Tooltip("customer_state:N", title="State"),
            alt.Tooltip("orders:Q", title="Orders"),
            alt.Tooltip("late_rate:Q", title="Late rate", format=".1%"),
            alt.Tooltip("side:N", title="Against the overall rate"),
        ],
    )
    # The bars run horizontally, so the reference line is vertical: same line, same
    # meaning, drawn along the axis the rates are read on.
    reference = (
        alt.Chart(pd.DataFrame({"overall": [overall]}))
        .mark_rule(color=NEUTRAL_COLOUR, strokeDash=[5, 4], strokeWidth=1.5)
        .encode(x="overall:Q")
    )
    st.altair_chart(
        (bars + reference).properties(height=max(240, 12 * len(table) + 60)), **stretch()
    )
    st.caption(
        "Every state, highest late rate first. A bar is red when that state's late "
        "rate is above the overall rate for this selection and teal when it is below; "
        f"the dashed line is that overall rate, {overall:.1%}. A state with few orders "
        "can sit high on a handful of late deliveries, so the order count in the "
        "tooltip matters as much as the bar."
    )


def draw_days_distribution(view: pd.DataFrame, days: str | None, days_label: str) -> None:
    """Two histograms side by side, Late and On-time, on one shared scale.

    Overlaid histograms read as mud where the two cross. Separating them and
    holding the bins and the y axis identical makes the shape difference the
    thing you see; a scale that differed between the panels would make the
    comparison lie, so both are set from the same numbers.
    """
    if days is None:
        plain_line(
            "This sample has no delivery-days column, so the distribution is not shown. "
            "Run `python export_analysis_sample.py` again to write it."
        )
        return

    series = view[days].dropna()
    if series.empty:
        plain_line("This selection has no delivery-days values, so the distribution is not shown.")
        return

    low = float(series.min())
    high = float(series.max())
    if high <= low:
        high = low + 1.0
    step = max(1.0, float(round((high - low) / 22.0)) or 1.0)

    # The tallest bin across both outcomes sets the shared y axis.
    bins = pd.interval_range(start=low, end=high + step, freq=step, closed="left")
    bucket = pd.cut(view[days], bins=bins)
    counts = view.groupby([bucket, "status"], observed=True).size()
    tallest = float(counts.max()) if len(counts) else 1.0

    panels = st.columns(2)
    for panel, label in zip(panels, ("Late", "On-time")):
        subset = view[view["status"] == label].dropna(subset=[days])
        with panel:
            st.markdown(f"**{label}** · {len(subset):,} orders")
            if subset.empty:
                st.caption("No orders of this outcome in the selection.")
                continue
            chart = (
                alt.Chart(subset)
                .mark_bar(color=CLASS_COLOURS[label], binSpacing=0)
                .encode(
                    x=alt.X(
                        f"{days}:Q",
                        bin=alt.Bin(extent=[low, high], step=step),
                        title=days_label.capitalize(),
                        scale=alt.Scale(domain=[low, high]),
                    ),
                    y=alt.Y(
                        "count():Q",
                        title="Orders",
                        scale=alt.Scale(domain=[0, tallest * 1.08]),
                    ),
                    tooltip=[
                        alt.Tooltip(f"{days}:Q", bin=alt.Bin(extent=[low, high], step=step), title="Days"),
                        alt.Tooltip("count():Q", title="Orders"),
                    ],
                )
            )
            st.altair_chart(chart.properties(height=250), **stretch())
    st.caption(
        "The same bins and the same vertical scale on both panels, so the two shapes "
        "can be compared directly: the further right a panel's mass sits, the longer "
        "the window those orders were promised."
    )


def draw_importance() -> None:
    """The model's own ranking of the 18 fields, from GET /importance."""
    ranking, problem = request_importance()
    if problem:
        plain_line(problem)
        return
    if not ranking:
        plain_line("The API returned an empty field ranking, so there is nothing to draw.")
        return

    rows = ranking[:TOP_IMPORTANCE]
    table = pd.DataFrame(
        [
            {
                "Field": field_label(str(row["feature"])),
                "Weight": float(row["importance"]),
                "Effect": IMPORTANCE_WORDS.get(str(row.get("direction")), "mixed direction"),
                "Columns": int(row.get("columns") or 1),
            }
            for row in rows
        ]
    )
    order = list(table["Field"])
    bars = alt.Chart(table).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("Weight:Q", title="Sum of absolute model coefficients"),
        y=alt.Y(
            "Field:N",
            sort=order,
            title=None,
            axis=alt.Axis(labelLimit=320, labelFontSize=12, labelPadding=10),
        ),
        color=alt.Color(
            "Effect:N",
            scale=alt.Scale(
                domain=list(IMPORTANCE_COLOURS), range=list(IMPORTANCE_COLOURS.values())
            ),
            legend=alt.Legend(title=None, orient="top"),
        ),
        tooltip=[
            alt.Tooltip("Field:N", title="Field"),
            alt.Tooltip("Weight:Q", title="Weight", format=".4f"),
            alt.Tooltip("Effect:N", title="Direction"),
            alt.Tooltip("Columns:Q", title="Model columns behind it"),
        ],
    )
    st.altair_chart(bars.properties(height=40 + 34 * len(rows)), **stretch())
    st.caption(
        "The model's own weights, not an estimate: each bar is the sum of the absolute "
        "coefficients the fitted logistic regression gives that field's columns. Every "
        "column is standardised before the model sees it, so the weights are comparable "
        "between fields. Customer state is one bar that adds up its state indicators, "
        "which is why it carries a mixed direction rather than one colour."
    )


def draw_performance_by_month(view: pd.DataFrame) -> None:
    """How well the saved model ranks orders in each month, when scores are present."""
    if "late_probability" not in view.columns:
        plain_line(
            "This sample carries no model scores, so performance by month is not shown. "
            "Run `python export_analysis_sample.py` again with models/final_pipeline.joblib "
            "in place to add them."
        )
        return

    scores = pd.to_numeric(view["late_probability"], errors="coerce")
    rows = []
    for month, group in view.groupby("month"):
        flags = group["late"]
        month_scores = scores.loc[group.index]
        if len(group) < 30 or flags.nunique() < 2:
            continue
        auc = rank_auc(flags, month_scores)
        ap = average_precision(flags, month_scores)
        if auc is None or ap is None:
            continue
        rows.append(
            {
                "month": month,
                "orders": len(group),
                "AUC": auc,
                "Average precision": ap,
                "late_rate": float(flags.mean()),
            }
        )

    if not rows:
        plain_line(
            "No month in this selection has both outcomes and enough orders to measure "
            "performance, so there is nothing to plot."
        )
        return

    table = pd.DataFrame(rows).sort_values("month")
    long = table.melt(
        id_vars=["month", "orders", "late_rate"],
        value_vars=["AUC", "Average precision"],
        var_name="Metric",
        value_name="score",
    )
    lines = (
        alt.Chart(long)
        .mark_line(point=alt.OverlayMarkDef(size=60), strokeWidth=2.5)
        .encode(
            x=alt.X("month:N", title="Purchase month", axis=alt.Axis(labelAngle=-45)),
            y=alt.Y(
                "score:Q",
                title="Score",
                scale=alt.Scale(domain=[0, 1]),
            ),
            color=alt.Color(
                "Metric:N",
                scale=alt.Scale(
                    domain=list(METRIC_COLOURS), range=list(METRIC_COLOURS.values())
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("month:N", title="Month"),
                alt.Tooltip("Metric:N", title="Metric"),
                alt.Tooltip("score:Q", title="Value", format=".3f"),
                alt.Tooltip("orders:Q", title="Orders"),
                alt.Tooltip("late_rate:Q", title="Late rate", format=".1%"),
            ],
        )
    )
    chance = (
        alt.Chart(pd.DataFrame({"y": [0.5]}))
        .mark_rule(color=NEUTRAL_COLOUR, strokeDash=[4, 3])
        .encode(y="y:Q")
    )
    st.altair_chart((lines + chance).properties(height=300), **stretch())
    st.caption(
        "AUC and average precision of the saved model in each month, computed from the "
        "scores in the sample. The dashed line is 0.5: AUC at that line is no better "
        "than guessing. Average precision should be read against the month's own late "
        "rate, in the tooltip, because a rare class lowers it."
    )


def render_analysis() -> None:
    """The Data analysis tab: filters, headline numbers, then the charts."""
    frame, problem = load_sample()
    if problem:
        plain_line(problem)
        return

    flags = late_flags(frame)
    if flags is None:
        plain_line(
            f"{SAMPLE_FILENAME} has no target column this page can read (it looks for "
            f"`late` or `delivery_risk`), so the analysis cannot start. Run "
            f"`python export_analysis_sample.py` again to write it fresh."
        )
        return

    missing = [name for name in FEATURE_NAMES if name not in frame.columns]
    if missing:
        plain_line(
            f"{SAMPLE_FILENAME} is missing {len(missing)} of the 18 fields "
            f"({', '.join(missing)}), so the analysis cannot start. Run "
            f"`python export_analysis_sample.py` again to write it fresh."
        )
        return

    frame = frame.copy()
    frame["late"] = flags
    frame = frame.dropna(subset=["late"])
    if frame.empty:
        plain_line(
            f"{SAMPLE_FILENAME} has no row with a readable target, so the analysis "
            f"cannot start. Run `python export_analysis_sample.py` again."
        )
        return
    frame["status"] = frame["late"].map({1.0: "Late", 0.0: "On-time"})

    months = month_labels(frame)
    if months is not None:
        frame["month"] = months

    st.subheader("What drives late delivery")
    st.caption(
        f"Read from {SAMPLE_FILENAME}: {len(frame):,} orders sampled from the prepared "
        f"training and validation splits. The two filters below change every number "
        f"and chart on this tab."
    )

    # The filters live here, in the tab body, not in the sidebar: with st.tabs both
    # tabs render at once, so a sidebar filter would sit on screen doing nothing
    # while the score tab is open.
    filter_left, filter_right = st.columns((3, 2))
    view = frame
    with filter_left:
        if "month" in frame.columns:
            options = sorted(frame["month"].dropna().unique())
            if len(options) > 1:
                chosen = st.select_slider(
                    "Purchase months",
                    options=options,
                    value=(options[0], options[-1]),
                    key="filter_months",
                    help="Keep orders placed in this range of months.",
                )
                view = view[view["month"].between(chosen[0], chosen[1])]
            else:
                st.caption(f"Every order in the sample is from {options[0]}.")
        else:
            st.caption(
                "This sample has no purchase date, so the month filter is off. Run "
                "`python export_analysis_sample.py` again to write it with dates."
            )
    with filter_right:
        states_present = sorted(frame["customer_state"].dropna().astype(str).unique())
        chosen_states = st.multiselect(
            "Customer states",
            options=states_present,
            default=states_present,
            key="filter_states",
            help="Leave all selected to keep every state.",
        )
    view = view[view["customer_state"].astype(str).isin(chosen_states)]

    if view.empty:
        plain_line(
            "No orders match these filters. Widen the month range, or add a customer "
            "state back, in the two filters above."
        )
        return

    days, days_label = days_column(view)
    eyebrow("Overview")
    draw_kpis(view, days, days_label)

    if "month" in view.columns:
        left, right = st.columns((3, 2))
        with left:
            st.subheader("Late rate by month")
            draw_late_rate_by_month(view)
        with right:
            st.subheader("Late and on-time")
            draw_class_split(view)
    else:
        st.subheader("Late and on-time")
        draw_class_split(view)

    left, right = st.columns((3, 2))
    with left:
        st.subheader("Delivery days by outcome")
        draw_days_distribution(view, days, days_label)
    with right:
        st.subheader("Late rate by customer state")
        draw_late_rate_by_state(view)

    eyebrow("Drivers")
    st.subheader("The fields the model leans on most")
    draw_importance()

    if "month" in view.columns:
        st.subheader("Model performance by month")
        draw_performance_by_month(view)


# ---------------------------------------------------------------------------
# The two tabs
# ---------------------------------------------------------------------------


def render_score_tab() -> None:
    """The scoring page, unchanged: the form, then the result panel."""
    health = check_health()
    if health is None:
        return

    status = f"API ready · model: {health.get('model_name')} · threshold: {health.get('threshold')}"
    if health.get("explanations_available") is False:
        status += " · per-feature reasons unavailable for this model"
    st.caption(status)

    with st.form("order"):
        st.subheader("The order")
        values: dict = {}
        for title, names in GROUPS:
            st.markdown(f"**{title}**")
            columns = st.columns(3)
            for position, name in enumerate(names):
                with columns[position % 3]:
                    values[name] = render_input(name, FIELDS[name])
        submitted = st.form_submit_button("Score this order", type="primary")

    if submitted:
        # A rejected order must not leave the previous order's result on screen,
        # so the stored result is replaced, not kept.
        st.session_state["result"] = request_score(values)
        st.session_state["values"] = dict(values)

    st.divider()
    st.header("Result")
    result = st.session_state.get("result")
    if result is None:
        plain_line("Score the order to see its risk and the reasons behind it.")
        return
    render_result(result, st.session_state.get("values") or values)


def main() -> None:
    st.set_page_config(
        page_title="DeliverIQ: delivery risk",
        page_icon="📦",
        layout="wide",
    )
    inject_style()
    st.title("DeliverIQ: delivery risk dashboard")
    st.caption(
        "Score one order as it looks right after payment approval, then read what "
        "drives late delivery across the orders the model was built from."
    )

    score_tab, analysis_tab = st.tabs(["Score an order", "Data analysis"])
    with score_tab:
        render_score_tab()
    with analysis_tab:
        render_analysis()


main()
