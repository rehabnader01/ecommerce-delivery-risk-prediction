# Serving the model

The trained pipeline is served by a small FastAPI app: a JSON endpoint for
scoring, and a one-page form for clicking through a single order. All
preprocessing (imputation, scaling, one-hot encoding of `customer_state`)
lives inside `models/final_pipeline.joblib`, so the app passes the 18 raw
values straight to the pipeline and reads the probability back.

Each score comes back with its reasons: the exact share of the model's logit
that each of the 18 fields contributed to that particular order. Those shares
are arithmetic on the fitted coefficients, not an approximation, and the app
checks on every request that they add back up to the score it returns.

## Install

`scikit-learn`, `pandas` and `joblib` are already there from training. The
serving side needs:

```bash
pip install fastapi uvicorn jinja2 python-multipart numpy
pip install pytest httpx          # only for running the tests
```

`python-multipart` is what lets FastAPI read the HTML form; without it the
form submit fails.

Tested with Python 3.10.12, fastapi 0.162.5, pydantic 2.14.4, uvicorn 0.54.0,
starlette 1.7.0, jinja2 3.1.6, scikit-learn 1.7.2 and pandas 2.3.3. Nothing is
pinned here, so your installed versions can differ; if you are on a FastAPI
older than about 0.108, upgrade it, because the template call uses the newer
request-first signature.

## Run

From the repo root (the folder that holds `app.py`):

```bash
uvicorn app:app --reload
```

Then open <http://127.0.0.1:8000/> for the form, and
<http://127.0.0.1:8000/docs> for the generated API docs.

Paths are resolved from `app.py` itself, so the process can be started from
anywhere as long as `app:app` can be imported. Both model files must exist:

- `models/final_pipeline.joblib`
- `models/model_metadata.json`

If either is missing, or the metadata does not match the pipeline, the app
refuses to start and prints what is wrong. It loads the model once at
startup, not per request.

## Endpoints

### `GET /health`

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_name": "Logistic Regression (class_weight balanced)",
  "threshold": 0.5961,
  "explanations_available": true
}
```

The model name and threshold come from `model_metadata.json`.
`explanations_available` is true when the loaded pipeline is one whose score
can be split into per-field shares (see below); it turns false if a different
artifact, such as a random forest, is put in `models/`.

### `POST /predict`

Takes JSON with exactly the 18 features, in any order:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "item_count": 1, "unique_products": 1, "unique_sellers": 1,
    "unique_categories": 1, "total_price": 129.90, "total_freight_value": 15.10,
    "total_product_weight": 850.0, "average_product_weight": 850.0,
    "total_product_volume": 9000.0, "average_product_volume": 9000.0,
    "seller_states": 1, "purchase_hour": 14, "purchase_day_of_week": 2,
    "purchase_month": 6, "purchase_day": 15, "approval_delay_minutes": 45.0,
    "estimated_delivery_days": 12.0, "customer_state": "SP"
  }'
```

```json
{
  "score": 0.18564347723327884,
  "threshold": 0.5961,
  "decision": false,
  "label": "late delivery risk",
  "reading": "18.6% risk score, below the 0.5961 threshold, so the model does not flag this order as late delivery risk.",
  "contributions": [
    {"feature": "estimated_delivery_days", "value": 12.0, "contribution": -0.6331, "direction": "decreases"},
    {"feature": "customer_state", "value": "SP", "contribution": -0.4042, "direction": "decreases"}
  ],
  "intercept": 0.5028,
  "logit": -1.3454
}
```

- `score` is the pipeline's `predict_proba` for the positive class, 0 to 1.
- `decision` is `true` when `score` is at or above the threshold.
- `threshold` is read from the metadata, not hard-coded.
- `contributions` lists all 18 fields, largest absolute share first. The
  numbers are shortened here; the real response carries the full float.
- `intercept` is the model's starting point, and `logit` is the linear score
  behind `score`.

Bad input gets a 422 with the offending field named, never a 500: a missing
field, an extra field, `purchase_hour` outside 0-23, a negative price, a
`customer_state` that is not one of the 27 codes.

### What the explanation means

The pipeline's last step is a logistic regression, so the model's decision is
a weighted sum:

```
logit = intercept + sum over features of (coefficient * transformed value)
score = 1 / (1 + exp(-logit))
```

The app applies every pipeline step except that last one, multiplies the
result by the fitted coefficients, and reports each field's product. The
one-hot block for `customer_state` is summed back into that single field, so
the answer is stated in the 18 values that were typed, not in 27 dummy
columns.

Two consequences worth knowing:

- The shares are exact. `sum(contribution) + intercept` equals `logit` to
  floating-point precision, and `score` is the sigmoid of that `logit`. The
  app checks the identity on every request, against the score the pipeline
  itself produced, and refuses to show shares that miss by more than `1e-9`.
- `direction` is `increases` when the share pushes the order toward the
  flagged class, `decreases` when it pushes away, and `neutral` for a share of
  zero.

If a different artifact is loaded and its last step is not linear (a random
forest, for example), the API does not guess: `contributions`, `intercept` and
`logit` are left out of the response entirely, and `explanation_note` says in
one sentence why. The score itself is unaffected. Callers that ignore the new
fields see exactly the response they saw before.

### `GET /importance`

The global counterpart of the per-order reasons: how much weight the fitted
model gives each of the 18 fields overall.

```json
{
  "available": true,
  "aggregation": "sum_of_absolute_coefficients",
  "features": [
    {"feature": "estimated_delivery_days", "importance": 2.0843, "direction": "increases", "columns": 1},
    {"feature": "customer_state", "importance": 1.0094, "direction": "mixed", "columns": 27}
  ],
  "note": null
}
```

- The ranking is the fitted coefficients, not an estimate: a field's weight is
  the sum of the absolute coefficients of the transformed columns it owns. For
  a field with one column that is simply its own `|coefficient|`; the one-hot
  block for `customer_state` is summed back into that single field, so the
  ranking speaks in the same 18 fields the caller types, and `columns` says how
  many model columns sit behind each bar.
- Every column is standardised before the model sees it, which is what makes the
  weights comparable between fields. The 18 weights add up exactly to the sum of
  `|coefficient|` over all the model's columns.
- `direction` is `increases` or `decreases` when the field has one column, so
  its coefficient has a sign. An encoded field has one coefficient per category
  and therefore no single direction: it is reported as `mixed`.
- Same mapping as `/predict`, same failure behaviour: if the loaded model cannot
  be split exactly, `available` is false, `features` is empty, and `note` says
  why in one sentence. Nothing in `/predict` or `/health` depends on this.

### `GET /` and `POST /`

`GET /` renders the form. Submitting it posts to `/`, which validates the
same way and re-renders the page with the score, the five strongest reasons,
and a message under each field that needs fixing. This page is the fallback
when the Streamlit dashboard is not running.

## Tests

```bash
python -m pytest tests/ -v
```

The tests use the real artifact in `models/`, so they only pass once
`models/final_pipeline.joblib` and `models/model_metadata.json` are in place.
(On very new Starlette versions the test client prints a deprecation warning
about `httpx` versus `httpx2`; it is a warning, the tests still run.)

The explanation has its own tests: that all 18 fields are present, that they
are sorted by size, that each direction matches the sign of its share, and
that the shares plus the intercept reproduce the score to `1e-9` on five
different orders.

## Metadata the app reads

`models/model_metadata.json` must provide:

| Value | Accepted keys |
| --- | --- |
| Feature order (18 names) | `features`, `feature_names`, `feature_order`, `feature_columns`, `columns` |
| Decision threshold | `threshold`, `decision_threshold`, `optimal_threshold`, `best_threshold` |
| Model name (optional) | `model_name`, `name` |
| Positive class value (required) | `target.positive_value`, must be `1` |
| Positive class name (required) | `target.positive_class`, for example `Late` |

The first key present wins. If none matches, startup stops and prints the
keys the file actually has. If the feature order in the file disagrees with
the order the pipeline was fitted on, startup also stops, so a wrong order
can never quietly produce a wrong score.

## Front end (Streamlit)

`streamlit_app.py` at the repo root is a second, separate service: a dashboard
with two tabs, "Score an order" and "Data analysis". It holds no model and does
no preprocessing. Every score, every reason and every field weight it shows
comes from the API above, over HTTP, so the page and the API can never disagree
about the model.

The two tabs share one URL and one process: `streamlit run streamlit_app.py`
still starts one app. "Score an order" is the page described below. "Data
analysis" is described in its own section, after this one.

Start the API first, then the front end. Two terminals, both in the repo
folder:

```bash
# terminal 1 - the API
uvicorn app:app --reload

# terminal 2 - the front end
streamlit run streamlit_app.py
```

Streamlit prints its own address, normally <http://127.0.0.1:8501>. Open that
for the dashboard. The API's own form at <http://127.0.0.1:8000/> still works
and shows the same score and reasons, so you can use either one.

Install the front end's dependencies once:

```bash
pip install streamlit requests altair pandas
```

`altair` comes with Streamlit already; it is listed here only so a minimal
install does not surprise you.

### The theme

`.streamlit/config.toml` holds the app's theme: the accent, the page and panel
colours, the text colour and the font. Streamlit reads it from `.streamlit/`
next to the app, so the dashboard looks the same wherever the repo is cloned.
The palette is sampled from the project's defense deck, so the demo and the
slides read as one piece of work:

| Role | Colour | What it means on the page |
| --- | --- | --- |
| Accent / primary | `#73A89A` | selection, and anything that means on-time or lowers risk |
| Danger | `#C92A33` | anything that means late or raises risk |
| Body text | `#251F21` | ordinary text |
| Page background | `#FFFFFF` | the page |
| Card surface | `#F6F5F5` | panels, and the neutral note card |
| Muted text | `#8E8A8B` | captions, footnotes, the second non-semantic series |

The two semantic colours mean the same thing in both tabs: `#C92A33` is late or
raises risk, `#73A89A` is on-time or lowers risk. Nothing else on the page uses
them, so a red or teal element never needs interpreting.

If the app is deployed, `.streamlit/config.toml` has to go up with it, or the
Space will run with Streamlit's default colours.

### The API address

The front end finds the API through one environment variable:

| Variable | Default | What it does |
| --- | --- | --- |
| `API_BASE_URL` | `http://127.0.0.1:8000` | Base URL of the API. Set it only if the API runs somewhere else, such as another port. |

The default is the API on this machine, so with the two commands above you can
leave the variable alone. To point it at another port, in Windows Command
Prompt:

```bat
set API_BASE_URL=http://127.0.0.1:9000
streamlit run streamlit_app.py
```

In PowerShell, in one line:

```powershell
$env:API_BASE_URL="http://127.0.0.1:9000"; streamlit run streamlit_app.py
```

### What the page does

- On load it calls `GET /health`. If the API is not running, or it reports that
  the model did not load, the page says so in one line, names the `uvicorn`
  command to run, and shows no form. No stack trace.
- The order inputs come first, in the same five groups `schemas.py` uses:
  counts; money and size; when the order was placed; fulfilment timing;
  geography. It opens on one ordinary single-item order, and `customer_state`
  is a dropdown of the 27 codes.
- Submitting the order puts a results panel below the inputs:
  - the risk score and the threshold as large numbers, with the decision
    spelled out above them;
  - the five strongest reasons as a horizontal bar chart, one bar per field,
    longest first, coloured red for fields that raised the risk and green for
    fields that lowered it, with the value that was entered in each label;
  - a line with the model's baseline and the resulting logit, so the arithmetic
    is visible on the page;
  - the order as it was entered, in three columns;
  - the reading sentence the API returns.
- An expander under the chart lists all 18 fields with their exact shares, for
  anyone who wants the whole decomposition rather than the top five.
- A 422 comes back as a two-column table: the field the API rejected, and the
  reason it gave. A dropped connection is reported separately, as a connection
  problem rather than a bad value.
- If the loaded model cannot be explained, the panel says so in one sentence
  instead of drawing a chart, and the score is still shown.

Nothing is shared between the two files: the page does not import `app.py` or
`schemas.py`, and it never reads `models/`.

## The Data analysis tab

The second tab answers a different question from the first. "Score an order"
takes one order and explains it; "Data analysis" takes the orders the model was
built from and shows what drives late delivery across them.

It reads `analysis_sample.csv`, a small sample of the prepared splits, from the
same folder as `streamlit_app.py`. It does not read `data/` at run time, so the
tab starts in a second and works with the repository's data folders absent.

### What it shows

- Two filters at the top of the tab, above the headline cards: a purchase-month
  range, and a customer-state multiselect. Both filter every number and every
  chart on the tab. They live in the tab body rather than the sidebar because
  both tabs render at once, so a sidebar filter would sit on screen doing
  nothing while the score tab is open.
- Three headline cards: the number of orders, the late rate, and the mean
  promised delivery window in days.
- Late rate by purchase month in the accent colour, because it is one series
  rather than a late-versus-on-time split, with a dashed line at the overall
  late rate for the current selection.
- The late and on-time split as a ring, in the two semantic colours.
- Late rate per customer state, one bar per state, highest first, red above the
  overall late rate and teal below it, with that rate drawn as a dashed line.
- The delivery-days distribution as two histograms side by side, Late and
  On-time, on identical bins and an identical vertical scale, so the shape
  difference is visible rather than inferred.
- The ten fields the model leans on most, from `GET /importance`, with the
  model's own weights rather than an estimate.
- Model performance by month, when the sample carries the model's scores: AUC
  and average precision per month, computed on the page from the sample's own
  rows. No extra package is needed for that.

Delivery days here are the promised window, `estimated_delivery_days`, because
that is the only delivery-days column in the 18 features: the actual delivery
date is not part of the prediction point. The labels say "promised" wherever
that distinction matters. If a sample ever carries a real `delivery_days`
column, the page uses it and says "delivery days" instead.

### Making the sample

Run this once, from the repo root, with the project's virtual environment
active:

```powershell
.\.venv\Scripts\python.exe export_analysis_sample.py
```

It reads `data/processed/splits/` and `data/processed/delivery_risk_features.csv`,
takes about 3000 orders spread across the months, and writes
`analysis_sample.csv` next to itself, around 320 KB. It prints the row count,
the file size and the late rate, so the run is visible rather than assumed.

What it does, in order:

- Reads `X_train`, `y_train`, `X_validation`, `y_validation`. **The held-out
  test split is never opened**: this is a dashboard sample, and the test
  partition stays untouched for the final evaluation.
- Adds the purchase date of each order. It joins on `order_id` when the split
  carries one, and otherwise matches each row on its own 18 feature values
  against `delivery_risk_features.csv`. The line it prints says which path it
  used and what share of rows it matched.
- Adds the saved model's own score per row, from `models/final_pipeline.joblib`,
  so the performance chart has something to plot. If the model file is missing
  the sample is still written, without the score column, and the script says so.
- Rounds money, weights and volumes so the file stays small without changing a
  chart.

The columns are the 18 features, `purchase_date`, `purchase_period` (the
year-month the filter uses, kept separate from the `purchase_month` feature,
which is the calendar month as a number), the project's own label
`delivery_risk` with `Late` and `On-time`, the same thing as 0/1 in `late`, and
`late_probability` when the model was there.

Run it again after re-training, so the sample and the model stay in step.

### When something is missing

Each of these shows one plain line where the content would be, never a
traceback, and the other tab keeps working:

- no `analysis_sample.csv` yet, which is the state before the export is run;
- a sample missing one of the 18 fields, or a target column the page can read;
- a filter combination that selects no orders;
- an API that is not running, for the field ranking only, since every other
  chart reads the CSV.

The ranking needs the API because it is the model's coefficients. Everything
else in the tab works with `uvicorn` stopped.
