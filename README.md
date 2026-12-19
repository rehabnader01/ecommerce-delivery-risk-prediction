# DeliverIQ: E-commerce Delivery Risk Prediction

DeliverIQ scores a single e-commerce order at the moment it is approved and returns its risk of arriving later than the date promised to the customer. The score comes with the reasons behind it, field by field.

The project is a scikit-learn pipeline, a FastAPI scoring service and a Streamlit dashboard that reads its numbers from that service, all built on the Olist Brazilian e-commerce dataset. The score ranks orders by risk. It is not a calibrated probability, and the limitations section says what that means.

## The business question

A late delivery is one of the clearest ways an online store loses a customer, and by the time the parcel is late the only thing left to do is apologise. The useful moment to act is earlier: at order approval, when the store knows the items, the freight, the seller's state, the promised delivery window and the time the payment took to clear.

So the question is: given only what is known right after approval, which orders are likely to miss the promised date?

The prediction point is fixed as **after order approval, before carrier handoff**. Every feature is available at that instant, and nothing from after it enters the model. Carrier handoff timestamps, actual delivery dates and customer reviews are all excluded as inputs. The actual delivery date is used for one thing only: building the historical label.

## Dataset

The Olist Brazilian e-commerce public dataset (Kaggle, `olistbr/brazilian-ecommerce`), nine CSV tables covering orders, order items, payments, reviews, customers, sellers, products, geolocation and a category translation table.

| Table | Rows | Columns |
| --- | ---: | ---: |
| customers | 99,441 | 5 |
| geolocation | 1,000,163 | 5 |
| orders | 99,441 | 8 |
| order_items | 112,650 | 7 |
| order_payments | 103,886 | 5 |
| order_reviews | 99,224 | 7 |
| products | 32,951 | 9 |
| sellers | 3,095 | 4 |
| product_category_name_translation | 71 | 2 |

`ecommerce_delivery_risk_prediction/dataset.py` downloads these through `kagglehub` into `data/raw/`. The data folder is not in the repository (`.gitignore` excludes `/data/`), so a fresh clone has to fetch it before the notebooks can run.

### Target population

The label needs both a promised date and an actual one, so the population is restricted to delivered orders that carry both dates:

| | Orders | Share |
| --- | ---: | ---: |
| On-time | 89,936 | 93.23% |
| Late | 6,534 | 6.77% |
| **Total** | **96,470** | **100%** |

Those 96,470 orders were purchased between 2016-09-15 and 2018-08-29. Cancelled, unavailable and other non-delivered orders are outside the target, so the model learns to predict timeliness among orders that are eventually delivered, not whether an order will be delivered at all.

### How Late is defined

The actual delivery date is compared with the estimated delivery date at calendar-day level, after normalising both to dates. An order is **Late** when the actual date falls strictly after the estimated date, never on it. Early deliveries belong to **On-time**. The day-level comparison is not a shortcut: the estimated timestamps in the dataset are all recorded at `00:00:00`, so they represent expected dates rather than specific times.

At 6.77% the Late class is a small minority, which decides the metrics for everything that follows. Accuracy is useless here, because predicting On-time for every order already scores about 93%. Average Precision (the area under the precision-recall curve) is the primary metric throughout.

## The split: temporal, not random

Orders are split chronologically by purchase date, 70% of the unique dates for training, the next 15% for validation, and the latest 15% for test. All orders placed on the same date stay in the same partition, and nothing is shuffled.

| Partition | Start | End | Orders | Late orders | Late rate |
| --- | --- | --- | ---: | ---: | ---: |
| Training | 2016-09-15 | 2018-02-26 | 56,721 | 3,643 | 6.42% |
| Validation | 2018-02-27 | 2018-05-28 | 20,727 | 2,218 | 10.70% |
| Test | 2018-05-29 | 2018-08-29 | 19,022 | 673 | 3.54% |

![The chronological train, validation and test split by purchase date](reports/figures/temporal-split.png)

*The chronological train/validation/test split by purchase date.*

A random split would have been easier and wrong. The order of these orders matters: a random split lets the model train on orders placed after the ones it is scored on, and it hides the fact that delivery behaviour moves over time. It does move. Across the fourteen months the walk-forward evaluation covers, the Late rate runs from 2.79% in 2017-07 to 18.96% in 2018-03, a spread of 16.17 percentage points. Training on the past and scoring the future is the only arrangement that resembles how the model would actually be used.

The row shares differ slightly from the requested 70/15/15 because the split counts unique dates, and a date near a boundary carries every order placed on it.

One consequence is visible in the table above and worth stating plainly: the three partitions have very different Late rates (6.42%, 10.70%, 3.54%). A model tuned to look good on one of them will not automatically look good on the others, which is why model selection did not stop at the validation split.

## Features

The model takes 18 features, 17 numeric and one categorical (`customer_state`, the 27 Brazilian state codes):

| Group | Features |
| --- | --- |
| Order composition | `item_count`, `unique_products`, `unique_sellers`, `unique_categories`, `seller_states` |
| Money and size | `total_price`, `total_freight_value`, `total_product_weight`, `average_product_weight`, `total_product_volume`, `average_product_volume` |
| When it was placed | `purchase_hour`, `purchase_day_of_week`, `purchase_month`, `purchase_day` |
| Fulfilment timing | `approval_delay_minutes`, `estimated_delivery_days` |
| Geography | `customer_state` |

`estimated_delivery_days` is the promised window, counted from approval. `approval_delay_minutes` is the gap between purchase and payment approval, which is the only part of the fulfilment clock already running at the prediction point.

Two decisions are worth naming:

- **One feature was dropped on purpose.** `purchase_to_estimated_delivery_days` was available and looked useful, but `features.py` builds it from the same estimated date as the other two timing features, and it equals `estimated_delivery_days` plus `approval_delay_minutes / 1440` exactly. The measured gap from that identity is zero, so keeping all three would put an exact linear dependency in the design matrix and make the coefficients of a linear model non-identifiable. The model therefore uses the reduced set of 18 features, and the ablation in `model-training.ipynb` showed the removal cost nothing measurable in validation Average Precision (0.1899 for 18 features against 0.1896 for 19).
- **Missing values are imputed, not dropped.** 30 orders carry missing values, in two disjoint groups: 14 orders miss the approval-related fields and 16 miss product measurements. Both stay in the data and are filled inside the pipeline by the training median for numeric fields and the most frequent value for the categorical one.

Preprocessing lives inside the saved pipeline: median imputation and standardisation for the numeric features, most-frequent imputation and one-hot encoding for `customer_state`. Fitting happens on the training rows only, so imputation values, scaling statistics and the category vocabulary never see validation data.

## How the model was chosen

Model selection ran in two stages, and the second one changed the answer.

### Stage 1: six candidates on one split

Six candidates were fitted on the training split and scored on the validation split. Each model's threshold is the one that maximises F1 on validation.

| Model | Average Precision | Precision | Recall | F1 | ROC-AUC | Threshold | Train (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| catboost | 0.2064 | 0.1951 | 0.4626 | 0.2745 | 0.6776 | 0.4638 | 21.6 |
| linear_svm | 0.1902 | 0.2245 | 0.3846 | 0.2835 | 0.6524 | 0.1894 | 1.0 |
| logistic_regression | 0.1901 | 0.2217 | 0.3950 | 0.2840 | 0.6531 | 0.5961 | 0.2 |
| random_forest | 0.1887 | 0.1835 | 0.4563 | 0.2618 | 0.6460 | 0.0725 | 32.2 |
| xgboost | 0.1803 | 0.1612 | 0.5546 | 0.2498 | 0.6454 | 0.3633 | 2.4 |
| dummy | 0.1070 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.5000 | 0.1 |

CatBoost won this comparison, 0.2064 against 0.1901 for logistic regression. The dummy row is the class-prior baseline: its Average Precision of 0.1070 is exactly the Late rate in validation, which is what any model has to beat to be worth anything. The table is stored in `reports/model_comparison/`.

That result is one split, one moment in time. The Late rate in validation is 10.70% and in test 3.54%, so a single split can flatter a model that happens to suit its months.

### Stage 2: walk-forward evaluation

The same comparison was rerun as fourteen monthly walk-forward windows, from 2017-04 to 2018-05 (six earlier months were skipped). Each window trains on every order purchased strictly before the evaluation month and is scored on that month, so every score comes from a model that has never seen the future. The decision threshold is frozen at 0.60 and the test partition is not read by any cell.

| Model | Mean Average Precision | Min | Median | Max |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.1376 | 0.0462 | 0.1187 | 0.3067 |
| CatBoost | 0.1172 | 0.0357 | 0.0838 | 0.2899 |

![Precision and recall month by month at the frozen 0.60 threshold](reports/figures/walk-forward-logreg-vs-catboost.png)

*Precision and recall month by month at the frozen 0.60 threshold, logistic regression against CatBoost.*

Logistic regression won 13 of the 14 windows. CatBoost's mean Average Precision gap is -0.0204, and its widest single-window loss is 0.0899 in 2018-01. On ROC-AUC the gap is wider still: a mean of 0.6744 for logistic regression against 0.6151 for CatBoost.

The notebook also checked that this is not an artifact of the moving base rate. Average Precision tracks the month's Late rate closely (correlation 0.894 for logistic regression, 0.916 for CatBoost), while ROC-AUC moves much less with it (correlation -0.199 for logistic regression, 0.365 for CatBoost). Most of the swing in Average Precision is a prevalence effect, and within each month the comparison still holds.

A rank-average ensemble of the two models was tested on the same windows and lost to the better single model by a mean of 0.0057, with a worst window of 0.0580. It was not adopted.

### The decision

Logistic regression is the final model. The family that won the single validation split did not keep that edge once the evaluation moved through time, and the simpler, faster, fully explainable model did.

The final artifact is that family refitted on every row before the test boundary, 77,448 orders (training plus validation), on the 18 features, with the threshold frozen at 0.5961, the maximum-F1 value recorded on validation. Nothing is retuned at this step, and the imputer inside the pipeline is fitted on the same rows.

The saved pipeline reloads to exactly the predictions it made in memory: on a 2,000-row sample the maximum absolute score difference is 0.000e+00, and the feature order it expects matches the metadata file.

## Results

Validation split, 20,727 orders, Late rate 10.70%, threshold 0.5961:

| Metric | Value |
| --- | ---: |
| Average Precision | 0.1901 |
| ROC-AUC | 0.6531 |
| Precision | 0.2217 |
| Recall | 0.3950 |
| F1 | 0.2840 |

Read against the 0.1070 base rate, Average Precision of 0.1901 means the ranking carries real signal: roughly 1.8 times the 0.1070 base rate. At the 0.5961 threshold the model flags 19.1% of orders and catches 39.5% of the late ones, with 22.2% of the flagged orders actually late. Precision and recall are the honest trade here. The model is useful for prioritising attention among orders; it is not accurate enough to be the only thing deciding what to do about one.

Training environment recorded with the artifact: Python 3.12.2, scikit-learn 1.10.0, pandas 3.1.2, numpy 2.5.5, joblib 1.6.0.

## Serving

`app.py` is a FastAPI service that loads `models/final_pipeline.joblib` once at startup and refuses to start, with a printed reason, if the artifact or its metadata is missing or disagrees with the pipeline. `schemas.py` validates all 18 fields: a missing field, an extra field, `purchase_hour` outside 0-23, a negative price or an unknown state code returns a 422 that names the offending field, never a 500.

| Endpoint | What it returns |
| --- | --- |
| `GET /health` | Model name, threshold, and whether explanations are available |
| `POST /predict` | Score, decision, and each of the 18 fields' share of the logit |
| `GET /importance` | The model's global weights per field, summed back to the 18 fields |
| `GET /` and `POST /` | A one-page HTML form, as a fallback when the dashboard is not running |

### The explanation

Because the last step of the pipeline is a logistic regression, the model's decision is a weighted sum, so it can be taken apart exactly rather than approximated:

```
logit = intercept + sum over features of (coefficient * transformed value)
score = 1 / (1 + exp(-logit))
```

The service applies every pipeline step except that last one, multiplies the result by the fitted coefficients, and reports each field's product. The 27 one-hot columns behind `customer_state` are summed back into that single field, so the answer is stated in the 18 values the caller typed.

This is arithmetic on fitted coefficients, not an estimate. The shares plus the intercept equal the logit, and the sigmoid of that logit is the score the pipeline itself produced. The service checks the identity on every request and refuses to show shares that miss by more than `1e-9`; the tests check the same identity at `1e-9` on several orders far from the default one. If a different artifact with a non-linear last step is dropped into `models/`, the explanation fields are left out of the response and a note says why, and the score is unaffected.

`streamlit_app.py` is the dashboard, with two tabs. The first, "Score an order", takes one order as it looks right after approval and shows the score, the decision, the five strongest reasons as a bar chart, the full 18-field breakdown and a one-line verdict.

![The score tab: one order scored and explained](reports/figures/dashboard-score.png)

*The score tab, one order scored and explained.*

The second tab, "Data analysis", reads `analysis_sample.csv`, a sample of the prepared splits, and shows what drives late delivery across orders: late rate by month and by state, the late and on-time split, delivery-window distributions, the model's own field weights, and per-month model performance. The sample is drawn from the training and validation splits at their own late rate, so the tab shows the real mix of late and on-time orders rather than a rebalanced one, and the two filters at the top narrow every number and chart. The dashboard holds no model and does no preprocessing; every score and every weight comes from the API over HTTP, so the page and the service cannot disagree.

![The data-analysis tab](reports/figures/dashboard-analysis.png)

*The data-analysis tab.*

`deploy/` holds a container package that runs both processes in one image: uvicorn on an internal port 8000, Streamlit on the published port 7860, with `start.sh` waiting for `/health` before it starts the page and stopping the container if either process dies. Nothing is deployed at the time of writing; there is no public URL.

`SERVING.md` documents the serving layer endpoint by endpoint, including the theme, the `API_BASE_URL` variable and the data-analysis tab. `deploy/README.md` and `deploy/DEPLOY.md` cover the container.

## Repository layout

```
.
├── app.py                          FastAPI scoring service and its HTML form
├── schemas.py                      Request and response models for the API
├── streamlit_app.py                Streamlit dashboard, two tabs
├── export_analysis_sample.py       Writes analysis_sample.csv from the splits
├── analysis_sample.csv             3,000 orders the analysis tab reads
├── SERVING.md                      The serving layer, endpoint by endpoint
├── Makefile                        requirements, data, lint, format and test targets
├── pyproject.toml                  Package metadata, ruff configuration
├── requirements.txt                Training, notebook and serving dependencies
├── .gitignore                      Keeps /data/ and Python artifacts out of git
├── .streamlit/
│   └── config.toml                 Dashboard theme
├── templates/
│   └── index.html                  Jinja2 template behind the API's form
├── deploy/                         One-container package: the files the image runs
│   ├── Dockerfile                  Python 3.12 image
│   ├── start.sh                    Starts the API, waits for /health, then the page
│   ├── requirements-deploy.txt     Runtime dependencies only
│   ├── README.md                   Hugging Face Space metadata and page
│   ├── DEPLOY.md                   Deployment notes, step by step
│   ├── .dockerignore
│   ├── app.py
│   ├── schemas.py
│   ├── streamlit_app.py
│   ├── analysis_sample.csv
│   ├── .streamlit/config.toml
│   └── models/                     final_pipeline.joblib, model_metadata.json
├── docs/                           Placeholder: holds only .gitkeep
├── references/                     Placeholder: holds only .gitkeep
├── ecommerce_delivery_risk_prediction/
│   ├── __init__.py
│   ├── config.py                   Project paths and logging
│   ├── data_loader.py              Loads the nine Olist tables
│   ├── dataset.py                  Downloads the raw data through kagglehub
│   ├── features.py                 Item-level to order-level feature engineering
│   ├── preprocessing.py            Date parsing for the raw tables
│   ├── plots.py                    Template stub, unused
│   └── modeling/
│       ├── __init__.py
│       ├── model_factory.py        The six candidates, defaults and preprocessing
│       ├── train.py                Fits one named candidate and saves it
│       ├── evaluate.py             Compares candidates on the validation split
│       └── predict.py              Scores new orders with a saved pipeline
├── models/
│   ├── final_pipeline.joblib       The fitted pipeline the API loads
│   └── model_metadata.json         Features, threshold, metrics, versions
├── notebooks/                      Eight notebooks, in run order (below)
├── reports/
│   ├── figures/                    The four figures this README embeds
│   ├── model_comparison/
│   │   ├── model_comparison.csv    The six-candidate comparison table
│   │   └── model_comparison.md     The same table, with a note on each model
│   └── .gitkeep
└── tests/                          77 tests
    ├── conftest.py
    ├── test_api.py
    ├── test_model_factory.py
    ├── test_predict_validation.py
    ├── test_preprocessing.py
    ├── test_test_split_guard.py
    └── test_train_predict.py
```

The listing is the repository on `main`; placeholder `.gitkeep` files are not shown, and `data/` is not in the repository because `.gitignore` excludes it. `deploy/` is self-contained: its `app.py`, `schemas.py`, `streamlit_app.py`, `analysis_sample.csv`, `.streamlit/config.toml` and `models/` are copies of the root files the image needs, so the Dockerfile copies that one folder in.

### Notebooks, in run order

| Notebook | What it does |
| --- | --- |
| `project-eda.ipynb` | Dataset structure, data quality, table relationships, target definition |
| `feature-engineering.ipynb` | Builds the order-level feature table and the label |
| `feature-quality-audit.ipynb` | Audits the engineered features for quality, consistency and leakage |
| `modeling-preparation.ipynb` | Selects features, fixes the prediction point, makes the temporal split |
| `model-training.ipynb` | Logistic regression experiment, Full against Reduced, historical threshold |
| `model-comparison.ipynb` | The six candidates on the validation split |
| `walk-forward-evaluation.ipynb` | Fourteen monthly windows, the evaluation that changed the choice |
| `final-model.ipynb` | Refits the chosen family on train plus validation, writes `models/` |

`feature-engineering.ipynb` writes `data/processed/delivery_risk_features.csv`, and `modeling-preparation.ipynb` writes `data/processed/splits/` from it. `final-model.ipynb` is the only notebook that writes to `models/`, so the committed artifact is the one the API serves.

## Getting started (Windows)

Python 3.12 is required (`pyproject.toml` pins `~=3.12.0`), and the artifact was trained on scikit-learn 1.10.0.

```bat
git clone https://github.com/rehabnader01/ecommerce-delivery-risk-prediction.git
cd ecommerce-delivery-risk-prediction
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` includes `-e .`, so the package is installed in editable mode and `python -m ecommerce_delivery_risk_prediction...` works from anywhere inside the project.

Download the raw data (the `data/` folder is not in the repository):

```bat
.\.venv\Scripts\python.exe -m ecommerce_delivery_risk_prediction.dataset
```

It writes the nine CSVs into `data/raw/` and skips the download if they are already there. Then run the notebooks in the order listed above, from the `notebooks/` folder. The first one to need data reads `data/raw/`, and the later ones read what the earlier ones wrote. Run `export_analysis_sample.py` afterwards if you want the dashboard's analysis tab to reflect a retrained model:

```bat
.\.venv\Scripts\python.exe export_analysis_sample.py
```

Nothing above is needed just to use the API or the dashboard: the model artifact and `analysis_sample.csv` are both committed, so a fresh clone can serve scores immediately.

## Running the API and the dashboard locally

Two terminals, both in the project folder. The API first:

```bat
.\.venv\Scripts\python.exe -m uvicorn app:app --reload
```

The form is at <http://127.0.0.1:8000/> and the generated API docs at <http://127.0.0.1:8000/docs>. Then the dashboard:

```bat
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Streamlit prints its own address, normally <http://127.0.0.1:8501>. The dashboard finds the API at `http://127.0.0.1:8000` by default; set `API_BASE_URL` only if the API runs somewhere else:

```bat
set API_BASE_URL=http://127.0.0.1:9000
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

If the API is not running, the dashboard says so in one line and names the command to run, rather than showing a stack trace.

## Tests

```bat
.\.venv\Scripts\python.exe -m pytest tests -v
```

77 tests, in six files. They cover the model registry and the preprocessing families for all six candidates, the train and predict helpers, the temporal split guard (training and the model comparison both refuse a path named as test data), the request validation, and the explanation identity: that all 18 fields are present, that they are sorted by size, that each direction matches the sign of its share, and that the shares plus the intercept reproduce the score at `1e-9` on several orders.

The API tests use the real artifact in `models/`, so they only pass once `final_pipeline.joblib` and `model_metadata.json` are in place. Both are committed.

Linting uses ruff through the Makefile:

```bat
.\.venv\Scripts\python.exe -m ruff check
.\.venv\Scripts\python.exe -m ruff format --check
```

## Limitations

These are the parts of the result that should travel with the numbers.

- **There is no untouched holdout.** The test partition was opened once, in `model-training.ipynb`, at the historical threshold of 0.60, and recorded an Average Precision of 0.0595 against a Late rate of 3.54%. It is not pristine any more, so every number above is selection and stability evidence rather than a clean confirmation. Any later evaluation needs orders that post-date this period.
- **The score is a ranking signal, not a calibrated probability.** No calibration assessment (calibration curve, Brier score) has been run, so a score of 0.60 does not mean a 60% chance of a late delivery.
- **The threshold is not a business optimum.** 0.5961 maximises F1 on validation. Choosing an operating point that minimises cost needs the relative cost of a false positive and a false negative, which is a business decision, not a modelling one.
- **Only delivered orders are modelled.** Cancelled and unavailable orders are outside the target population, so nothing here predicts whether an order will be delivered at all.
- **One market, one stretch of time.** Fourteen walk-forward windows bound what this model has done on Brazilian e-commerce orders from 2016 to 2018. They do not establish what it can do elsewhere or later.
- **Two inputs drift.** In the walk-forward audit, `estimated_delivery_days` and `approval_delay_minutes` had median KS statistics of 0.159 and 0.155 against their own training window, crossing the 0.10 flag in 12 and 11 of 14 months. The drift is measured per feature and does not explain why the delivery window itself moves.
- **It is one untuned family.** Logistic regression at registry defaults, never tuned. Tuning is the obvious next step, and it would change the numbers above.

## Further documentation

- `SERVING.md`: the API, the explanation, the dashboard, the theme and the analysis tab.
- `deploy/README.md`, `deploy/DEPLOY.md`: the one-container deployment package.
- `reports/model_comparison/model_comparison.md`: the six-candidate comparison, with a note on each model's scoring scale.
- The notebooks: each one records its own method, its outputs and its findings, including the walk-forward drift tables.
