# 📦 DeliverIQ: E-commerce Delivery Risk Prediction

DeliverIQ scores a single online order at the moment it is approved and tells the store how likely it is to arrive later than the date the customer was promised. Every score comes with the reasons behind it, so the team knows what to do next instead of only knowing that something might go wrong.

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Service-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Model-F7931E?logo=scikitlearn&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-One%20image-2496ED?logo=docker&logoColor=white)

## 💡 Why it matters

A late parcel is one of the fastest ways to lose an online customer, and by the time it is late the only thing left is an apology. The useful moment to act is earlier, when the order is still being prepared.

DeliverIQ gives the store that earlier moment:

- **It flags the orders at risk** before they leave, so attention goes to the few that need it.
- **It explains each score**, field by field, so a support or operations team can act on a reason instead of a number.
- **It shows what drives lateness** across past orders, so promises and delivery windows can be set better.

## 🏗️ How it works

```mermaid
graph LR
    Order[One order, right after approval] --> API[FastAPI scoring service]
    API --> Model[Delivery-risk model]
    Model --> Score[Risk score + the reasons behind it]
    Score --> UI[Streamlit dashboard]
    Score --> Client[Any system that calls the API]
    History[Past orders] --> Model
```

The dashboard holds no model of its own. It reads every score and every chart from the API, so the page and the service can never disagree.

## 🛠️ Technologies

| Category | Technology | Purpose |
| :--- | :--- | :--- |
| **Data** | Pandas, NumPy | Preparing orders and building the features |
| **ML** | scikit-learn | The delivery-risk model, with preprocessing inside one saved pipeline |
| **API** | FastAPI, Pydantic | Scoring service with validated requests |
| **Web server** | Uvicorn | Runs the API |
| **Dashboard** | Streamlit, Altair | The page a business user opens |
| **Packaging** | Docker | One image that runs the API, the model and the dashboard together, published on Docker Hub |
| **Testing** | Pytest | Tests for the API, the request rules and the explanation |
| **Linting** | Ruff | Formatting and lint checks |

## 📂 Project structure

```
├── app.py                          <- FastAPI scoring service
├── schemas.py                      <- Request and response models
├── streamlit_app.py                <- Streamlit dashboard
├── models/                         <- The trained model and its metadata
├── analysis_sample.csv             <- Sample of orders the dashboard charts
├── templates/                      <- HTML form the API serves as a fallback
├── Dockerfile                      <- One image for the API and the dashboard
├── start.sh                        <- Starts both processes inside the image
├── requirements-serve.txt          <- Dependencies the image installs
├── DOCKER.md                       <- Running and sharing the image
├── SERVING.md                      <- The API and the dashboard, endpoint by endpoint
├── Makefile                        <- requirements, data, lint, format and test targets
├── deploy/                         <- The same container package, laid out for a Space
├── notebooks/                      <- Analysis and modelling, in run order
├── ecommerce_delivery_risk_prediction/  <- Data, features and training code
├── reports/figures/                <- Charts used in the report
└── tests/                          <- Test suite
```

## 🚀 Run it

### Option 1: Docker, the published image

The image is already built and published on Docker Hub, so there is nothing to clone and nothing to build:

```bash
docker pull rehabnader/deliveriq:latest
docker run -p 7860:7860 rehabnader/deliveriq:latest
```

Open <http://localhost:7860> for the dashboard. Only that port is published: the API listens on port 8000 inside the container, and the dashboard calls it there.

The image is self-contained: the model, the scoring service and both screens are inside it, so it runs with no data, no internet and nothing else installed. Docker is the only requirement.

Published at <https://hub.docker.com/r/rehabnader/deliveriq>.

### Option 2: Docker, build it yourself

If you would rather build from source:

```bash
docker build -t deliveriq .
docker run -p 7860:7860 deliveriq
```

### Option 3: Run it locally

```bash
git clone https://github.com/rehabnader01/ecommerce-delivery-risk-prediction.git
cd ecommerce-delivery-risk-prediction
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements-serve.txt
```

Then start the two processes in two terminals:

```bash
uvicorn app:app --reload                  # API on http://127.0.0.1:8000
streamlit run streamlit_app.py            # dashboard on http://127.0.0.1:8501
```

The dashboard looks for the API at `http://127.0.0.1:8000`; set `API_BASE_URL` if it runs somewhere else.

## 🔌 What you can call

| Endpoint | What it gives you |
| :--- | :--- |
| `POST /predict` | Risk score, decision, and each field's share of the score |
| `GET /health` | Whether the service and the model are ready |
| `GET /importance` | Which fields matter most across all orders |
| `GET /` | A one-page form, for trying a single order in a browser |

Interactive API documentation is at `/docs` once the service is running.

## 📊 The dashboard

The **Score an order** tab takes one order as it looks right after approval and returns the risk, the decision and the strongest reasons behind it.

![The score tab: one order scored and explained](reports/figures/dashboard-score.png)

The **Data analysis** tab shows what drives late delivery across past orders: late rate by month and by state, delivery-window distributions, and the model's own field weights.

![The data-analysis tab](reports/figures/dashboard-analysis.png)

## 📚 More detail

`SERVING.md` documents the API and the dashboard endpoint by endpoint, and `DOCKER.md` covers the image, including how to share it and what to check when a container does not come up.

## 🧪 Tests

```bash
pytest tests -v
```

The suite covers the request rules, the scoring service, the training helpers and the explanation, including the check that the per-field shares add back up to the score.

## 📄 Data

The model is trained on the public Olist Brazilian e-commerce dataset (`olistbr/brazilian-ecommerce` on Kaggle), nine tables covering orders, items, payments, reviews, customers, sellers, products and geography. The data itself is not in the repository; `python -m ecommerce_delivery_risk_prediction.dataset` downloads it, and `pip install -r requirements.txt` installs what the notebooks and that download need.
