---
title: DeliverIQ
emoji: 📦
colorFrom: indigo
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: Scores an order's risk of arriving late
---

# DeliverIQ

Delivery-risk scorer for the Olist e-commerce data. Enter one order as it looks
right after payment approval, and the model returns its risk of arriving late.

The Space runs two processes in one container:

- a FastAPI service on port 8000, internal only, which loads
  `models/final_pipeline.joblib` and scores orders;
- a Streamlit front end on port 7860, the port this Space publishes.

`start.sh` starts the API, waits for `/health` to answer, then starts Streamlit.
The container stops if either process dies.

The model is a scikit-learn pipeline trained on the Olist Brazilian e-commerce
dataset. The score ranks orders by risk; it is not a calibrated probability.
