# Churn Prediction API

A machine learning API that predicts whether a telecom customer is likely to cancel their service (churn).
Send one customer's details to the API and get back a churn probability and a yes/no prediction.

The project covers the full workflow: SQL analysis → model training and selection → REST API → tests → Docker.

**Stack:** Python 3.11, pandas, scikit-learn, SQLite, FastAPI, Pydantic, uvicorn, pytest, Docker

## Key results

**Business analysis (SQL)**: 26.5% of customers churned. The highest risk groups are:

| Segment | Churn rate |
|---|---|
| Month-to-month contract (vs two-year) | 42.7% (vs 2.8%) |
| Customers in their first year (vs 4+ years) | 48.3% (vs 9.6%) |
| Paying by electronic check (vs credit card) | 45.3% (vs 15.2%) |

**Model**: Logistic Regression and Random Forest were compared using 5-fold cross-validation on the training set:

| Model | CV ROC-AUC |
|---|---|
| **Logistic Regression (chosen)** | **0.846** |
| Random Forest | 0.845 |

The scores were tied, so the simpler and more interpretable model was chosen.

**Decision threshold**: 0.27, chosen as the highest threshold that catches at least 80% of churners on the training data.
Missing a churner (lost customer) costs more than a false alarm (an unneeded retention offer).

**Final test-set results** (20% held out, evaluated once):

| Metric | Score |
|---|---|
| ROC-AUC | 0.842 |
| Recall | 0.783 (caught 293 of 374 churners) |
| Precision | 0.515 (about 2x better than the 26.5% base rate) |

## Project structure

```
├── data/telco.csv        # dataset
├── sql/analysis.sql      # 5 business questions
├── src/analysis.py       # loads CSV into SQLite and runs the SQL
├── src/train.py          # clean → compare models → choose threshold → evaluate → save
├── src/app.py            # FastAPI app: GET /health, POST /predict
├── models/model.joblib   # trained pipeline + threshold
├── tests/test_api.py     # API tests
└── Dockerfile
```

## Run locally

Requires Python 3.11.

```bash
# Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Mac/Linux

pip install -r requirements.txt

python src/analysis.py          # optional: SQL business analysis
python src/train.py             # optional: retrain (a trained model is already included)
uvicorn src.app:app --reload    # start the API
```

Open http://127.0.0.1:8000/docs for interactive API documentation.

Run the tests:

```bash
pytest -v
```

## Run with Docker

```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

The API is then available at http://127.0.0.1:8000.

## Example request

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
    "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85
  }'
```

Response:

```json
{"churn_probability": 0.6137, "churn_prediction": "Yes", "threshold": 0.27}
```

Invalid input (e.g. `"Contract": "Weekly"` or a negative `tenure`) is rejected with HTTP 422 and a message explaining which field is wrong.

## Limitations

- **Sample data.** The dataset is a single snapshot of about 7,000 customers from a fictional telecom company. A real model would need real, recent data and periodic retraining.
- **Many false alarms.** At 78% recall, about half of the flagged customers would not have churned. This is acceptable for low-cost actions like a retention email, but not for expensive ones.
- **Correlation, not causation.** The model shows *who* is likely to churn, not *why*. For example, it can't tell you whether switching a customer to a two-year contract would make them stay.
- **No production features.** There is no authentication, logging, or monitoring for data drift.
- **Version-locked model.** `model.joblib` must be loaded with the same scikit-learn version it was trained with (pinned in `requirements.txt`).

## Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), an IBM sample dataset (originally from IBM Cognos Analytics sample data), retrieved via Kaggle.
