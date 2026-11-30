"""Tests for the churn prediction API. Run with: pytest"""

import json

import pytest
from fastapi.testclient import TestClient

from src.app import app

client = TestClient(app)

VALID_CUSTOMER = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
    "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85,
}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_valid_customer():
    response = client.post("/predict", json=VALID_CUSTOMER)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["churn_prediction"] in ("Yes", "No")
    # The yes/no answer must agree with the probability and threshold.
    expected = "Yes" if body["churn_probability"] >= body["threshold"] else "No"
    assert body["churn_prediction"] == expected


def test_predict_rejects_invalid_category():
    bad_customer = {**VALID_CUSTOMER, "Contract": "Weekly"}
    response = client.post("/predict", json=bad_customer)
    assert response.status_code == 422


def test_predict_rejects_missing_field():
    bad_customer = {k: v for k, v in VALID_CUSTOMER.items() if k != "tenure"}
    response = client.post("/predict", json=bad_customer)
    assert response.status_code == 422


@pytest.mark.parametrize("value", ["Infinity", "NaN"])
def test_predict_rejects_non_finite_number(value):
    # Regression test: these used to crash the server with a 500 instead of returning 422.
    body = json.dumps(VALID_CUSTOMER).replace('"TotalCharges": 29.85', f'"TotalCharges": {value}')
    response = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
