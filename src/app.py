"""FastAPI app that serves the trained churn model."""

from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.joblib"

# Load once when the app starts, not on every request.
saved = joblib.load(MODEL_PATH)
pipeline = saved["pipeline"]
threshold = saved["threshold"]

YesNo = Literal["Yes", "No"]
YesNoNoInternet = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    """One customer's features. Names match the dataset columns the model was trained on."""

    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, description="Months as a customer")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: YesNoNoInternet
    OnlineBackup: YesNoNoInternet
    DeviceProtection: YesNoNoInternet
    TechSupport: YesNoNoInternet
    StreamingTV: YesNoNoInternet
    StreamingMovies: YesNoNoInternet
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)

    model_config = {
        # Reject NaN and Infinity: ge=0 alone lets Infinity through, and the model crashes on it.
        "allow_inf_nan": False,
        # Example shown in the interactive docs at /docs
        "json_schema_extra": {"examples": [{
        "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
        "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
        "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
        "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85,
        }]},
    }


class Prediction(BaseModel):
    churn_probability: float
    churn_prediction: YesNo
    threshold: float


app = FastAPI(title="Churn Prediction API")


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # FastAPI's default 422 response echoes the bad input back. If that input is NaN or
    # Infinity it can't be written as JSON and the server crashes with a 500, so we leave it out.
    errors = [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    # The pipeline expects a DataFrame with the same columns it was trained on.
    row = pd.DataFrame([customer.model_dump()])
    # Round first, then decide, so the returned probability and the Yes/No always agree.
    probability = round(float(pipeline.predict_proba(row)[0, 1]), 4)
    return Prediction(
        churn_probability=probability,
        churn_prediction="Yes" if probability >= threshold else "No",
        threshold=threshold,
    )
