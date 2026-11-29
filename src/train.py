"""Train a churn model: clean data -> build pipeline -> evaluate with cross-validation."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "telco.csv"

NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]


def load_data():
    """Read the CSV, fix TotalCharges, and split into features X and target y."""
    df = pd.read_csv(CSV_PATH)
    df = df.drop(columns=["customerID"])  # an ID carries no information about churn

    # TotalCharges is text because 11 brand-new customers (tenure 0) have a blank value.
    # They haven't been billed yet, so 0 is the correct value, not a guess.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = (df["Churn"] == "Yes").astype(int)  # 1 = churned, 0 = stayed
    return X, y


def build_preprocessor():
    """Scale numbers and one-hot encode categories. Fitted only on whatever data it's trained on."""
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])


def build_logistic_regression():
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", LogisticRegression(max_iter=1000)),
    ])


def main():
    X, y = load_data()

    # Hold out 20% as a test set we don't touch until the very end.
    # stratify=y keeps the same churn rate (about 26.5%) in both parts.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")
    print(f"Churn rate - train: {y_train.mean():.3f} | test: {y_test.mean():.3f}\n")

    # 5-fold cross-validation on the TRAINING set only.
    scores = cross_val_score(build_logistic_regression(), X_train, y_train, cv=5, scoring="roc_auc")
    print(f"Logistic Regression CV ROC-AUC: {scores.mean():.3f} (+/- {scores.std():.3f})")
    print("Per-fold:", [round(float(s), 3) for s in scores])


if __name__ == "__main__":
    main()
