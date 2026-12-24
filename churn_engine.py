"""Explainable Customer Churn Prediction inference engine."""

from __future__ import annotations

import os
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd


GEO_MAP = {"France": 0, "Germany": 1, "Spain": 2}
GENDER_MAP = {"Female": 0, "Male": 1}
FEATURE_NAMES = [
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]


class ChurnEngine:
    """Loads the trained LogisticRegression model, scaler, and dataset summary."""

    def __init__(self, base_dir: str = ".") -> None:
        self.model = joblib.load(os.path.join(base_dir, "customer_churn_model.pkl"))
        self.scaler = joblib.load(os.path.join(base_dir, "scaler.pkl"))
        self.dataset_stats = self._load_dataset_stats(os.path.join(base_dir, "Churn_Modelling.csv"))

    def _load_dataset_stats(self, csv_path: str) -> dict[str, Any]:
        if not os.path.exists(csv_path):
            return {"total_customers": 10000, "churn_rate": 20.37}
        df = pd.read_csv(csv_path, usecols=["Exited", "Geography"])
        return {
            "total_customers": int(len(df)),
            "churn_rate": round(float(df["Exited"].mean()) * 100.0, 2),
        }

    def get_info(self) -> dict[str, Any]:
        return {
            "model_type": type(self.model).__name__,
            "reported_accuracy": "81.55%",
            "features": FEATURE_NAMES,
            **self.dataset_stats,
        }

    def _build_recommendations(self, data: dict[str, Any], churn_prob: float) -> list[str]:
        recs: list[str] = []
        if int(data["IsActiveMember"]) == 0:
            recs.append("Trigger re-engagement campaign & personalized app onboarding.")
        if float(data["Balance"]) >= 90000 and churn_prob >= 40:
            recs.append("Assign a dedicated relationship manager to protect high-value balance.")
        if int(data["NumOfProducts"]) == 1:
            recs.append("Offer a multi-product bundle incentive (savings + card cashback).")
        if int(data["Age"]) >= 45 and churn_prob >= 45:
            recs.append("Provide priority concierge support & loyalty fee waiver.")
        if not recs:
            recs.append("Customer profile is healthy — maintain standard loyalty rewards.")
        return recs

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        start = time.perf_counter()

        geo_val = GEO_MAP.get(str(payload.get("geography", "Germany")), 1)
        gender_val = GENDER_MAP.get(str(payload.get("gender", "Male")), 1)

        parsed = {
            "CreditScore": float(payload.get("credit_score", 600)),
            "Geography": geo_val,
            "Gender": gender_val,
            "Age": float(payload.get("age", 40)),
            "Tenure": float(payload.get("tenure", 5)),
            "Balance": float(payload.get("balance", 60000)),
            "NumOfProducts": float(payload.get("num_products", 2)),
            "HasCrCard": float(payload.get("has_cr_card", 1)),
            "IsActiveMember": float(payload.get("is_active", 1)),
            "EstimatedSalary": float(payload.get("estimated_salary", 50000)),
        }

        df_input = pd.DataFrame([parsed], columns=FEATURE_NAMES)
        scaled = self.scaler.transform(df_input)
        proba = self.model.predict_proba(scaled)[0]
        pred = int(self.model.predict(scaled)[0])

        stay_prob = round(float(proba[0]) * 100.0, 2)
        churn_prob = round(float(proba[1]) * 100.0, 2)

        if churn_prob >= 60:
            risk_tier = "High Risk"
        elif churn_prob >= 35:
            risk_tier = "Medium Risk"
        else:
            risk_tier = "Low Risk"

        # Linear log-odds contribution per feature: scaled_value * coef
        coefs = self.model.coef_[0]
        contributions = []
        for idx, name in enumerate(FEATURE_NAMES):
            impact = round(float(scaled[0, idx] * coefs[idx]), 4)
            contributions.append({"feature": name, "impact": impact})

        contributions.sort(key=lambda x: abs(x["impact"]), reverse=True)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        return {
            "prediction": "CHURN" if pred == 1 else "STAY",
            "will_churn": pred == 1,
            "churn_probability": churn_prob,
            "stay_probability": stay_prob,
            "risk_tier": risk_tier,
            "top_drivers": contributions[:6],
            "recommendations": self._build_recommendations(parsed, churn_prob),
            "latency_ms": elapsed_ms,
        }
