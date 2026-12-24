"""Training script for Customer Churn Prediction using Logistic Regression."""

from __future__ import annotations

import argparse
import os
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def train_model(csv_path: str = "Churn_Modelling.csv", output_dir: str = ".") -> None:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at '{csv_path}'")

    df = pd.read_csv(csv_path)
    df = df.drop(["RowNumber", "CustomerId", "Surname"], axis=1)

    geo_encoder = LabelEncoder()
    gender_encoder = LabelEncoder()
    df["Geography"] = geo_encoder.fit_transform(df["Geography"])
    df["Gender"] = gender_encoder.fit_transform(df["Gender"])

    X = df.drop("Exited", axis=1)
    y = df["Exited"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred, target_names=["Stay", "Churn"]))

    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(model, os.path.join(output_dir, "customer_churn_model.pkl"))
    joblib.dump(scaler, os.path.join(output_dir, "scaler.pkl"))
    print("Saved customer_churn_model.pkl and scaler.pkl")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Customer Churn Prediction model.")
    parser.add_argument("--csv", default="Churn_Modelling.csv", help="Path to dataset CSV")
    parser.add_argument("--output-dir", default=".", help="Output directory for model artifacts")
    args = parser.parse_args()
    train_model(args.csv, args.output_dir)


if __name__ == "__main__":
    main()
