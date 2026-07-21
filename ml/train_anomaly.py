"""
train_anomaly.py
-----------------
Trains an Isolation Forest to flag abnormal hourly energy consumption
(e.g. equipment left running, HVAC stuck on, sensor faults).

Since the synthetic dataset carries ground-truth anomaly labels
(is_anomaly_label, injected during generation), this script also reports
precision/recall against those labels purely as an academic sanity check
-- in a real deployment Isolation Forest is unsupervised and no such
labels would exist.

Artifacts saved:
    models/isolation_forest.pkl -> trained model
    models/anomaly_features.pkl -> ordered feature list
"""

import os
import json
import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "energy.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURES = ["energy_kwh", "hvac_runtime_pct", "occupancy_count", "temperature_c"]


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    X = df[FEATURES]

    # contamination ~= expected proportion of anomalies in training data
    model = IsolationForest(
        n_estimators=200,
        contamination=0.02,
        random_state=42,
    )
    model.fit(X)

    raw_pred = model.predict(X)  # 1 = normal, -1 = anomaly
    df["predicted_anomaly"] = (raw_pred == -1).astype(int)

    precision = precision_score(df["is_anomaly_label"], df["predicted_anomaly"], zero_division=0)
    recall = recall_score(df["is_anomaly_label"], df["predicted_anomaly"], zero_division=0)
    f1 = f1_score(df["is_anomaly_label"], df["predicted_anomaly"], zero_division=0)

    metrics = {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "n_flagged": int(df["predicted_anomaly"].sum()),
        "n_ground_truth": int(df["is_anomaly_label"].sum()),
    }

    print("=== Isolation Forest Anomaly Detection — Evaluation ===")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    joblib.dump(model, os.path.join(MODEL_DIR, "isolation_forest.pkl"))
    joblib.dump(FEATURES, os.path.join(MODEL_DIR, "anomaly_features.pkl"))

    with open(os.path.join(MODEL_DIR, "anomaly_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nSaved model to models/isolation_forest.pkl")


if __name__ == "__main__":
    main()
