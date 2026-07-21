"""
train_prediction.py
--------------------
Trains a Random Forest Regression model to predict hourly building energy
consumption (kWh) from weather, occupancy, and temporal features.

Features used:
    temperature_c, humidity_pct, occupancy_count, hour,
    day_of_week, is_weekend, hvac_runtime_pct

Target:
    energy_kwh

Evaluation metrics reported (also written to models/prediction_metrics.json):
    RMSE, MAE, R^2

Artifacts saved:
    models/random_forest.pkl   -> trained model
    models/feature_columns.pkl -> ordered feature list (for inference)
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "energy.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURES = [
    "temperature_c", "humidity_pct", "occupancy_count",
    "hour", "day_of_week", "is_weekend", "hvac_runtime_pct",
]
TARGET = "energy_kwh"


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae = float(mean_absolute_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))

    metrics = {
        "rmse_kwh": round(rmse, 4),
        "mae_kwh": round(mae, 4),
        "r2_score": round(r2, 4),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    feature_importance = dict(zip(FEATURES, model.feature_importances_.round(4).tolist()))

    print("=== Random Forest Energy Prediction — Evaluation ===")
    for k, v in metrics.items():
        print(f"{k}: {v}")
    print("\nFeature importances:")
    for k, v in sorted(feature_importance.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}")

    joblib.dump(model, os.path.join(MODEL_DIR, "random_forest.pkl"))
    joblib.dump(FEATURES, os.path.join(MODEL_DIR, "feature_columns.pkl"))

    with open(os.path.join(MODEL_DIR, "prediction_metrics.json"), "w") as f:
        json.dump({"metrics": metrics, "feature_importance": feature_importance}, f, indent=2)

    print("\nSaved model to models/random_forest.pkl")


if __name__ == "__main__":
    main()
