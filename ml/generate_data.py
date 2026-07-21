"""
generate_data.py
-----------------
Generates a realistic, physically-plausible synthetic dataset simulating
90 days of building sensor telemetry at hourly resolution:
    - Outdoor temperature & humidity (weather)
    - Occupancy count
    - HVAC runtime fraction
    - Lighting load
    - Total energy consumption (kWh)

The data is synthetic because the project targets a college capstone
context where live IoT hardware / smart-meter feeds are not available.
The generation logic encodes real physical relationships (temperature-driven
HVAC load, occupancy-driven lighting/equipment load, diurnal & weekly
patterns) so that the downstream ML models learn meaningful structure
rather than noise. A small number of deliberate anomalies are injected
so the anomaly-detection model has genuine positive examples to find.

Outputs:
    data/energy.csv     -> full merged dataset (used for ML training)
    data/occupancy.csv  -> occupancy sensor stream only
    data/weather.csv    -> weather sensor stream only
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

N_DAYS = 90
START_DATE = datetime(2026, 3, 1)
HOURS = N_DAYS * 24


def generate_weather(n_hours: int) -> pd.DataFrame:
    timestamps = [START_DATE + timedelta(hours=i) for i in range(n_hours)]
    hours_of_day = np.array([t.hour for t in timestamps])
    day_index = np.arange(n_hours) / 24.0

    # Seasonal warm-up trend across 90 days + diurnal swing + noise
    seasonal = 4 * np.sin(2 * np.pi * day_index / 90)
    diurnal = 6 * np.sin((hours_of_day - 9) / 24 * 2 * np.pi)
    base_temp = 28 + seasonal + diurnal
    temperature = base_temp + np.random.normal(0, 1.2, n_hours)
    temperature = np.clip(temperature, 12, 44)

    humidity = 55 - 0.4 * (temperature - 28) + np.random.normal(0, 4, n_hours)
    humidity = np.clip(humidity, 20, 95)

    weather_df = pd.DataFrame({
        "timestamp": timestamps,
        "temperature_c": np.round(temperature, 2),
        "humidity_pct": np.round(humidity, 2),
    })
    return weather_df


def generate_occupancy(n_hours: int, timestamps) -> pd.DataFrame:
    occupancy = []
    for t in timestamps:
        hour = t.hour
        weekday = t.weekday()  # 0=Mon .. 6=Sun
        if weekday >= 5:  # weekend -> mostly empty
            base = 3 if 9 <= hour <= 18 else 0
        else:
            if 9 <= hour <= 18:
                base = 55
            elif hour in (8, 19):
                base = 25
            else:
                base = 2
        noise = np.random.poisson(3)
        occ = max(0, int(base + noise - 3))
        occupancy.append(occ)

    occ_df = pd.DataFrame({"timestamp": timestamps, "occupancy_count": occupancy})
    return occ_df


def generate_energy(weather_df: pd.DataFrame, occ_df: pd.DataFrame) -> pd.DataFrame:
    df = weather_df.merge(occ_df, on="timestamp")
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # HVAC load rises sharply once outdoor temp exceeds ~24C, and only
    # runs meaningfully when the building is occupied.
    occupancy_factor = np.clip(df["occupancy_count"] / 60.0, 0, 1)
    temp_load = np.clip(df["temperature_c"] - 24, 0, None) ** 1.3
    hvac_load = temp_load * (0.3 + 0.7 * occupancy_factor)
    df["hvac_runtime_pct"] = np.clip(hvac_load / hvac_load.max() * 100, 0, 100)

    # Lighting & plug loads scale with occupancy and time of day
    lighting_load = 4 + 0.35 * df["occupancy_count"]
    equipment_load = 3 + 0.25 * df["occupancy_count"]

    # Base energy = HVAC (kWh) + lighting + equipment + fixed baseline draw
    hvac_kwh = df["hvac_runtime_pct"] / 100 * 38
    baseline = 6.0
    energy = hvac_kwh + lighting_load + equipment_load + baseline
    energy += np.random.normal(0, 1.5, len(df))
    energy = np.clip(energy, 3, None)

    df["energy_kwh"] = np.round(energy, 2)

    # ---- Inject anomalies (~1.5% of rows): equipment left on, sensor
    #      faults, or unexpected night-time spikes ----
    n_anomalies = int(len(df) * 0.015)
    anomaly_idx = np.random.choice(df.index, size=n_anomalies, replace=False)
    df["is_anomaly_label"] = 0
    for idx in anomaly_idx:
        spike_type = np.random.choice(["night_spike", "hvac_stuck", "sensor_fault"])
        if spike_type == "night_spike":
            df.loc[idx, "energy_kwh"] *= np.random.uniform(2.2, 3.2)
        elif spike_type == "hvac_stuck":
            df.loc[idx, "hvac_runtime_pct"] = 100
            df.loc[idx, "energy_kwh"] += np.random.uniform(20, 35)
        else:  # sensor_fault
            df.loc[idx, "energy_kwh"] *= np.random.uniform(0.1, 0.3)
        df.loc[idx, "is_anomaly_label"] = 1

    df["hvac_runtime_pct"] = np.round(df["hvac_runtime_pct"], 2)
    df["energy_kwh"] = np.round(df["energy_kwh"], 2)

    return df


def main():
    weather_df = generate_weather(HOURS)
    occ_df = generate_occupancy(HOURS, weather_df["timestamp"])
    energy_df = generate_energy(weather_df, occ_df)

    weather_df.to_csv(os.path.join(DATA_DIR, "weather.csv"), index=False)
    occ_df.to_csv(os.path.join(DATA_DIR, "occupancy.csv"), index=False)
    energy_df.to_csv(os.path.join(DATA_DIR, "energy.csv"), index=False)

    print(f"Generated {len(energy_df)} hourly records across {N_DAYS} days")
    print(f"Anomalies injected: {energy_df['is_anomaly_label'].sum()}")
    print(energy_df.head())


if __name__ == "__main__":
    main()
