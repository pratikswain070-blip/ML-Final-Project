"""
Minimal, beginner-friendly ML pipeline for Case Study No. 50: Ride Demand Features.
Uses scikit-learn RandomForestRegressor (20 trees) & LinearRegression on an 80:20 split.
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from ml_models import HOTSPOTS, MUMBAI_HOLIDAYS, haversine_km

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR, OUTPUT_DIR = os.path.join(BASE_DIR, "data"), os.path.join(BASE_DIR, "outputs")

# 1. Load & Clean Raw Data + EDA Summary
df_raw = pd.read_csv(os.path.join(DATA_DIR, "mumbai_ride_demand_raw.csv"))
eda_stats = {
    "raw_rows": int(len(df_raw)),
    "missing_values": int(df_raw.isna().sum().sum()),
    "duplicate_zone_hours": int(df_raw.duplicated(subset=["timestamp", "zone_name"]).sum()),
    "n_zones": int(df_raw["zone_name"].nunique()),
    "demand_mean": round(float(df_raw["ride_requests"].mean()), 2),
    "rainy_hours_pct": round(float((df_raw["rain_forecast_mm"] > 0).mean() * 100.0), 2),
}
df = df_raw.drop_duplicates(subset=["timestamp", "zone_name"]).sort_values(["zone_name", "timestamp"]).reset_index(drop=True)
ts = pd.to_datetime(df["timestamp"])

# 2. Engineer 13 Leakage-Free Core Features
df["hour"] = ts.dt.hour
df["hour_sin"] = np.round(np.sin(2.0 * np.pi * df["hour"] / 24.0), 4)
df["hour_cos"] = np.round(np.cos(2.0 * np.pi * df["hour"] / 24.0), 4)
df["day_of_week"] = ts.dt.day_of_week
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
df["is_holiday"] = ts.dt.strftime("%Y-%m-%d").isin(MUMBAI_HOLIDAYS).astype(int)
df["day_type"] = np.where(df["is_holiday"] == 1, "Holiday", np.where(df["is_weekend"] == 1, "Weekend", "Weekday"))

hub_dists = np.column_stack([haversine_km(df["pickup_lat"], df["pickup_lon"], lat, lon) for lat, lon in HOTSPOTS.values()])
df["distance_to_nearest_hotspot"] = np.round(hub_dists.min(axis=1), 2)

g = df.groupby("zone_name")["ride_requests"]
df["demand_lag_1h"], df["demand_lag_24h"], df["demand_lag_168h"] = g.shift(1), g.shift(24), g.shift(168)

df["rain_mm"] = df["rain_forecast_mm"].clip(0.0, 60.0)
is_peak = (((df["hour"] >= 8) & (df["hour"] <= 10)) | ((df["hour"] >= 17) & (df["hour"] <= 20))).astype(int)
df["rain_x_peak"] = np.round(df["rain_mm"] * is_peak, 2)

# 3. Strict Chronological 80:20 Split & Causal Past-Only Target Encoding (Zero Leakage)
df["past_sum"] = g.cumsum() - df["ride_requests"]
df["past_cnt"] = df.groupby("zone_name").cumcount()
warmup_prior = float(df.loc[df["demand_lag_168h"].isna(), "ride_requests"].mean())
df["past_zone_enc"] = np.round((df["past_sum"] + 20.0 * warmup_prior) / (df["past_cnt"] + 20.0), 2)

df = df.dropna(subset=["demand_lag_168h"]).sort_values(["timestamp", "zone_name"]).reset_index(drop=True)
unique_ts = np.sort(df["timestamp"].unique())
cutoff_ts = pd.Timestamp(unique_ts[int(round(0.80 * len(unique_ts))) - 1])
is_train = pd.to_datetime(df["timestamp"]) <= cutoff_ts

# Training rows use strictly past expanding zone means; Test rows use frozen full-train zone means
train_zone_means = df[is_train].groupby("zone_name")["ride_requests"].mean().to_dict()
df["zone_target_enc"] = np.where(is_train, df["past_zone_enc"], df["zone_name"].map(train_zone_means).round(2))
df = df.drop(columns=["past_sum", "past_cnt", "past_zone_enc"])

df[is_train].to_csv(os.path.join(DATA_DIR, "train.csv"), index=False)
df[~is_train].to_csv(os.path.join(DATA_DIR, "test.csv"), index=False)

train_df, test_df = df[is_train].reset_index(drop=True), df[~is_train].reset_index(drop=True)
for sub in (train_df, test_df):
    sub["epoch_hours"] = (pd.to_datetime(sub["timestamp"]) - pd.Timestamp("2026-01-01")).dt.total_seconds() / 3600.0
split_info = {"cutoff_timestamp": str(cutoff_ts), "train_rows": len(train_df), "test_rows": len(test_df)}

# 4. Run 5-Stage Ablation Study (RandomForest & Linear Regression)
g_raw = ["epoch_hours", "pickup_lat", "pickup_lon", "rain_forecast_mm", "event_nearby_flag"]
v1_features = [
    "hour", "hour_sin", "hour_cos", "is_weekend", "is_holiday",
    "zone_target_enc", "distance_to_nearest_hotspot",
    "demand_lag_1h", "demand_lag_24h", "demand_lag_168h",
    "rain_mm", "event_nearby_flag", "rain_x_peak",
]
stages = [
    ("A0: Raw columns only", g_raw),
    ("A1: + Time & Cyclical (sin/cos)", ["hour", "hour_sin", "hour_cos", "is_weekend", "is_holiday", "pickup_lat", "pickup_lon", "rain_forecast_mm", "event_nearby_flag"]),
    ("A2: + Location & Past Lags", ["hour", "hour_sin", "hour_cos", "is_weekend", "is_holiday", "zone_target_enc", "distance_to_nearest_hotspot", "demand_lag_1h", "demand_lag_24h", "demand_lag_168h", "rain_forecast_mm", "event_nearby_flag"]),
    ("A3: + Forecast Rain & Events", v1_features[:-1]),
    ("A4: + Rain x Peak Interaction (All 13)", v1_features),
]

y_tr, y_te = train_df["ride_requests"].to_numpy(), test_df["ride_requests"].to_numpy()
abl_rows, prev_te, final_model = [], None, None

for name, cols in stages:
    rf = RandomForestRegressor(n_estimators=20, max_depth=10, min_samples_leaf=15, random_state=42, n_jobs=-1)
    rf.fit(train_df[cols].to_numpy(), y_tr)
    tr_mae = mean_absolute_error(y_tr, rf.predict(train_df[cols].to_numpy()))
    te_mae = mean_absolute_error(y_te, rf.predict(test_df[cols].to_numpy()))
    abl_rows.append({"experiment": name, "n_features": len(cols), "train_mae": round(tr_mae, 2), "test_mae": round(te_mae, 2),
                     "step_change": 0.0 if prev_te is None else round(te_mae - prev_te, 2)})
    prev_te, final_model = te_mae, rf
    print(f"{name:38s} | Train MAE={tr_mae:.2f} | Test MAE={te_mae:.2f}")

lin_raw = make_pipeline(StandardScaler(), LinearRegression()).fit(train_df[g_raw].to_numpy(), y_tr)
lin_eng = make_pipeline(StandardScaler(), LinearRegression()).fit(train_df[v1_features].to_numpy(), y_tr)
lin_raw_te = mean_absolute_error(y_te, lin_raw.predict(test_df[g_raw].to_numpy()))
lin_eng_te = mean_absolute_error(y_te, lin_eng.predict(test_df[v1_features].to_numpy()))
abl_rows.append({"experiment": "Linear Regression (Raw)", "n_features": len(g_raw),
                 "train_mae": round(mean_absolute_error(y_tr, lin_raw.predict(train_df[g_raw].to_numpy())), 2),
                 "test_mae": round(lin_raw_te, 2), "step_change": round(lin_raw_te - abl_rows[0]["test_mae"], 2)})

# 5. Save Final Model & Outputs
preds = final_model.predict(test_df[v1_features].to_numpy())
v1_metrics = {"train_mae": abl_rows[-2]["train_mae"], "test_mae": abl_rows[-2]["test_mae"],
              "test_rmse": round(float(root_mean_squared_error(y_te, preds)), 2),
              "test_r2": round(float(r2_score(y_te, preds)), 4), "linear_eng_test_mae": round(lin_eng_te, 2)}
print(f"\nFinal 20-Tree Random Forest Metrics: {v1_metrics}")

res_df = pd.DataFrame(abl_rows)
res_df.to_csv(os.path.join(OUTPUT_DIR, "ablation_results.csv"), index=False)

test_sample = test_df[["timestamp", "zone_name", "hour", "rain_mm", "ride_requests"]].copy()
test_sample["predicted_requests"] = np.round(preds, 1)
lag_defaults = df.groupby(["zone_name", "hour", "is_weekend"])[["demand_lag_1h", "demand_lag_24h", "demand_lag_168h"]].median().round(0).to_dict(orient="index")

with open(os.path.join(OUTPUT_DIR, "model_artifacts.pkl"), "wb") as f:
    pickle.dump({
        "v1_model": final_model, "v1_features": v1_features, "v1_metrics": v1_metrics,
        "split_info": split_info, "train_zone_means": train_zone_means,
        "lag_defaults": lag_defaults, "eda_stats": eda_stats, "ablation_results": res_df, "test_sample_preds": test_sample,
    }, f)

worked_keys = [("2026-03-06 23:00:00", "Andheri West"), ("2026-03-07 00:00:00", "Bandra"), ("2026-03-09 08:00:00", "Lower Parel"), ("2026-03-10 18:00:00", "BKC"), ("2026-03-14 14:00:00", "Airport")]
df["ts_str"] = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d %H:00:00")
worked_df = pd.DataFrame([df[(df["ts_str"] == k_ts) & (df["zone_name"] == k_z)].iloc[0] for k_ts, k_z in worked_keys])[[
    "timestamp", "zone_name", "hour", "hour_sin", "hour_cos", "day_of_week", "day_type",
    "distance_to_nearest_hotspot", "rain_mm", "rain_x_peak", "demand_lag_24h", "demand_lag_168h", "ride_requests"
]]
worked_df.to_csv(os.path.join(DATA_DIR, "worked_example_5_records.csv"), index=False)
