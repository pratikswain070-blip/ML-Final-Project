"""
Minimal 3-Tab Streamlit App for Case Study No. 50: Ride Demand Features.
Uses the 13-feature Random Forest model saved in `outputs/model_artifacts.pkl`.
"""

import os
import pickle
import subprocess
import sys
import warnings
import numpy as np
import pandas as pd
import streamlit as st

os.environ["MPLCONFIGDIR"] = "/tmp/mplconfig"
os.makedirs("/tmp/mplconfig", exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ml_models import ZONES, build_single_feature_row

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="Case 50: Ride Demand Predictor", page_icon="🚕", layout="wide", initial_sidebar_state="collapsed")


@st.cache_resource
def load_artifacts():
    pkl_path = os.path.join(BASE_DIR, "outputs", "model_artifacts.pkl")
    try:
        from sklearn.exceptions import InconsistentVersionWarning
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            with open(pkl_path, "rb") as f:
                return pickle.load(f)
    except Exception:
        subprocess.run([sys.executable, os.path.join(BASE_DIR, "train_and_evaluate.py")], check=True, cwd=BASE_DIR)
        with open(pkl_path, "rb") as f:
            return pickle.load(f)


@st.cache_data
def load_csvs():
    return pd.concat([
        pd.read_csv(os.path.join(BASE_DIR, "data", "train.csv")),
        pd.read_csv(os.path.join(BASE_DIR, "data", "test.csv")),
    ], ignore_index=True)


def plot_clock_circle(hour, sin_v, cos_v):
    fig, ax = plt.subplots(figsize=(3.8, 3.6), dpi=150)
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.sin(th), np.cos(th), color="#CBD5E1", lw=1.8)
    for h in range(24):
        sx, cy = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
        ax.scatter([sx], [cy], color="#94A3B8", s=22)
        if h in (0, 6, 12, 18):
            ax.text(sx * 1.28, cy * 1.22, f"{h:02d}:00", ha="center", va="center", fontsize=8)
    ax.scatter([sin_v], [cos_v], color="#0D9488", s=140, zorder=5)
    ax.plot([0, sin_v], [0, cos_v], color="#0D9488", lw=2.0)
    ax.set_xlim(-1.48, 1.48); ax.set_ylim(-1.42, 1.42); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"Hour {hour:02d}:00 (sin={sin_v:+.2f}, cos={cos_v:+.2f})", fontsize=9.5, fontweight="bold")
    return fig


def main():
    art = load_artifacts()
    eng_df = load_csvs()
    model, v1_feats = art["v1_model"], art["v1_features"]
    zone_means, lag_defaults = art["train_zone_means"], art["lag_defaults"]
    eda, metrics, split_info = art["eda_stats"], art["v1_metrics"], art["split_info"]

    st.title("Mumbai Ride-Hailing Hourly Demand Predictor")
    st.caption(
        f"Case Study No. 50: Feature Engineering for Ride Demand  |  "
        f"Random Forest ({len(v1_feats)} Features, 20 Trees)  |  "
        f"80:20 Split ({split_info['train_rows']:,} Train / {split_info['test_rows']:,} Test)  |  Pratik Swain"
    )

    dow_names = ["Mon (0)", "Tue (1)", "Wed (2)", "Thu (3)", "Fri (4)", "Sat (5)", "Sun (6)"]
    presets = {
        "Custom Input": None,
        "R1: Fri 23:00 — Andheri West (Dry)": ("Andheri West", 23, 4, False, 0.0, False),
        "R2: Sat 00:00 — Bandra (Dry)": ("Bandra", 0, 5, False, 0.0, False),
        "R3: Mon 08:00 — Lower Parel (6 mm Rain)": ("Lower Parel", 8, 0, False, 6.0, False),
        "R4: Tue 18:00 — BKC (12 mm Rain + Event)": ("BKC", 18, 1, False, 12.0, True),
        "R5: Sat 14:00 — Airport (Dry)": ("Airport", 14, 5, False, 0.0, False),
    }
    for k, v in [("z", "BKC"), ("h", 18), ("d", "Tue (1)"), ("hol", False), ("r", 12.0), ("ev", True)]:
        st.session_state.setdefault(k, v)

    def load_preset():
        p = presets[st.session_state["pre"]]
        if p:
            st.session_state["z"], st.session_state["h"], st.session_state["d"] = p[0], p[1], dow_names[p[2]]
            st.session_state["hol"], st.session_state["r"], st.session_state["ev"] = p[3], float(p[4]), p[5]

    tab1, tab2, tab3 = st.tabs([
        "1. Live Demand Predictor",
        "2. Dataset & EDA (80:20 Split)",
        "3. Model Evaluation & Ablation",
    ])

    # =========================================================================
    # TAB 1: CLEAN 2-COLUMN LIVE PREDICTOR (INPUTS LEFT | OUTPUTS RIGHT)
    # =========================================================================
    with tab1:
        left_col, right_col = st.columns([1.0, 1.55], gap="large")

        with left_col:
            with st.container(border=True):
                st.subheader("Trip & Weather Inputs")
                st.selectbox("Quick Sample (Worked Records R1–R5)", list(presets.keys()), key="pre", on_change=load_preset)
                zone = st.selectbox("Mumbai Zone", list(ZONES.keys()), key="z")
                hour = st.slider("Hour of Day (0 = Midnight, 23 = 11 PM)", 0, 23, key="h")
                dow = dow_names.index(st.selectbox("Day of Week", dow_names, key="d"))
                rain = st.slider("Forecast Rainfall (mm/hr)", 0.0, 40.0, step=0.5, key="r")
                f1, f2 = st.columns(2)
                hol = f1.checkbox("Public Holiday", key="hol")
                event = f2.checkbox("Major Event Nearby", key="ev")

        wknd = 1 if dow >= 5 else 0
        lags = lag_defaults.get((zone, hour, wknd), {"demand_lag_1h": 100.0, "demand_lag_24h": 100.0, "demand_lag_168h": 100.0})
        feat = build_single_feature_row(
            zone, hour, dow, hol, rain, event,
            lags["demand_lag_1h"], lags["demand_lag_24h"], lags["demand_lag_168h"], zone_means
        )
        pred = max(5.0, float(model.predict(np.array([[feat[f] for f in v1_feats]]))[0]))
        tier = "PEAK SURGE" if pred >= 150 else ("HIGH" if pred >= 105 else ("MODERATE" if pred >= 65 else "QUIET"))

        with right_col:
            with st.container(border=True):
                st.subheader("Predicted Hourly Demand")
                m1, m2, m3 = st.columns(3)
                m1.metric("Estimated Rides", f"{pred:.0f} / hr")
                m2.metric("Dispatch Tier", tier)
                m3.metric("Nearest Hub", f"{feat['distance_to_nearest_hotspot']:.2f} km")

                reasons = []
                if feat["rain_x_peak"] > 0:
                    reasons.append(f"Rain x Peak surge active ({feat['rain_x_peak']:.1f})")
                elif 8 <= hour <= 10 or 17 <= hour <= 20:
                    reasons.append("Rush-hour commute window")
                if event:
                    reasons.append("Nearby event boost")
                if hol:
                    reasons.append("Public holiday shift")
                if not reasons:
                    reasons.append("Driven by zone baseline & typical hourly lag")
                st.caption("Key Drivers: " + "  |  ".join(reasons))

            st.markdown(f"**24-Hour Demand Curve for {zone} ({rain:.0f} mm Rain)**")
            curve = [float(model.predict(np.array([[build_single_feature_row(
                zone, h, dow, hol, rain, event if h == hour else False,
                lag_defaults.get((zone, h, wknd), lags)["demand_lag_1h"],
                lag_defaults.get((zone, h, wknd), lags)["demand_lag_24h"],
                lag_defaults.get((zone, h, wknd), lags)["demand_lag_168h"], zone_means)[f] for f in v1_feats]]))[0]) for h in range(24)]
            st.line_chart(pd.DataFrame({"Predicted Rides/Hr": curve}, index=pd.Index(range(24), name="Hour")), height=250)

        st.divider()
        b1, b2 = st.columns([0.9, 1.5], gap="large")
        with b1:
            st.markdown("**Cyclical Clock Encoding (Why 23:00 ≈ 00:00)**")
            fig_clk = plot_clock_circle(hour, feat["hour_sin"], feat["hour_cos"])
            st.pyplot(fig_clk); plt.close(fig_clk)
        with b2:
            st.markdown("**13 Engineered Features Sent to the Random Forest**")
            feat_desc = {
                "hour": "Hour of day (0–23)", "hour_sin": "Clock sine coordinate", "hour_cos": "Clock cosine coordinate",
                "is_weekend": "1 if Sat/Sun else 0", "is_holiday": "1 on Mumbai holiday",
                "zone_target_enc": "Past-only zone baseline mean", "distance_to_nearest_hotspot": "Km to nearest major hub",
                "demand_lag_1h": "Median rides 1 hr earlier", "demand_lag_24h": "Median rides 24 hrs earlier",
                "demand_lag_168h": "Median rides same hour last wk", "rain_mm": "Pre-hour forecast rain (mm)",
                "event_nearby_flag": "1 if event within 3 km", "rain_x_peak": "Rain mm × rush-hour switch",
            }
            st.dataframe(
                pd.DataFrame([{"Feature": k, "Value": feat[k], "Meaning": feat_desc.get(k, "")} for k in v1_feats]),
                width="stretch", hide_index=True, height=340
            )
        st.caption("Demo note: Uses pre-trained model artifacts and stored training median lag defaults (`lag_defaults`), not a live Uber/Ola stream.")

    # =========================================================================
    # TAB 2: DATASET OVERVIEW & EDA (80:20 SPLIT)
    # =========================================================================
    with tab2:
        st.caption("Assumed, simulated 6-month Mumbai academic dataset (Jan 1 – Jun 30, 2026) split chronologically 80:20.")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Raw Hourly Logs", f"{eda['raw_rows']:,}")
        k2.metric("80:20 Train / Test", f"{split_info['train_rows']:,} / {split_info['test_rows']:,}")
        k3.metric("Mean Zone Demand", f"{eda['demand_mean']} / hr")
        k4.metric("Rainy Hours", f"{eda['rainy_hours_pct']}%")

        e1, e2 = st.columns(2, gap="large")
        with e1:
            st.markdown("**Mean Hourly Demand by Zone**")
            st.line_chart(eng_df[eng_df["zone_name"].isin(["Airport", "BKC", "Bandra"])].groupby(["hour", "zone_name"])["ride_requests"].mean().unstack())
        with e2:
            st.markdown("**Observed Rain × Peak Hour Surge**")
            pk = np.where(((eng_df["hour"] >= 8) & (eng_df["hour"] <= 10)) | ((eng_df["hour"] >= 17) & (eng_df["hour"] <= 20)), "Peak", "Off-Peak")
            rn = np.where(eng_df["rain_mm"] > 0, "Rain", "Dry")
            sg = eng_df.groupby([pk, rn])["ride_requests"].mean().reset_index()
            sg["Group"] = sg["level_0"] + " + " + sg["level_1"]
            st.bar_chart(sg.set_index("Group")["ride_requests"])

    # =========================================================================
    # TAB 3: ABLATION RESULTS & TEST FORECAST EVALUATION
    # =========================================================================
    with tab3:
        abl = art["ablation_results"]
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Linear (Raw Logs)", f"{abl.iloc[-1]['test_mae']} MAE")
        a2.metric("Random Forest (Raw)", f"{abl.iloc[0]['test_mae']} MAE")
        a3.metric("Linear (13 Features)", f"{metrics['linear_eng_test_mae']:.2f} MAE")
        a4.metric("Final RF (13 Features)", f"{metrics['test_mae']} MAE", f"R² = {metrics['test_r2']:.3f}")

        st.markdown("**Staged 80:20 Ablation Study (Lower MAE = Better Accuracy)**")
        ab1, ab2 = st.columns([1.0, 1.3], gap="large")
        with ab1:
            st.bar_chart(abl.set_index("experiment")["test_mae"])
        with ab2:
            st.dataframe(abl, width="stretch", hide_index=True)

        st.markdown("**Unseen 20% Test Split Check (BKC, First 72 Hours: May 27–30, 2026)**")
        bkc_ts = art["test_sample_preds"][art["test_sample_preds"]["zone_name"] == "BKC"].head(72).reset_index(drop=True)
        st.line_chart(bkc_ts[["ride_requests", "predicted_requests"]].rename(columns={"ride_requests": "Actual", "predicted_requests": "Predicted"}))


if __name__ == "__main__":
    main()
