"""
Shared Mumbai zones, hotspots, Haversine distance, and single-row feature builder
for Case Study No. 50: Ride Demand Features.
"""

import numpy as np

HOTSPOTS = {
    "Airport (T2)": (19.0896, 72.8656),
    "BKC": (19.0653, 72.8682),
    "Lower Parel": (18.9977, 72.8376),
    "Dadar Station": (19.0178, 72.8478),
}

ZONES = {
    "Andheri West": (19.1364, 72.8296),
    "Bandra":       (19.0596, 72.8295),
    "Lower Parel":  (19.0025, 72.8305),
    "BKC":          (19.0642, 72.8660),
    "Airport":      (19.0896, 72.8656),
    "Dadar":        (19.0178, 72.8478),
    "Powai":        (19.1176, 72.9060),
    "Worli":        (19.0166, 72.8161),
    "Goregaon":     (19.1663, 72.8526),
    "Colaba":       (18.9067, 72.8147),
}

MUMBAI_HOLIDAYS = {
    "2026-01-26", "2026-02-19", "2026-03-03", "2026-03-19",
    "2026-04-14", "2026-05-01", "2026-06-27",
}


def haversine_km(lat1, lon1, lat2, lon2):
    """Straight-line distance (km) between two GPS points on Earth."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin(np.radians(lat2 - lat1) / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2.0) ** 2
    return 2.0 * 6371.0 * np.arcsin(np.sqrt(a))


def build_single_feature_row(zone, hour, dow, is_holiday, rain_mm, event_flag, lag_1h, lag_24h, lag_168h, zone_means):
    """Build the 13 core engineered features for one live prediction request."""
    lat, lon = ZONES[zone]
    d_hub = round(min(float(haversine_km(lat, lon, hlat, hlon)) for hlat, hlon in HOTSPOTS.values()), 2)
    is_peak = 1 if (8 <= hour <= 10 or 17 <= hour <= 20) else 0
    return {
        "hour": hour,
        "hour_sin": round(float(np.sin(2.0 * np.pi * hour / 24.0)), 4),
        "hour_cos": round(float(np.cos(2.0 * np.pi * hour / 24.0)), 4),
        "is_weekend": 1 if dow >= 5 else 0,
        "is_holiday": int(is_holiday),
        "zone_target_enc": round(float(zone_means[zone]), 2),
        "distance_to_nearest_hotspot": d_hub,
        "demand_lag_1h": float(lag_1h),
        "demand_lag_24h": float(lag_24h),
        "demand_lag_168h": float(lag_168h),
        "rain_mm": float(rain_mm),
        "event_nearby_flag": int(event_flag),
        "rain_x_peak": round(float(rain_mm * is_peak), 2),
    }
