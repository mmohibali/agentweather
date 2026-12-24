from __future__ import annotations

import numpy as np
import pandas as pd

from agentweather.features.engineering import (
    build_features_and_targets,
    decompose_wind,
    get_feature_columns,
    reconstruct_wind,
)


def _synthetic_city_df(hours: int = 240) -> pd.DataFrame:
    ts = pd.date_range("2026-09-01 00:00", periods=hours, freq="h", tz="UTC")
    h = np.arange(hours)
    return pd.DataFrame(
        {
            "city": "karachi",
            "timestamp": ts,
            "temperature_c": 27.0 + 4.0 * np.sin(2 * np.pi * h / 24.0),
            "dew_point_c": 19.0 + 2.0 * np.sin(2 * np.pi * h / 24.0),
            "humidity_pct": 62.0 - 12.0 * np.sin(2 * np.pi * h / 24.0),
            "precipitation_mm": np.where(h % 48 == 0, 1.5, 0.0),
            "surface_pressure_hpa": 1012.0 + 2.0 * np.cos(2 * np.pi * h / 72.0),
            "cloud_cover_pct": 25.0 + 15.0 * np.sin(2 * np.pi * h / 36.0),
            "shortwave_radiation_wm2": np.maximum(0.0, 600.0 * np.sin(2 * np.pi * (h % 24 - 6) / 24.0)),
            "wind_speed_kmh": 12.0 + 4.0 * np.cos(2 * np.pi * h / 24.0),
            "wind_direction_deg": (350.0 + h * 3) % 360.0,
            "uv_index": np.maximum(0.0, 8.0 * np.sin(2 * np.pi * (h % 24 - 6) / 24.0)),
            "aqi": 85.0 + 30.0 * np.sin(2 * np.pi * h / 24.0),
            "pm2_5": 28.0 + 10.0 * np.sin(2 * np.pi * h / 24.0),
            "is_raining": np.where(h % 48 == 0, 1.0, 0.0),
            "is_imputed": False,
            "aqi_was_imputed": False,
            "temperature_c_was_imputed": False,
            "precipitation_mm_was_imputed": False,
            "humidity_pct_was_imputed": False,
            "uv_index_was_imputed": False,
            "wind_speed_kmh_was_imputed": False,
            "wind_direction_deg_was_imputed": False,
            "weather_source": "open_meteo",
            "aqi_source": "open_meteo",
        }
    )


def test_wind_vector_decomposition_and_reconstruction_roundtrip():
    speeds = np.array([10.0, 15.5, 8.2, 22.0, 5.0])
    dirs = np.array([0.0, 90.0, 180.0, 270.0, 356.0])
    u, v = decompose_wind(speeds, dirs)
    rec_s, rec_d = reconstruct_wind(u, v)

    np.testing.assert_allclose(rec_s, speeds, atol=1e-6)
    # Angular distance on circle must be ~0 deg
    ang_diff = np.abs((rec_d - dirs + 180.0) % 360.0 - 180.0)
    np.testing.assert_allclose(ang_diff, 0.0, atol=1e-6)


def test_counterfactual_zero_data_leakage():
    """Violently corrupt all rows after t=180; every feature at t=180 must stay bit-for-bit identical."""
    base = _synthetic_city_df(hours=240)
    perturbed = base.copy()
    perturbed.loc[181:, "temperature_c"] = 999.0
    perturbed.loc[181:, "aqi"] = 500.0
    perturbed.loc[181:, "humidity_pct"] = 0.0
    perturbed.loc[181:, "wind_speed_kmh"] = 200.0

    feat_base = build_features_and_targets(base, city_timezone="Asia/Karachi", horizon_hours=24)
    feat_pert = build_features_and_targets(perturbed, city_timezone="Asia/Karachi", horizon_hours=24)

    feature_cols = get_feature_columns(feat_base)
    assert len(feature_cols) > 40

    row_base = feat_base.loc[180, feature_cols].astype(float)
    row_pert = feat_pert.loc[180, feature_cols].astype(float)
    pd.testing.assert_series_equal(row_base, row_pert, check_exact=False, rtol=1e-12, atol=1e-12)


def test_target_shift_and_inference_only_tail():
    df = _synthetic_city_df(hours=100)
    df.loc[74, "aqi_was_imputed"] = True

    feat = build_features_and_targets(df, city_timezone="Asia/Karachi", horizon_hours=24)

    # Row 50's target_aqi_24h must equal Row 74's observed aqi
    assert feat.loc[50, "target_aqi_24h"] == df.loc[74, "aqi"]
    # And Row 50 must know its target was imputed at t+24 so training excludes it
    assert bool(feat.loc[50, "target_aqi_was_imputed"]) is True

    # Newest 24 rows have NaN targets and are flagged inference_only
    tail_24 = feat.tail(24)
    assert tail_24["target_temperature_c_24h"].isna().all()
    assert tail_24["is_inference_only"].all()
    assert not feat.iloc[:-24]["is_inference_only"].any()