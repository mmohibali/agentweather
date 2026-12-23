from __future__ import annotations

import numpy as np
import pandas as pd

from agentweather.data.cleaner import (
    enforce_physical_bounds,
    evaluate_imputation_quality,
    fuse_sources,
    impute_timeseries,
)


def _sample_hourly_df(hours: int = 168) -> pd.DataFrame:
    ts = pd.date_range("2026-10-01 00:00", periods=hours, freq="h", tz="UTC")
    h = np.arange(hours)
    return pd.DataFrame(
        {
            "city": "karachi",
            "timestamp": ts,
            "temperature_c": 28.0 + 5.0 * np.sin(2 * np.pi * h / 24.0),
            "humidity_pct": 60.0 - 15.0 * np.sin(2 * np.pi * h / 24.0),
            "precipitation_mm": np.where(h % 50 == 0, 2.5, 0.0),
            "rain_probability_pct": np.where(h % 50 == 0, 80.0, 5.0),
            "wind_speed_kmh": 14.0 + 3.0 * np.cos(2 * np.pi * h / 24.0),
            "wind_direction_deg": (355.0 + (h % 10)) % 360.0,
            "uv_index": np.maximum(0.0, 9.0 * np.sin(2 * np.pi * (h % 24 - 6) / 24.0)),
            "aqi": 90.0 + 40.0 * np.sin(2 * np.pi * h / 24.0),
            "pm2_5": 35.0 + 15.0 * np.sin(2 * np.pi * h / 24.0),
            "weather_source": "open_meteo",
            "aqi_source": "open_meteo",
        }
    )


def test_tiered_imputation_short_medium_and_long_gaps():
    df = _sample_hourly_df(hours=168)
    # 2h short gap -> interpolated
    df.loc[40:41, "temperature_c"] = np.nan
    # 6h medium gap -> same hour yesterday
    df.loc[70:75, "aqi"] = np.nan
    # 30h long gap -> remains NaN (never invented)
    df.loc[110:139, "humidity_pct"] = np.nan

    out = impute_timeseries(df)

    assert out.loc[40:41, "temperature_c"].notna().all()
    assert out.loc[40:41, "temperature_c_was_imputed"].all()
    assert out.loc[70:75, "aqi"].notna().all()
    assert out.loc[70:75, "aqi_was_imputed"].all()
    assert out.loc[110:139, "humidity_pct"].isna().all()
    assert bool(out.loc[40, "is_imputed"]) is True


def test_circular_wind_direction_interpolation_across_north():
    df = _sample_hourly_df(hours=48)
    df["wind_direction_deg"] = 358.0
    df.loc[10, "wind_direction_deg"] = 358.0
    df.loc[11, "wind_direction_deg"] = np.nan
    df.loc[12, "wind_direction_deg"] = 2.0

    out = impute_timeseries(df)
    val = out.loc[11, "wind_direction_deg"]
    # Midpoint between 358° and 2° must be ~0° (or 360°), never 180°
    assert val < 3.0 or val > 357.0


def test_physical_bounds_nullifies_impossible_readings():
    df = _sample_hourly_df(hours=10)
    df.loc[2, "humidity_pct"] = 145.0
    df.loc[3, "aqi"] = -12.0

    cleaned, violations = enforce_physical_bounds(df)
    assert violations == {"humidity_pct": 1, "aqi": 1}
    assert pd.isna(cleaned.loc[2, "humidity_pct"])
    assert pd.isna(cleaned.loc[3, "aqi"])


def test_stale_aqicn_does_not_overwrite_missing_aqi():
    df = _sample_hourly_df(hours=5)
    df.loc[4, "aqi"] = np.nan
    stale_aqicn = {
        "city": "karachi",
        "timestamp": df.loc[4, "timestamp"],
        "aqicn_aqi": 199.0,
        "aqicn_station": "Karachi US Consulate",
        "aqicn_age_hours": 18.5,
        "aqicn_is_stale": True,
    }
    fused = fuse_sources(df.drop(columns=["aqi", "aqi_source"]), df[["city", "timestamp", "aqi", "aqi_source"]], aqicn_record=stale_aqicn)
    assert pd.isna(fused.loc[4, "aqi"])
    assert bool(fused.loc[4, "aqicn_is_stale"]) is True


def test_imputation_benchmark_runs_and_preserves_peaks():
    df = _sample_hourly_df(hours=240)
    report = evaluate_imputation_quality(df)
    assert not report.empty
    assert set(report["gap_regime"]) == {"short_2h", "medium_8h"}
    aqi_short = report[(report["metric"] == "aqi") & (report["gap_regime"] == "short_2h")].iloc[0]
    assert aqi_short["peak_preservation_ratio"] > 0.85