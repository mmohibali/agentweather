from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from agentweather.analysis.eda import run_full_eda
from agentweather.config import load_cities, load_thresholds


def _synthetic_multi_city_df(hours: int = 180) -> pd.DataFrame:
    frames = []
    ts = pd.date_range("2026-08-01 00:00", periods=hours, freq="h", tz="UTC")
    h = np.arange(hours)
    for idx, city in enumerate(["karachi", "lahore", "london"]):
        frames.append(
            pd.DataFrame(
                {
                    "city": city,
                    "timestamp": ts,
                    "aqi": 70.0 + idx * 40.0 + 25.0 * np.sin(2 * np.pi * h / 24.0),
                    "temperature_c": 25.0 - idx * 4.0 + 5.0 * np.sin(2 * np.pi * h / 24.0),
                    "precipitation_mm": np.where(h % 20 == 0, 1.2 * (idx + 1), 0.0),
                    "humidity_pct": 55.0 + idx * 10.0 - 10.0 * np.sin(2 * np.pi * h / 24.0),
                    "uv_index": np.maximum(0.0, 8.0 * np.sin(2 * np.pi * (h % 24 - 6) / 24.0)),
                    "wind_speed_kmh": 12.0 + 3.0 * np.cos(2 * np.pi * h / 24.0),
                    "wind_direction_deg": (h * 15.0) % 360.0,
                    "surface_pressure_hpa": 1012.0 + 2.0 * np.sin(2 * np.pi * h / 48.0),
                    "cloud_cover_pct": 30.0 + 20.0 * np.cos(2 * np.pi * h / 36.0),
                    "is_imputed": False,
                    "weather_source": "open_meteo",
                    "aqi_source": "open_meteo",
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_full_eda_generates_json_and_all_five_charts(tmp_path: Path):
    df = _synthetic_multi_city_df(hours=180)
    cities = load_cities()
    thresholds = load_thresholds()

    summary, audit_df = run_full_eda(df, cities, thresholds, tmp_path)

    assert set(summary["cities"].keys()) == {"karachi", "lahore", "london"}
    assert summary["hardest_metric_analysis"]["hardest_metric"] is not None
    assert not audit_df.empty
    for fname in [
        "eda_summary.json",
        "imputation_audit.json",
        "distributions_by_city.png",
        "diurnal_and_seasonal_profiles.png",
        "autocorrelation_24h_lags.png",
        "correlation_heatmap.png",
        "imputation_peak_audit.png",
    ]:
        assert (tmp_path / fname).exists(), f"Missing EDA artifact: {fname}"