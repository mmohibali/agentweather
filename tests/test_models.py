from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from agentweather.features.engineering import build_features_and_targets
from agentweather.models.metrics import circular_wind_direction_mae
from agentweather.models.sarimax_model import SeasonalARIMAX24h
from agentweather.models.trainer import split_time_series, train_city_suite


def _synthetic_training_df(hours: int = 360) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    ts = pd.date_range("2026-01-01 00:00", periods=hours, freq="h", tz="UTC")
    h = np.arange(hours)
    raw = pd.DataFrame(
        {
            "city": "karachi",
            "timestamp": ts,
            "temperature_c": 26.0 + 5.0 * np.sin(2 * np.pi * h / 24.0) + rng.normal(0, 0.5, hours),
            "dew_point_c": 18.0 + 2.0 * np.sin(2 * np.pi * h / 24.0),
            "humidity_pct": np.clip(60.0 - 15.0 * np.sin(2 * np.pi * h / 24.0) + rng.normal(0, 2.0, hours), 0, 100),
            "precipitation_mm": np.where(h % 29 == 0, 2.0, 0.0),
            "surface_pressure_hpa": 1012.0 + 2.0 * np.cos(2 * np.pi * h / 48.0),
            "cloud_cover_pct": np.clip(30.0 + 20.0 * np.sin(2 * np.pi * h / 36.0), 0, 100),
            "shortwave_radiation_wm2": np.maximum(0.0, 600.0 * np.sin(2 * np.pi * (h % 24 - 6) / 24.0)),
            "wind_speed_kmh": np.maximum(0.5, 12.0 + 4.0 * np.cos(2 * np.pi * h / 24.0) + rng.normal(0, 0.8, hours)),
            "wind_direction_deg": (350.0 + 10.0 * np.sin(2 * np.pi * h / 24.0)) % 360.0,
            "uv_index": np.maximum(0.0, 8.0 * np.sin(2 * np.pi * (h % 24 - 6) / 24.0)),
            "aqi": np.maximum(10.0, 95.0 + 30.0 * np.sin(2 * np.pi * h / 24.0) + rng.normal(0, 4.0, hours)),
            "pm2_5": np.maximum(5.0, 32.0 + 12.0 * np.sin(2 * np.pi * h / 24.0)),
            "is_raining": np.where(h % 29 == 0, 1.0, 0.0),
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
    return build_features_and_targets(raw, city_timezone="Asia/Karachi", horizon_hours=24, include_targets=True)


def test_time_split_is_strictly_chronological():
    df = _synthetic_training_df(hours=200)
    tr, va, te = split_time_series(df)
    assert df.loc[tr[-1], "timestamp"] < df.loc[va[0], "timestamp"]
    assert df.loc[va[-1], "timestamp"] < df.loc[te[0], "timestamp"]


def test_sarimax_vectorized_24h_rollout_matches_statsmodels_forecast():
    rng = np.random.default_rng(12)
    t = np.arange(300)
    y = 25.0 + 6.0 * np.sin(2 * np.pi * t / 24.0) + rng.normal(0, 0.6, 300)

    wrapper = SeasonalARIMAX24h(max_train_points=300, season_len=24).fit(y)
    vec_pred = wrapper.predict_from_history(y, np.array([len(y) - 1]), horizon=24)[0]

    # Exact statsmodels reference forecast on mean-centered series
    mu = float(np.mean(y))
    sm_res = SARIMAX(
        y - mu,
        order=(1, 0, 0),
        seasonal_order=(1, 0, 0, 24),
        trend="n",
        enforce_stationarity=True,
        enforce_invertibility=True,
    ).fit(disp=False, maxiter=80)
    ref_pred = mu + float(sm_res.forecast(steps=24)[-1])

    assert abs(vec_pred - ref_pred) < 1e-5


def test_circular_wind_direction_mae_across_north():
    assert circular_wind_direction_mae(np.array([359.0, 1.0]), np.array([1.0, 359.0])) == 2.0


def test_mini_tournament_runs_all_five_families_and_explains(tmp_path: Path):
    df = _synthetic_training_df(hours=320)
    bundle, report, explains = train_city_suite(
        city_df=df,
        city_key="karachi",
        artifacts_dir=tmp_path / "models",
        explain_dir=tmp_path / "explain",
        lstm_epochs=2,
        skip_explain=False,
    )
    assert "aqi" in report["metrics"]
    assert "temperature_c" in report["metrics"]
    assert "rain_probability_pct" in report["metrics"]
    cands = set(report["metrics"]["temperature_c"]["candidates"].keys())
    assert {"persistence_24h", "sarimax", "ridge", "random_forest", "lightgbm", "pytorch_lstm"}.issubset(cands)
    assert (tmp_path / "models" / "karachi" / "champion_bundle.joblib").exists()
    assert len(explains) >= 5
    assert "shap_global_top10" in explains[0]
    assert "lime_latest_rules" in explains[0]

    bt_path = tmp_path / "models" / "karachi" / "backtest_7d.json"
    assert bt_path.exists()
    bt_data = json.loads(bt_path.read_text(encoding="utf-8"))
    assert "aqi" in bt_data["metrics"] and "temperature_c" in bt_data["metrics"]
    aqi_bt = bt_data["metrics"]["aqi"]
    assert len(aqi_bt["target_timestamps_utc"]) == len(aqi_bt["actual"]) == len(aqi_bt["predicted"]) == len(aqi_bt["baseline"]) > 10