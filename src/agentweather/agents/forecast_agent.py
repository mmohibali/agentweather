from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from agentweather.features.engineering import reconstruct_wind
from agentweather.features.hopsworks_store import HopsworksStore
from agentweather.models.metrics import clip_predictions

logger = logging.getLogger(__name__)

CURVE_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "aqi": (0.0, 500.0),
    "temperature_c": (-40.0, 60.0),
    "precipitation_mm": (0.0, 250.0),
    "humidity_pct": (0.0, 100.0),
    "uv_index": (0.0, 20.0),
    "wind_speed_kmh": (0.0, 250.0),
}

OBSERVED_HISTORY_COLS = [
    "aqi",
    "temperature_c",
    "precipitation_mm",
    "humidity_pct",
    "uv_index",
    "wind_speed_kmh",
]


def load_city_bundle(
    city_key: str,
    models_dir: Path,
    store: HopsworksStore | None = None,
) -> dict[str, Any]:
    """Load city champion bundle from local cache or auto-download latest version from Hopsworks Model Registry."""
    local_path = models_dir / city_key / "champion_bundle.joblib"
    if local_path.exists():
        return joblib.load(local_path)

    if store is None:
        raise FileNotFoundError(
            f"Bundle not found at {local_path} and no HopsworksStore provided to download it."
        )

    model_name = f"agentweather_{city_key}_bundle"
    models = store.mr.get_models(name=model_name)
    if not models:
        raise FileNotFoundError(f"No registered model named '{model_name}' in Hopsworks Model Registry.")

    latest = max(models, key=lambda m: int(m.version))
    download_dir = Path(latest.download())
    downloaded_bundle = download_dir / "champion_bundle.joblib"
    if not downloaded_bundle.exists():
        candidates = list(download_dir.rglob("champion_bundle.joblib"))
        if not candidates:
            raise FileNotFoundError(f"champion_bundle.joblib missing inside downloaded registry dir {download_dir}")
        downloaded_bundle = candidates[0]

    local_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(downloaded_bundle)
    joblib.dump(bundle, local_path, compress=3)
    logger.info("Downloaded & cached %s v%s -> %s", model_name, latest.version, local_path)
    return bundle


def _prepare_inference_matrix(
    city_df: pd.DataFrame,
    feature_cols: list[str],
    feature_medians: np.ndarray,
) -> np.ndarray:
    """Align feature columns into a contiguous float matrix and impute NaNs with saved training medians."""
    n_rows = len(city_df)
    cols: list[np.ndarray] = []
    for idx, col in enumerate(feature_cols):
        if col in city_df.columns:
            arr = pd.to_numeric(city_df[col], errors="coerce").to_numpy(dtype=float)
        else:
            arr = np.full(n_rows, float(feature_medians[idx]), dtype=float)
        cols.append(arr)

    X = np.column_stack(cols)
    nan_rows, nan_cols = np.where(~np.isfinite(X))
    X[nan_rows, nan_cols] = feature_medians[nan_cols]
    return X


def _predict_single_champion(
    metric_name: str,
    champ_entry: dict[str, Any],
    city_df: pd.DataFrame,
    X_full: np.ndarray,
) -> float:
    model_name = champ_entry["model_name"]
    model = champ_entry["model"]
    task = champ_entry["task"]
    last_idx = len(city_df) - 1

    if model_name == "persistence_24h":
        src_col = model["source_col"]
        scale = float(model.get("scale", 1.0))
        raw = float(city_df[src_col].iloc[last_idx]) * scale
    elif model_name == "sarimax":
        src_col = "is_raining" if task == "classification" else metric_name
        scale = 100.0 if task == "classification" else 1.0
        if src_col in city_df.columns:
            series = pd.to_numeric(city_df[src_col], errors="coerce").ffill().bfill().to_numpy(dtype=float)
        else:
            raise KeyError(f"SARIMAX source column '{src_col}' missing from inference dataframe.")
        raw = float(model.predict_from_history(series, np.array([last_idx]), horizon=24)[0]) * scale
    elif model_name == "pytorch_lstm":
        raw = float(model.predict_indices(X_full, np.array([last_idx]))[0])
    else:
        x_last = X_full[last_idx : last_idx + 1]
        if task == "classification" and hasattr(model, "predict_proba"):
            raw = float(model.predict_proba(x_last)[0, 1] * 100.0)
        else:
            raw = float(model.predict(x_last)[0])

    clipped = clip_predictions(np.array([raw]), champ_entry.get("clip_min"), champ_entry.get("clip_max"))
    return round(float(clipped[0]), 3)


def _extract_observed_history(window_df: pd.DataFrame) -> tuple[list[str], dict[str, list[float | None]]]:
    """Serialize trailing observed hourly window (up to 72h) for observed-to-forecast timelines."""
    ts_list = [pd.to_datetime(t, utc=True).isoformat() for t in window_df["timestamp"]]
    curves: dict[str, list[float | None]] = {}
    for col in OBSERVED_HISTORY_COLS:
        if col not in window_df.columns:
            continue
        vals = pd.to_numeric(window_df[col], errors="coerce").to_numpy(dtype=float)
        curves[col] = [round(float(v), 2) if np.isfinite(v) else None for v in vals]
    return ts_list, curves


def run_forecast_agent(
    features_df: pd.DataFrame,
    cities: dict[str, Any],
    models_dir: Path,
    store: HopsworksStore | None = None,
    horizon_hours: int = 24,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Generate 24h point forecasts + 1h..24h curves + 72h observed history and return ledger rows."""
    forecasts: dict[str, Any] = {}
    ledger_rows: list[dict[str, Any]] = []
    run_ts = datetime.now(timezone.utc)

    for city_key, city_cfg in cities.items():
        cdf = features_df[features_df["city"] == city_key].sort_values("timestamp").reset_index(drop=True)
        if len(cdf) < 25:
            logger.warning("Insufficient rows (%d) for %s forecasting.", len(cdf), city_key)
            continue

        bundle = load_city_bundle(city_key, models_dir=models_dir, store=store)
        feature_cols: list[str] = bundle["feature_cols"]
        feature_medians = np.asarray(bundle["feature_medians"], dtype=float)
        champions: dict[str, Any] = bundle["champions"]
        curve_models: dict[str, Any] = bundle.get("curve_models", {})

        window_df = cdf.tail(min(len(cdf), 72)).reset_index(drop=True)
        X_win = _prepare_inference_matrix(window_df, feature_cols, feature_medians)

        origin_ts = pd.to_datetime(window_df["timestamp"].iloc[-1], utc=True)
        target_ts = origin_ts + pd.Timedelta(hours=horizon_hours)

        latest_obs = {
            "timestamp_utc": origin_ts.isoformat(),
            "aqi": round(float(window_df["aqi"].iloc[-1]), 1),
            "temperature_c": round(float(window_df["temperature_c"].iloc[-1]), 2),
            "precipitation_mm": round(float(window_df["precipitation_mm"].iloc[-1]), 2),
            "humidity_pct": round(float(window_df["humidity_pct"].iloc[-1]), 1),
            "uv_index": round(float(window_df["uv_index"].iloc[-1]), 2),
            "wind_speed_kmh": round(float(window_df["wind_speed_kmh"].iloc[-1]), 2),
            "wind_direction_deg": round(float(window_df["wind_direction_deg"].iloc[-1]), 1)
            if "wind_direction_deg" in window_df.columns
            else 0.0,
        }

        preds_24h: dict[str, float] = {}
        model_used: dict[str, str] = {}
        for metric_name, champ_entry in champions.items():
            preds_24h[metric_name] = _predict_single_champion(metric_name, champ_entry, window_df, X_win)
            model_used[metric_name] = champ_entry["model_name"]

        if "wind_u" in preds_24h and "wind_v" in preds_24h:
            _, rec_dir = reconstruct_wind(preds_24h["wind_u"], preds_24h["wind_v"])
            preds_24h["wind_direction_deg"] = round(float(rec_dir), 1)
        else:
            preds_24h["wind_direction_deg"] = latest_obs["wind_direction_deg"]

        x_last = X_win[-1:]
        curve_timestamps = [(origin_ts + pd.Timedelta(hours=h)).isoformat() for h in range(1, horizon_hours + 1)]
        hourly_curves: dict[str, list[float]] = {}
        for col, c_model in curve_models.items():
            raw_curve = np.asarray(c_model.predict(x_last)[0], dtype=float)
            c_min, c_max = CURVE_BOUNDS.get(col, (None, None))
            raw_curve = clip_predictions(raw_curve, c_min, c_max)
            if col in preds_24h and len(raw_curve) == horizon_hours:
                raw_curve[-1] = preds_24h[col]
            hourly_curves[col] = [round(float(v), 2) for v in raw_curve]

        obs_hist_ts, obs_hist_curves = _extract_observed_history(window_df)

        forecast_id = f"{city_key}_{int(origin_ts.timestamp())}_{uuid.uuid4().hex[:6]}"
        forecasts[city_key] = {
            "forecast_id": forecast_id,
            "city": city_key,
            "display_name": city_cfg.display_name,
            "timezone": city_cfg.timezone,
            "forecast_made_at_utc": run_ts.isoformat(),
            "origin_timestamp_utc": origin_ts.isoformat(),
            "target_timestamp_utc": target_ts.isoformat(),
            "current_observation": latest_obs,
            "forecast_24h": preds_24h,
            "models_used": model_used,
            "hourly_timestamps_utc": curve_timestamps,
            "hourly_curves": hourly_curves,
            "observed_history_timestamps_utc": obs_hist_ts,
            "observed_history_curves": obs_hist_curves,
            "bundle_trained_at_utc": bundle.get("trained_at_utc", ""),
            "mean_val_skill_pct": bundle.get("summary", {}).get("mean_val_skill_pct", 0.0),
        }

        ledger_rows.append(
            {
                "forecast_id": forecast_id,
                "city": city_key,
                "forecast_made_at": run_ts.isoformat(),
                "origin_timestamp": origin_ts.isoformat(),
                "target_timestamp": target_ts.isoformat(),
                "target_timestamp_epoch": int(target_ts.timestamp()),
                "pred_aqi": float(preds_24h.get("aqi", 0.0)),
                "pred_temperature_c": float(preds_24h.get("temperature_c", 0.0)),
                "pred_precipitation_mm": float(preds_24h.get("precipitation_mm", 0.0)),
                "pred_rain_probability_pct": float(preds_24h.get("rain_probability_pct", 0.0)),
                "pred_humidity_pct": float(preds_24h.get("humidity_pct", 0.0)),
                "pred_uv_index": float(preds_24h.get("uv_index", 0.0)),
                "pred_wind_speed_kmh": float(preds_24h.get("wind_speed_kmh", 0.0)),
                "pred_wind_direction_deg": float(preds_24h.get("wind_direction_deg", 0.0)),
                "aqi_model": model_used.get("aqi", ""),
                "temp_model": model_used.get("temperature_c", ""),
            }
        )

    return forecasts, ledger_rows