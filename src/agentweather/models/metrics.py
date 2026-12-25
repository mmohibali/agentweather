from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score


@dataclass(frozen=True)
class TargetSpec:
    name: str                  # Logical metric name
    target_col: str            # Shifted 24h target column in weather_features
    current_col: str           # Value at time t (used for 24h persistence baseline)
    imputed_flag_col: str      # Boolean flag marking imputed target at t+24
    task: str                  # "regression" or "classification"
    clip_min: float | None
    clip_max: float | None
    unit: str


TARGET_SPECS: list[TargetSpec] = [
    TargetSpec("aqi", "target_aqi_24h", "aqi", "target_aqi_was_imputed", "regression", 0.0, 500.0, "US AQI"),
    TargetSpec("temperature_c", "target_temperature_c_24h", "temperature_c", "target_temperature_c_was_imputed", "regression", -40.0, 60.0, "°C"),
    TargetSpec("precipitation_mm", "target_precipitation_mm_24h", "precipitation_mm", "target_precipitation_mm_was_imputed", "regression", 0.0, 250.0, "mm/h"),
    TargetSpec("rain_probability_pct", "target_is_raining_24h", "is_raining", "target_is_raining_was_imputed", "classification", 0.0, 100.0, "%"),
    TargetSpec("humidity_pct", "target_humidity_pct_24h", "humidity_pct", "target_humidity_pct_was_imputed", "regression", 0.0, 100.0, "%"),
    TargetSpec("uv_index", "target_uv_index_24h", "uv_index", "target_uv_index_was_imputed", "regression", 0.0, 20.0, "UV"),
    TargetSpec("wind_speed_kmh", "target_wind_speed_kmh_24h", "wind_speed_kmh", "target_wind_speed_kmh_was_imputed", "regression", 0.0, 250.0, "km/h"),
    TargetSpec("wind_u", "target_wind_u_24h", "wind_u", "target_wind_u_was_imputed", "regression", -250.0, 250.0, "km/h"),
    TargetSpec("wind_v", "target_wind_v_24h", "wind_v", "target_wind_v_was_imputed", "regression", -250.0, 250.0, "km/h"),
]


def clip_predictions(preds: np.ndarray, clip_min: float | None, clip_max: float | None) -> np.ndarray:
    out = np.asarray(preds, dtype=float)
    if clip_min is not None:
        out = np.maximum(out, clip_min)
    if clip_max is not None:
        out = np.minimum(out, clip_max)
    return out


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    err = yp - yt
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return {"rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 4)}


def rain_probability_metrics(y_true_bin: np.ndarray, prob_pct: np.ndarray) -> dict[str, float]:
    """Evaluate rain probability (0-100%) on both RMSE/MAE/R2 and Brier/ROC-AUC."""
    yt_bin = np.asarray(y_true_bin, dtype=float)
    prob = np.clip(np.asarray(prob_pct, dtype=float) / 100.0, 0.0, 1.0)
    reg = regression_metrics(yt_bin * 100.0, prob * 100.0)
    brier = float(brier_score_loss(yt_bin, prob))
    try:
        auc = float(roc_auc_score(yt_bin, prob)) if len(np.unique(yt_bin)) > 1 else 0.5
    except ValueError:
        auc = 0.5
    reg["brier"] = round(brier, 4)
    reg["roc_auc"] = round(auc, 4)
    return reg


def circular_wind_direction_mae(true_deg: np.ndarray, pred_deg: np.ndarray) -> float:
    """Shortest angular distance MAE on the 0-360 deg circle (359 deg vs 1 deg = 2 deg)."""
    diff = (np.asarray(pred_deg, dtype=float) - np.asarray(true_deg, dtype=float) + 180.0) % 360.0 - 180.0
    return round(float(np.mean(np.abs(diff))), 2)


def rmse_skill_pct(model_rmse: float, baseline_rmse: float) -> float:
    """Percentage RMSE improvement over 24h persistence baseline (>0 means model beats baseline)."""
    if baseline_rmse <= 1e-12:
        return 0.0
    return round(float((baseline_rmse - model_rmse) / baseline_rmse * 100.0), 2)