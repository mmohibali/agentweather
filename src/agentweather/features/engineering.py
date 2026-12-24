from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

CORE_METRIC_COLS = [
    "aqi",
    "temperature_c",
    "precipitation_mm",
    "humidity_pct",
    "uv_index",
    "wind_speed_kmh",
    "wind_u",
    "wind_v",
]

TARGET_SOURCE_MAP: dict[str, str] = {
    "target_aqi_24h": "aqi",
    "target_temperature_c_24h": "temperature_c",
    "target_precipitation_mm_24h": "precipitation_mm",
    "target_is_raining_24h": "is_raining",
    "target_humidity_pct_24h": "humidity_pct",
    "target_uv_index_24h": "uv_index",
    "target_wind_speed_kmh_24h": "wind_speed_kmh",
    "target_wind_u_24h": "wind_u",
    "target_wind_v_24h": "wind_v",
}

METADATA_COLS = {
    "city",
    "timestamp",
    "timestamp_epoch",
    "weather_source",
    "aqi_source",
    "is_imputed",
    "is_inference_only",
    "owm_temp_delta_c",
    "owm_humidity_delta_pct",
    "aqicn_aqi",
    "aqicn_is_stale",
}


def decompose_wind(
    speed_kmh: pd.Series | np.ndarray,
    direction_deg: pd.Series | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert meteorological wind speed & direction (0-360 deg) into vector (u, v)."""
    rad = np.deg2rad(np.asarray(direction_deg, dtype=float))
    spd = np.asarray(speed_kmh, dtype=float)
    wind_u = -spd * np.sin(rad)
    wind_v = -spd * np.cos(rad)
    return wind_u, wind_v


def reconstruct_wind(
    wind_u: pd.Series | np.ndarray | float,
    wind_v: pd.Series | np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct wind speed (km/h) and meteorological direction (0-360 deg) from (u, v)."""
    u = np.asarray(wind_u, dtype=float)
    v = np.asarray(wind_v, dtype=float)
    speed = np.sqrt(u**2 + v**2)
    direction = (np.rad2deg(np.arctan2(-u, -v)) + 360.0) % 360.0
    return speed, direction


def build_features_and_targets(
    df: pd.DataFrame,
    city_timezone: str = "UTC",
    horizon_hours: int = 24,
    include_targets: bool = True,
) -> pd.DataFrame:
    """Compute strictly backward-looking features and optionally 24h-shifted targets."""
    if df.empty:
        return df.copy()

    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True).dt.floor("h")
    out = out.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
    out["timestamp_epoch"] = (out["timestamp"].astype("int64") // 10**9).astype("int64")

    # 1. Wind vector decomposition (resolves 359 deg / 1 deg discontinuity)
    wind_u, wind_v = decompose_wind(out["wind_speed_kmh"], out["wind_direction_deg"])
    out["wind_u"] = wind_u
    out["wind_v"] = wind_v

    # Ensure binary rain indicator exists
    if "is_raining" not in out.columns and "precipitation_mm" in out.columns:
        out["is_raining"] = (out["precipitation_mm"] >= 0.1).astype(float)
        out.loc[out["precipitation_mm"].isna(), "is_raining"] = np.nan

    # 2. Cyclical calendar features (UTC + local solar hour for UV & diurnal temperature)
    ts_utc = out["timestamp"]
    ts_local = ts_utc.dt.tz_convert(city_timezone)

    hour_utc = ts_utc.dt.hour.astype(float)
    hour_local = ts_local.dt.hour.astype(float)
    dow = ts_local.dt.dayofweek.astype(float)
    doy = ts_local.dt.dayofyear.astype(float)
    month = ts_local.dt.month.astype(float)

    out["hour_utc_sin"] = np.sin(2.0 * np.pi * hour_utc / 24.0)
    out["hour_utc_cos"] = np.cos(2.0 * np.pi * hour_utc / 24.0)
    out["hour_local_sin"] = np.sin(2.0 * np.pi * hour_local / 24.0)
    out["hour_local_cos"] = np.cos(2.0 * np.pi * hour_local / 24.0)
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    out["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
    out["is_weekend"] = (dow >= 5).astype(int)

    # 3. Domain meteorological physics features (same-timestamp, zero leakage)
    if "dew_point_c" in out.columns:
        out["dew_point_spread_c"] = out["temperature_c"] - out["dew_point_c"]
    if "surface_pressure_hpa" in out.columns:
        out["pressure_tendency_3h"] = out["surface_pressure_hpa"] - out["surface_pressure_hpa"].shift(3)
        out["pressure_tendency_6h"] = out["surface_pressure_hpa"] - out["surface_pressure_hpa"].shift(6)
    if "aqi" in out.columns and "humidity_pct" in out.columns:
        out["aqi_humidity_interaction"] = (out["aqi"] * out["humidity_pct"]) / 100.0

    # 4. Strictly past lags (t - k)
    lag_specs: dict[str, Sequence[int]] = {
        "aqi": (1, 3, 6, 24, 48, 168),
        "temperature_c": (1, 3, 6, 24, 48, 168),
        "humidity_pct": (1, 3, 6, 24, 48),
        "precipitation_mm": (1, 3, 6, 24),
        "uv_index": (1, 3, 24, 48),
        "wind_speed_kmh": (1, 3, 6, 24),
        "wind_u": (1, 6, 24),
        "wind_v": (1, 6, 24),
        "pm2_5": (1, 6, 24),
    }
    lag_cols: dict[str, pd.Series] = {}
    for col, lags in lag_specs.items():
        if col not in out.columns:
            continue
        for k in lags:
            lag_cols[f"{col}_lag_{k}h"] = out[col].shift(k)

    # 5. Strictly backward rolling windows ([t - w + 1 .. t])
    roll_cols: dict[str, pd.Series] = {}
    for col in ["aqi", "temperature_c", "humidity_pct", "wind_speed_kmh", "wind_u", "wind_v", "surface_pressure_hpa"]:
        if col not in out.columns:
            continue
        for w in (6, 24):
            min_p = max(2, w // 2)
            roll_cols[f"{col}_roll{w}_mean"] = out[col].rolling(w, min_periods=min_p).mean()
            roll_cols[f"{col}_roll{w}_std"] = out[col].rolling(w, min_periods=min_p).std()

    if "aqi" in out.columns:
        roll_cols["aqi_roll24_max"] = out["aqi"].rolling(24, min_periods=6).max()
    if "precipitation_mm" in out.columns:
        roll_cols["precipitation_mm_roll6_sum"] = out["precipitation_mm"].rolling(6, min_periods=1).sum()
        roll_cols["precipitation_mm_roll24_sum"] = out["precipitation_mm"].rolling(24, min_periods=6).sum()
    if "uv_index" in out.columns:
        roll_cols["uv_index_roll24_max"] = out["uv_index"].rolling(24, min_periods=6).max()

    # 6. Backward rates of change (x(t) - x(t - k))
    roc_cols: dict[str, pd.Series] = {}
    for col in ["aqi", "temperature_c", "humidity_pct", "wind_speed_kmh", "uv_index"]:
        if col not in out.columns:
            continue
        roc_cols[f"{col}_diff_1h"] = out[col] - out[col].shift(1)
        roc_cols[f"{col}_diff_3h"] = out[col] - out[col].shift(3)

    # Combine all engineered columns cleanly in one concat to avoid DataFrame fragmentation
    engineered = pd.concat(
        [out, pd.DataFrame(lag_cols), pd.DataFrame(roll_cols), pd.DataFrame(roc_cols)],
        axis=1,
    )

    # 7. Build 24h-ahead targets and shifted imputation flags (never train on imputed targets)
    if include_targets:
        target_cols: dict[str, pd.Series] = {}
        for target_name, src_col in TARGET_SOURCE_MAP.items():
            if src_col in engineered.columns:
                target_cols[target_name] = engineered[src_col].shift(-horizon_hours)

        # Propagate imputation provenance to targets without object-dtype downcasting
        imp_flags: dict[str, pd.Series] = {}
        for src_col, target_key in [
            ("aqi", "aqi"),
            ("temperature_c", "temperature_c"),
            ("precipitation_mm", "precipitation_mm"),
            ("humidity_pct", "humidity_pct"),
            ("uv_index", "uv_index"),
            ("wind_speed_kmh", "wind_speed_kmh"),
        ]:
            flag_col = f"{src_col}_was_imputed"
            if flag_col in engineered.columns:
                imp_flags[f"target_{target_key}_was_imputed"] = (
                    engineered[flag_col].astype(bool).shift(-horizon_hours, fill_value=False)
                )
            else:
                imp_flags[f"target_{target_key}_was_imputed"] = pd.Series(False, index=engineered.index)

        # Wind vector target is imputed if either speed or direction was imputed at t+24
        ws_imp = engineered.get("wind_speed_kmh_was_imputed", pd.Series(False, index=engineered.index))
        wd_imp = engineered.get("wind_direction_deg_was_imputed", pd.Series(False, index=engineered.index))
        wind_vec_imp = (ws_imp.astype(bool) | wd_imp.astype(bool)).shift(-horizon_hours, fill_value=False)
        imp_flags["target_wind_u_was_imputed"] = wind_vec_imp
        imp_flags["target_wind_v_was_imputed"] = wind_vec_imp
        imp_flags["target_is_raining_was_imputed"] = imp_flags["target_precipitation_mm_was_imputed"]

        engineered = pd.concat(
            [engineered, pd.DataFrame(target_cols), pd.DataFrame(imp_flags)],
            axis=1,
        )

        # Newest 24 rows have no realized target yet -> strictly inference-only
        max_ts = engineered["timestamp"].max()
        cutoff = max_ts - pd.Timedelta(hours=horizon_hours)
        engineered["is_inference_only"] = engineered["timestamp"] > cutoff
    else:
        engineered["is_inference_only"] = True

    return engineered


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return deterministic, leak-free model input feature column names."""
    excluded_prefixes = ("target_",)
    excluded_suffixes = ("_was_imputed",)
    excluded_exact = METADATA_COLS | {"wind_direction_deg", "rain_probability_pct", "is_raining"}

    feature_cols: list[str] = []
    for col in df.columns:
        if col in excluded_exact:
            continue
        if col.startswith(excluded_prefixes) or col.endswith(excluded_suffixes):
            continue
        if pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
            feature_cols.append(col)
    return feature_cols