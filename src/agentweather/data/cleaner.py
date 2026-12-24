from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PRIMARY_TARGET_COLS = [
    "aqi",
    "temperature_c",
    "precipitation_mm",
    "humidity_pct",
    "uv_index",
    "wind_speed_kmh",
    "wind_direction_deg",
]

LOG_INTERP_COLS = ["aqi", "pm2_5", "pm10", "no2", "o3", "so2", "co"]

SMOOTH_INTERP_COLS = [
    "temperature_c",
    "humidity_pct",
    "wind_speed_kmh",
    "surface_pressure_hpa",
    "cloud_cover_pct",
    "dew_point_c",
    "shortwave_radiation_wm2",
    "uv_index",
    "precipitation_mm",
    "rain_probability_pct",
]

PHYSICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "aqi": (0.0, 500.0),
    "temperature_c": (-40.0, 60.0),
    "precipitation_mm": (0.0, 250.0),
    "rain_probability_pct": (0.0, 100.0),
    "humidity_pct": (0.0, 100.0),
    "uv_index": (0.0, 20.0),
    "wind_speed_kmh": (0.0, 250.0),
    "wind_direction_deg": (0.0, 360.0),
    "surface_pressure_hpa": (870.0, 1085.0),
    "cloud_cover_pct": (0.0, 100.0),
    "pm2_5": (0.0, 1000.0),
    "pm10": (0.0, 2000.0),
}


def fuse_sources(
    weather_df: pd.DataFrame | None,
    aq_df: pd.DataFrame | None,
    openweather_record: dict[str, Any] | None = None,
    aqicn_record: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Align timestamps to UTC hours and fuse primary Open-Meteo with OpenWeather/AQICN."""
    if weather_df is None and openweather_record is None:
        raise ValueError("Both Open-Meteo and OpenWeather failed; no weather data available.")

    if weather_df is None and openweather_record is not None:
        logger.warning("Primary Open-Meteo weather unavailable; failing over to OpenWeather.")
        weather_df = pd.DataFrame([openweather_record])

    assert weather_df is not None
    df = weather_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.floor("h")
    df = df.sort_values("timestamp").drop_duplicates(subset=["city", "timestamp"], keep="last")

    if aq_df is not None and not aq_df.empty:
        aq = aq_df.copy()
        aq["timestamp"] = pd.to_datetime(aq["timestamp"], utc=True).dt.floor("h")
        aq = aq.sort_values("timestamp").drop_duplicates(subset=["city", "timestamp"], keep="last")
        df = pd.merge(df, aq, on=["city", "timestamp"], how="left")
    else:
        for col in ["aqi", "pm2_5", "pm10", "no2", "o3", "so2", "co", "uv_index"]:
            if col not in df.columns:
                df[col] = np.nan
        df["aqi_source"] = "missing"

    # Cross-check & fill latest hour from OpenWeather without introducing skew on historical rows
    df["owm_temp_delta_c"] = np.nan
    df["owm_humidity_delta_pct"] = np.nan
    if openweather_record is not None:
        owm_ts = pd.to_datetime(openweather_record["timestamp"], utc=True).floor("h")
        mask = df["timestamp"] == owm_ts
        if mask.any():
            idx = df.index[mask][-1]
            if pd.notna(df.at[idx, "temperature_c"]):
                df.at[idx, "owm_temp_delta_c"] = round(
                    float(openweather_record["temperature_c"]) - float(df.at[idx, "temperature_c"]), 2
                )
            else:
                df.at[idx, "temperature_c"] = openweather_record["temperature_c"]
                df.at[idx, "weather_source"] = "openweather_fallback"

            if pd.notna(df.at[idx, "humidity_pct"]):
                df.at[idx, "owm_humidity_delta_pct"] = round(
                    float(openweather_record["humidity_pct"]) - float(df.at[idx, "humidity_pct"]), 2
                )
            else:
                df.at[idx, "humidity_pct"] = openweather_record["humidity_pct"]

            if pd.isna(df.at[idx, "aqi"]) and pd.notna(openweather_record.get("aqi")):
                df.at[idx, "aqi"] = openweather_record["aqi"]
                df.at[idx, "aqi_source"] = openweather_record.get("aqi_source", "openweather")

    # Cross-check AQICN ground station (never overwrite canonical series if stale)
    df["aqicn_aqi"] = np.nan
    df["aqicn_is_stale"] = False
    if aqicn_record is not None:
        latest_idx = df.index[-1]
        df.at[latest_idx, "aqicn_aqi"] = aqicn_record["aqicn_aqi"]
        df.at[latest_idx, "aqicn_is_stale"] = bool(aqicn_record["aqicn_is_stale"])
        if pd.isna(df.at[latest_idx, "aqi"]) and not aqicn_record["aqicn_is_stale"]:
            df.at[latest_idx, "aqi"] = aqicn_record["aqicn_aqi"]
            df.at[latest_idx, "aqi_source"] = "aqicn_fallback"

    return df.sort_values("timestamp").reset_index(drop=True)


def reindex_hourly_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Reindex a single-city dataframe to a continuous UTC hourly grid."""
    if df.empty:
        return df
    city = str(df["city"].iloc[0])
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")
    full_range = pd.date_range(
        start=df["timestamp"].min(),
        end=df["timestamp"].max(),
        freq="h",
        tz="UTC",
    )
    out = df.set_index("timestamp").reindex(full_range).rename_axis("timestamp").reset_index()
    out["city"] = city
    return out


def enforce_physical_bounds(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Replace physically impossible sensor/API values with NaN before imputation."""
    out = df.copy()
    violations: dict[str, int] = {}
    for col, (low, high) in PHYSICAL_BOUNDS.items():
        if col not in out.columns:
            continue
        series = pd.to_numeric(out[col], errors="coerce")
        bad = (series < low) | (series > high)
        count = int(bad.sum())
        if count > 0:
            violations[col] = count
            series = series.mask(bad, np.nan)
        out[col] = series
    return out, violations


def _gap_lengths(is_na: pd.Series) -> pd.Series:
    """Return the length of the contiguous NaN run each missing entry belongs to."""
    groups = (is_na != is_na.shift()).cumsum()
    run_len = is_na.groupby(groups).transform("sum")
    return run_len.where(is_na, 0)


def _impute_circular_degrees(series: pd.Series, short_max: int, med_max: int) -> pd.Series:
    """Impute circular wind direction (0-360 deg) via unit-vector sin/cos interpolation."""
    rad = np.deg2rad(series)
    sin_s = pd.Series(np.sin(rad), index=series.index)
    cos_s = pd.Series(np.cos(rad), index=series.index)

    gaps = _gap_lengths(series.isna())
    short_mask = (gaps > 0) & (gaps <= short_max)
    med_mask = (gaps > short_max) & (gaps <= med_max)

    sin_interp = sin_s.interpolate(method="linear", limit=short_max, limit_area="inside")
    cos_interp = cos_s.interpolate(method="linear", limit=short_max, limit_area="inside")

    angles = (np.rad2deg(np.arctan2(sin_interp, cos_interp)) + 360.0) % 360.0
    result = series.copy()
    result.loc[short_mask] = angles.loc[short_mask]

    # Medium gaps: same hour yesterday
    prev_day = result.shift(24)
    result.loc[med_mask] = prev_day.loc[med_mask]
    return result


def impute_timeseries(
    df: pd.DataFrame,
    short_gap_max_hours: int = 3,
    medium_gap_max_hours: int = 24,
) -> pd.DataFrame:
    """Apply tiered imputation and record explicit imputation flags per target."""
    out = reindex_hourly_grid(df)
    out, violations = enforce_physical_bounds(out)
    if violations:
        logger.warning("Nullified out-of-range values before imputation: %s", violations)

    # Track original missingness of primary targets BEFORE imputation
    target_missing_before = pd.DataFrame(index=out.index)
    for col in PRIMARY_TARGET_COLS:
        if col in out.columns:
            target_missing_before[col] = out[col].isna()

    # 1. Log-scale imputation for skewed pollutant/AQI series
    for col in LOG_INTERP_COLS:
        if col not in out.columns:
            continue
        s = out[col].astype(float)
        gaps = _gap_lengths(s.isna())
        short_mask = (gaps > 0) & (gaps <= short_gap_max_hours)
        med_mask = (gaps > short_gap_max_hours) & (gaps <= medium_gap_max_hours)

        log_s = np.log1p(s.clip(lower=0.0))
        log_interp = log_s.interpolate(
            method="linear", limit=short_gap_max_hours, limit_area="inside"
        )
        filled = s.copy()
        filled.loc[short_mask] = np.expm1(log_interp.loc[short_mask])

        prev_day = filled.shift(24)
        filled.loc[med_mask] = prev_day.loc[med_mask]
        out[col] = filled.clip(lower=0.0)

    # 2. Smooth linear + same-hour-yesterday imputation for meteorological columns
    for col in SMOOTH_INTERP_COLS:
        if col not in out.columns:
            continue
        s = out[col].astype(float)
        gaps = _gap_lengths(s.isna())
        short_mask = (gaps > 0) & (gaps <= short_gap_max_hours)
        med_mask = (gaps > short_gap_max_hours) & (gaps <= medium_gap_max_hours)

        lin_interp = s.interpolate(
            method="linear", limit=short_gap_max_hours, limit_area="inside"
        )
        filled = s.copy()
        filled.loc[short_mask] = lin_interp.loc[short_mask]

        prev_day = filled.shift(24)
        filled.loc[med_mask] = prev_day.loc[med_mask]

        if col in PHYSICAL_BOUNDS:
            lo, hi = PHYSICAL_BOUNDS[col]
            filled = filled.clip(lower=lo, upper=hi)
        out[col] = filled

    # 3. Circular wind direction imputation
    if "wind_direction_deg" in out.columns:
        out["wind_direction_deg"] = _impute_circular_degrees(
            out["wind_direction_deg"].astype(float),
            short_max=short_gap_max_hours,
            med_max=medium_gap_max_hours,
        )

    # 4. Derive rain occurrence flag (used to train calibrated rain probability classifier)
    if "precipitation_mm" in out.columns:
        out["is_raining"] = (out["precipitation_mm"] >= 0.1).astype("float")
        out.loc[out["precipitation_mm"].isna(), "is_raining"] = np.nan

    # 5. Record imputation provenance flags (enforces "never train on imputed target values")
    any_target_imputed = pd.Series(False, index=out.index)
    for col in PRIMARY_TARGET_COLS:
        if col in out.columns:
            was_imputed = target_missing_before[col] & out[col].notna()
            out[f"{col}_was_imputed"] = was_imputed
            any_target_imputed = any_target_imputed | was_imputed

    out["is_imputed"] = any_target_imputed
    out["weather_source"] = out["weather_source"].fillna("imputed")
    out["aqi_source"] = out["aqi_source"].fillna("imputed")
    return out


def evaluate_imputation_quality(
    clean_df: pd.DataFrame,
    columns: list[str] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Hide known values across all 24 diurnal hours (2h short & 8h medium gaps) to audit imputer accuracy."""
    rng = np.random.default_rng(seed)
    eval_cols = columns or ["aqi", "temperature_c", "humidity_pct", "wind_speed_kmh", "uv_index"]
    work = clean_df.sort_values("timestamp").reset_index(drop=True).copy()

    if len(work) < 120:
        raise ValueError("Need at least 120 hourly rows to benchmark imputation quality.")

    records: list[dict[str, Any]] = []
    for gap_label, gap_len in [("short_2h", 2), ("medium_8h", 8)]:
        masked = work.copy()
        # Stride 35 is coprime to 24 (covers all diurnal hours evenly) and > 24 + gap_len
        # so masked gaps never overlap each other or a neighbor's t-24 reference.
        candidate_starts = np.arange(30, len(work) - gap_len - 5, 35)
        n_choose = min(24, len(candidate_starts))
        chosen_starts = rng.choice(candidate_starts, size=n_choose, replace=False)
        mask_idx = np.concatenate([np.arange(s, s + gap_len) for s in chosen_starts])

        for col in eval_cols:
            if col not in work.columns:
                continue
            masked.loc[mask_idx, col] = np.nan

        reconstructed = impute_timeseries(masked)
        for col in eval_cols:
            if col not in work.columns:
                continue
            truth = work.loc[mask_idx, col].astype(float)
            pred = reconstructed.loc[mask_idx, col].astype(float)
            valid = truth.notna() & pred.notna()
            if not valid.any():
                continue
            err = pred[valid] - truth[valid]
            mae = float(np.mean(np.abs(err)))
            rmse = float(np.sqrt(np.mean(err**2)))

            # Peak preservation check (top 15% of non-zero masked ground-truth values)
            pos_valid = valid & (truth > 0)
            if pos_valid.any():
                peak_thresh = float(np.quantile(truth[pos_valid], 0.85))
                peak_mask = pos_valid & (truth >= peak_thresh)
                peak_ratio = float((pred[peak_mask] / truth[peak_mask]).mean()) if peak_mask.any() else np.nan
            else:
                peak_ratio = np.nan

            records.append(
                {
                    "metric": col,
                    "gap_regime": gap_label,
                    "masked_points": int(valid.sum()),
                    "mae": round(mae, 3),
                    "rmse": round(rmse, 3),
                    "peak_preservation_ratio": round(peak_ratio, 3)
                    if not np.isnan(peak_ratio)
                    else None,
                }
            )

    return pd.DataFrame(records)