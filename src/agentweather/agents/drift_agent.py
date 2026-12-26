from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

MONITORED_FEATURES = [
    "aqi",
    "temperature_c",
    "humidity_pct",
    "wind_speed_kmh",
    "surface_pressure_hpa",
]

REALIZED_METRIC_PAIRS: list[tuple[str, str]] = [
    ("aqi", "pred_aqi"),
    ("temperature_c", "pred_temperature_c"),
    ("precipitation_mm", "pred_precipitation_mm"),
    ("humidity_pct", "pred_humidity_pct"),
    ("uv_index", "pred_uv_index"),
    ("wind_speed_kmh", "pred_wind_speed_kmh"),
]


def _compute_psi_and_bins(
    reference: np.ndarray,
    recent: np.ndarray,
    bins: int = 5,
) -> tuple[float, dict[str, Any]]:
    """Compute Laplace-smoothed PSI and export reference vs. live quantile bin distributions."""
    ref = np.asarray(reference, dtype=float)
    rec = np.asarray(recent, dtype=float)
    ref = ref[np.isfinite(ref)]
    rec = rec[np.isfinite(rec)]
    if len(ref) < 20 or len(rec) < 10:
        return 0.0, {}

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    raw_edges = np.unique(np.quantile(ref, quantiles))
    if len(raw_edges) < 3:
        return 0.0, {}

    edges = raw_edges.copy()
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    rec_counts, _ = np.histogram(rec, bins=edges)

    n_bins = len(ref_counts)
    ref_pct = (ref_counts + 1.0) / (len(ref) + n_bins)
    rec_pct = (rec_counts + 1.0) / (len(rec) + n_bins)
    psi = float(np.sum((rec_pct - ref_pct) * np.log(rec_pct / ref_pct)))

    bin_labels: list[str] = []
    for i in range(n_bins):
        lo, hi = float(raw_edges[i]), float(raw_edges[i + 1])
        if abs(hi) >= 100:
            bin_labels.append(f"{lo:.0f}–{hi:.0f}")
        else:
            bin_labels.append(f"{lo:.1f}–{hi:.1f}")

    overlay = {
        "bin_labels": bin_labels,
        "ref_pct": [round(float(p) * 100.0, 2) for p in ref_pct],
        "recent_pct": [round(float(p) * 100.0, 2) for p in rec_pct],
    }
    return round(max(0.0, psi), 4), overlay


def compute_psi(reference: np.ndarray, recent: np.ndarray, bins: int = 5) -> float:
    """Laplace-smoothed Population Stability Index (PSI) using reference quantile edges."""
    psi, _ = _compute_psi_and_bins(reference, recent, bins=bins)
    return psi


def _select_seasonal_reference(
    ref_df: pd.DataFrame,
    recent_df: pd.DataFrame,
    window_days: int = 30,
    min_rows: int = 200,
) -> tuple[pd.DataFrame, str]:
    """Match reference rows to the same calendar season (circular DOY +/- window_days)."""
    ref_ts = pd.to_datetime(ref_df["timestamp"], utc=True)
    rec_ts = pd.to_datetime(recent_df["timestamp"], utc=True)

    ref_doy = ref_ts.dt.dayofyear.to_numpy(dtype=float)
    target_doy = float(rec_ts.dt.dayofyear.iloc[-1])

    diff = np.abs(ref_doy - target_doy)
    circ_dist = np.minimum(diff, 365.25 - diff)
    seasonal_mask = circ_dist <= float(window_days)

    if int(seasonal_mask.sum()) >= min_rows:
        return ref_df.loc[seasonal_mask].copy(), f"seasonal_doy_pm{window_days}d"
    return ref_df, "full_history"


def evaluate_city_data_drift(
    city_df: pd.DataFrame,
    recent_hours: int = 168,
    psi_warn: float = 0.25,
    psi_critical: float = 0.50,
    ks_alpha: float = 0.01,
    ks_stat_min: float = 0.20,
    psi_bins: int = 5,
    seasonal_window_days: int = 30,
) -> dict[str, Any]:
    """Compare trailing live window against a seasonally matched historical baseline via PSI & KS test."""
    df = city_df.sort_values("timestamp").reset_index(drop=True)
    if len(df) < recent_hours + 200:
        return {
            "status": "INSUFFICIENT_HISTORY",
            "reference_mode": "none",
            "reference_rows": 0,
            "drifted_features": [],
            "max_psi": 0.0,
            "psi_warning_threshold": psi_warn,
            "psi_critical_threshold": psi_critical,
            "feature_checks": {},
        }

    recent_df = df.tail(recent_hours)
    raw_ref_df = df.iloc[:-recent_hours]
    ref_df, ref_mode = _select_seasonal_reference(
        raw_ref_df, recent_df, window_days=seasonal_window_days, min_rows=200
    )

    feature_checks: dict[str, Any] = {}
    drifted: list[str] = []
    max_psi = 0.0

    for col in MONITORED_FEATURES:
        if col not in df.columns:
            continue
        ref_vals = ref_df[col].dropna().to_numpy(dtype=float)
        rec_vals = recent_df[col].dropna().to_numpy(dtype=float)
        if len(ref_vals) < 30 or len(rec_vals) < 12:
            continue

        psi, overlay = _compute_psi_and_bins(ref_vals, rec_vals, bins=psi_bins)
        ks_stat, ks_p = ks_2samp(ref_vals, rec_vals)
        ks_significant = float(ks_p) < ks_alpha and float(ks_stat) >= ks_stat_min
        is_drifted = (psi >= psi_critical) or (psi >= psi_warn and ks_significant)
        if is_drifted:
            drifted.append(col)
        max_psi = max(max_psi, psi)

        feature_checks[col] = {
            "psi": psi,
            "ks_stat": round(float(ks_stat), 4),
            "ks_pvalue": round(float(ks_p), 6),
            "drifted": bool(is_drifted),
            "ref_mean": round(float(np.mean(ref_vals)), 2),
            "recent_mean": round(float(np.mean(rec_vals)), 2),
            "ref_std": round(float(np.std(ref_vals)), 2),
            "recent_std": round(float(np.std(rec_vals)), 2),
            "distribution_overlay": overlay,
        }

    if max_psi >= psi_critical and len(drifted) >= 2:
        status = "CRITICAL_DRIFT"
    elif drifted:
        status = "DRIFT_WARNING"
    else:
        status = "HEALTHY"

    return {
        "status": status,
        "reference_mode": ref_mode,
        "reference_rows": int(len(ref_df)),
        "drifted_features": drifted,
        "max_psi": round(max_psi, 4),
        "psi_warning_threshold": psi_warn,
        "psi_critical_threshold": psi_critical,
        "feature_checks": feature_checks,
    }


def evaluate_model_drift(
    city_key: str,
    city_df: pd.DataFrame,
    ledger_df: pd.DataFrame,
    tournament_city_report: dict[str, Any] | None = None,
    rmse_degradation_ratio: float = 1.35,
    min_realized_pairs: int = 12,
) -> dict[str, Any]:
    """Score realized forecast_ledger pairs against actuals across all 6 metrics and gate degradation."""
    empty_payload: dict[str, Any] = {
        "status": "AWAITING_MATURE_FORECASTS",
        "realized_pairs": 0,
        "min_pairs_for_gate": min_realized_pairs,
        "degraded_metrics": [],
        "metrics": {},
        "realized_history": [],
        "rolling_error": [],
    }
    if ledger_df is None or ledger_df.empty or "city" not in ledger_df.columns:
        return empty_payload

    sub_led = ledger_df[ledger_df["city"] == city_key].copy()
    if sub_led.empty or "target_timestamp_epoch" not in sub_led.columns:
        return empty_payload

    if "forecast_made_at" in sub_led.columns:
        sub_led = sub_led.sort_values("forecast_made_at")
    sub_led = sub_led.drop_duplicates(subset=["target_timestamp_epoch"], keep="last")

    available_obs_cols = [col for col, _ in REALIZED_METRIC_PAIRS if col in city_df.columns]
    keep_obs = ["timestamp_epoch"] + (["timestamp"] if "timestamp" in city_df.columns else []) + available_obs_cols
    obs = city_df[keep_obs].dropna(subset=["timestamp_epoch"]).drop_duplicates(subset=["timestamp_epoch"], keep="last").copy()

    merged = pd.merge(
        sub_led,
        obs,
        left_on="target_timestamp_epoch",
        right_on="timestamp_epoch",
        how="inner",
    ).sort_values("target_timestamp_epoch").reset_index(drop=True)

    n_pairs = int(len(merged))
    if n_pairs == 0:
        return empty_payload

    gate_active = n_pairs >= min_realized_pairs
    degraded: list[str] = []
    metric_evals: dict[str, Any] = {}
    metrics_rep = (tournament_city_report or {}).get("metrics", {})

    for col, pred_col in REALIZED_METRIC_PAIRS:
        if pred_col not in merged.columns or col not in merged.columns:
            continue
        pair_df = merged[[col, pred_col]].dropna()
        if pair_df.empty:
            continue
        err = pair_df[pred_col].astype(float) - pair_df[col].astype(float)
        live_rmse = float(np.sqrt(np.mean(err**2)))
        live_mae = float(np.mean(np.abs(err)))
        live_bias = float(np.mean(err))

        ref_rmse = None
        ref_mae = None
        if col in metrics_rep:
            champ = metrics_rep[col]["champion_model"]
            val_scores = metrics_rep[col]["candidates"][champ]["val"]
            ref_rmse = float(val_scores["rmse"])
            ref_mae = float(val_scores["mae"])

        ratio = round(live_rmse / ref_rmse, 3) if (ref_rmse and ref_rmse > 1e-6) else None
        is_deg = bool(gate_active and ratio is not None and ratio >= rmse_degradation_ratio)
        if is_deg:
            degraded.append(col)

        metric_evals[col] = {
            "live_rmse": round(live_rmse, 3),
            "live_mae": round(live_mae, 3),
            "live_bias": round(live_bias, 3),
            "ref_val_rmse": round(ref_rmse, 3) if ref_rmse is not None else None,
            "ref_val_mae": round(ref_mae, 3) if ref_mae is not None else None,
            "rmse_ratio": ratio,
            "degraded": is_deg,
            "pairs": int(len(pair_df)),
        }

    # Export recent realized Predicted-vs-Actual records (up to 168h) for live verification charts
    tail_merged = merged.tail(168).reset_index(drop=True)
    realized_history: list[dict[str, Any]] = []
    for _, row in tail_merged.iterrows():
        if "timestamp" in tail_merged.columns and pd.notna(row["timestamp"]):
            ts_iso = pd.to_datetime(row["timestamp"], utc=True).isoformat()
        elif "target_timestamp" in tail_merged.columns and pd.notna(row["target_timestamp"]):
            ts_iso = str(row["target_timestamp"])
        else:
            ts_iso = datetime.fromtimestamp(int(row["target_timestamp_epoch"]), tz=timezone.utc).isoformat()

        rec: dict[str, Any] = {"target_timestamp_utc": ts_iso}
        for col, pred_col in REALIZED_METRIC_PAIRS:
            if col in tail_merged.columns and pred_col in tail_merged.columns:
                if pd.notna(row[col]) and pd.notna(row[pred_col]):
                    actual_v = round(float(row[col]), 2)
                    pred_v = round(float(row[pred_col]), 2)
                    rec[col] = {"actual": actual_v, "pred": pred_v, "error": round(pred_v - actual_v, 2)}
        realized_history.append(rec)

    # Rolling realized error series (trailing window up to 24 pairs) for Slide 12 Model Drift plot
    rolling_error: list[dict[str, Any]] = []
    for idx in range(len(tail_merged)):
        win = tail_merged.iloc[max(0, idx - 23) : idx + 1]
        entry: dict[str, Any] = {
            "target_timestamp_utc": realized_history[idx]["target_timestamp_utc"],
            "pair_index": idx + 1,
        }
        for col, pred_col in [("aqi", "pred_aqi"), ("temperature_c", "pred_temperature_c"), ("humidity_pct", "pred_humidity_pct")]:
            if col in win.columns and pred_col in win.columns:
                valid_w = win[[col, pred_col]].dropna()
                if not valid_w.empty:
                    e = valid_w[pred_col].astype(float) - valid_w[col].astype(float)
                    entry[f"{col}_rmse"] = round(float(np.sqrt(np.mean(e**2))), 3)
                    entry[f"{col}_mae"] = round(float(np.mean(np.abs(e))), 3)
        rolling_error.append(entry)

    if not gate_active:
        status = "COLLECTING_BASELINE"
    elif degraded:
        status = "DEGRADED"
    else:
        status = "HEALTHY"

    return {
        "status": status,
        "realized_pairs": n_pairs,
        "min_pairs_for_gate": min_realized_pairs,
        "degraded_metrics": degraded,
        "metrics": metric_evals,
        "realized_history": realized_history,
        "rolling_error": rolling_error,
    }


def _resolve_drift_config(thresholds: dict[str, Any]) -> dict[str, Any]:
    """Read drift config from pipeline.drift (canonical) or top-level drift fallback."""
    nested = thresholds.get("pipeline", {}).get("drift", {})
    top = thresholds.get("drift", {})
    return {**nested, **top}


def run_drift_agent(
    features_df: pd.DataFrame,
    cities: dict[str, Any],
    thresholds: dict[str, Any],
    ledger_df: pd.DataFrame | None = None,
    tournament_summary: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute data & model drift checks per city and emit granular per-metric drift_logs records."""
    drift_cfg = _resolve_drift_config(thresholds)
    psi_warn = float(drift_cfg.get("psi_warning", 0.25))
    psi_crit = float(drift_cfg.get("psi_critical", 0.50))
    psi_bins = int(drift_cfg.get("psi_bins", 5))
    ks_alpha = float(drift_cfg.get("ks_pvalue_threshold", drift_cfg.get("ks_pvalue_alpha", 0.01)))
    ks_stat_min = float(drift_cfg.get("ks_stat_min", 0.20))
    rmse_ratio = float(drift_cfg.get("rmse_degradation_ratio", 1.35))
    min_pairs = int(drift_cfg.get("min_realized_pairs", 12))

    ts = datetime.now(timezone.utc).isoformat()
    drift_results: dict[str, Any] = {}
    drift_log_rows: list[dict[str, Any]] = []

    for city_key in cities:
        cdf = features_df[features_df["city"] == city_key].sort_values("timestamp").reset_index(drop=True)
        data_drift = evaluate_city_data_drift(
            cdf,
            recent_hours=168,
            psi_warn=psi_warn,
            psi_critical=psi_crit,
            ks_alpha=ks_alpha,
            ks_stat_min=ks_stat_min,
            psi_bins=psi_bins,
        )
        city_rep = (tournament_summary or {}).get("cities", {}).get(city_key)
        model_drift = evaluate_model_drift(
            city_key=city_key,
            city_df=cdf,
            ledger_df=ledger_df if ledger_df is not None else pd.DataFrame(),
            tournament_city_report=city_rep,
            rmse_degradation_ratio=rmse_ratio,
            min_realized_pairs=min_pairs,
        )

        retrain_recommended = (
            model_drift["status"] == "DEGRADED"
            or (data_drift["status"] == "CRITICAL_DRIFT" and len(data_drift["drifted_features"]) >= 3)
        )
        reason = (
            f"Model drift on {model_drift['degraded_metrics']}"
            if model_drift["status"] == "DEGRADED"
            else (
                f"Severe seasonal covariate shift (max PSI={data_drift['max_psi']}, drifted={data_drift['drifted_features']})"
                if retrain_recommended
                else f"Within seasonal bounds ({data_drift['reference_mode']}, max PSI={data_drift['max_psi']})."
            )
        )

        city_events: list[dict[str, Any]] = []
        for feat, chk in data_drift.get("feature_checks", {}).items():
            psi_val = float(chk["psi"])
            ev_status = "CRITICAL_DRIFT" if psi_val >= psi_crit else ("DRIFT_WARNING" if chk["drifted"] else "HEALTHY")
            ev_thresh = psi_crit if psi_val >= psi_crit else psi_warn
            action = (
                "dispatch_retrain_with_cooldown"
                if (retrain_recommended and chk["drifted"])
                else ("alert_team_monitor" if chk["drifted"] else "no_action")
            )
            city_events.append(
                {
                    "event_id": f"drift_{city_key}_data_{feat}_{uuid.uuid4().hex[:6]}",
                    "city": city_key,
                    "timestamp": ts,
                    "metric": feat,
                    "drift_type": "data_drift_psi",
                    "score": psi_val,
                    "threshold": ev_thresh,
                    "status": ev_status,
                    "retrain_recommended": bool(retrain_recommended and chk["drifted"]),
                    "action_taken": action,
                }
            )

        if model_drift.get("metrics"):
            gate_active = model_drift["realized_pairs"] >= min_pairs
            for m_col, m_eval in model_drift["metrics"].items():
                ratio_val = float(m_eval["rmse_ratio"]) if m_eval["rmse_ratio"] is not None else 0.0
                if not gate_active:
                    ev_st = "COLLECTING_BASELINE"
                    act = "collecting_baseline_pairs"
                elif m_eval["degraded"]:
                    ev_st = "DEGRADED"
                    act = "dispatch_retrain_with_cooldown"
                else:
                    ev_st = "HEALTHY"
                    act = "no_action"
                city_events.append(
                    {
                        "event_id": f"drift_{city_key}_model_{m_col}_{uuid.uuid4().hex[:6]}",
                        "city": city_key,
                        "timestamp": ts,
                        "metric": m_col,
                        "drift_type": "model_drift_rmse_ratio",
                        "score": ratio_val,
                        "threshold": rmse_ratio,
                        "status": ev_st,
                        "retrain_recommended": bool(m_eval["degraded"]),
                        "action_taken": act,
                    }
                )
        else:
            city_events.append(
                {
                    "event_id": f"drift_{city_key}_model_all_{uuid.uuid4().hex[:6]}",
                    "city": city_key,
                    "timestamp": ts,
                    "metric": "all_targets",
                    "drift_type": "model_drift_rmse_ratio",
                    "score": 0.0,
                    "threshold": rmse_ratio,
                    "status": model_drift["status"],
                    "retrain_recommended": False,
                    "action_taken": "awaiting_24h_ground_truth",
                }
            )

        drift_log_rows.extend(city_events)
        drift_results[city_key] = {
            "city": city_key,
            "checked_at_utc": ts,
            "data_drift": data_drift,
            "model_drift": model_drift,
            "retrain_recommended": retrain_recommended,
            "action_reason": reason,
            "events": city_events,
        }

    return drift_results, drift_log_rows