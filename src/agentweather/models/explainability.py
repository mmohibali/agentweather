from __future__ import annotations

import json
import logging
import re
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import shap
from lime.lime_tabular import LimeTabularExplainer

logger = logging.getLogger(__name__)

BG_CANVAS = "#0B0E13"
BG_PANEL = "#11151C"
BORDER_SUBTLE = "#232A36"
TEXT_PRIMARY = "#E6E8EB"
TEXT_MUTED = "#8B949E"
POS_COLOR = "#E07A5F"  # pushes forecast UP
NEG_COLOR = "#38BDF8"  # pushes forecast DOWN

_PRETTY_MAP: dict[str, str] = {
    "aqi": "US AQI",
    "temperature_c": "Temp",
    "humidity_pct": "Humidity",
    "precipitation_mm": "Rain",
    "rain_probability_pct": "Rain Prob",
    "uv_index": "UV Index",
    "wind_speed_kmh": "Wind Speed",
    "surface_pressure_hpa": "Pressure",
    "cloud_cover_pct": "Cloud Cover",
    "dew_point_c": "Dew Point",
    "dew_point_spread_c": "Dew Spread",
    "shortwave_radiation_wm2": "Solar Rad",
    "pm2_5": "PM2.5",
    "pm10": "PM10",
    "so2": "SO2",
    "no2": "NO2",
    "o3": "Ozone",
    "co": "CO",
    "doy_cos": "Season (cos)",
    "doy_sin": "Season (sin)",
    "month_cos": "Month (cos)",
    "month_sin": "Month (sin)",
    "hour_local_sin": "Local Hour (sin)",
    "hour_local_cos": "Local Hour (cos)",
    "hour_utc_sin": "UTC Hour (sin)",
    "hour_utc_cos": "UTC Hour (cos)",
    "wind_u": "Wind U",
    "wind_v": "Wind V",
    "aqi_humidity_interaction": "AQI × Humidity",
}


def _pretty_feature_name(name: str) -> str:
    if name in _PRETTY_MAP:
        return _PRETTY_MAP[name]
    out = name
    out = re.sub(r"_roll(\d+)_mean$", r" \1h Mean", out)
    out = re.sub(r"_roll(\d+)_std$", r" \1h Std", out)
    out = re.sub(r"_roll(\d+)_max$", r" \1h Max", out)
    out = re.sub(r"_roll(\d+)_sum$", r" \1h Sum", out)
    out = re.sub(r"_lag_(\d+h)$", r" (Lag \1)", out)
    out = re.sub(r"_diff_(\d+h)$", r" (\1 Δ)", out)
    for raw, pretty in sorted(_PRETTY_MAP.items(), key=lambda x: len(x[0]), reverse=True):
        out = re.sub(rf"\b{re.escape(raw)}\b", pretty, out)
    return out.replace("_", " ").strip()


def _extract_shap_matrix(shap_vals: Any) -> np.ndarray:
    """Normalize SHAP output across versions and binary classifiers into (N, F) float array."""
    if isinstance(shap_vals, list):
        arr = np.asarray(shap_vals[-1], dtype=float)
    else:
        arr = np.asarray(shap_vals, dtype=float)
    if arr.ndim == 3:
        arr = arr[:, :, -1]
    return arr


def explain_tabular_model(
    model: Any,
    model_name: str,
    task: str,
    X_train: np.ndarray,
    X_eval: np.ndarray,
    feature_names: list[str],
    city: str,
    metric: str,
    out_dir: Path,
    max_shap_samples: int = 200,
) -> dict[str, Any]:
    """Compute global SHAP importance, latest-instance SHAP drivers, and LIME local explanation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    bg_idx = rng.choice(len(X_train), size=min(100, len(X_train)), replace=False)
    eval_idx = rng.choice(len(X_eval), size=min(max_shap_samples, len(X_eval)), replace=False)
    X_bg = X_train[bg_idx]
    X_sample = X_eval[eval_idx]
    X_latest = X_eval[-1:]

    shap_matrix: np.ndarray | None = None
    latest_shap: np.ndarray | None = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if model_name in {"lightgbm", "random_forest"}:
                explainer = shap.TreeExplainer(model)
                shap_matrix = _extract_shap_matrix(explainer.shap_values(X_sample))
                latest_shap = _extract_shap_matrix(explainer.shap_values(X_latest))[0]
            elif model_name == "ridge" and hasattr(model, "named_steps"):
                scaler = model.named_steps["scaler"]
                est = model.named_steps["model"]
                explainer = shap.LinearExplainer(est, scaler.transform(X_bg))
                shap_matrix = _extract_shap_matrix(explainer.shap_values(scaler.transform(X_sample)))
                latest_shap = _extract_shap_matrix(explainer.shap_values(scaler.transform(X_latest)))[0]
            else:
                pred_fn = (
                    (lambda x: model.predict_proba(x)[:, 1] * 100.0)
                    if task == "classification" and hasattr(model, "predict_proba")
                    else model.predict
                )
                explainer = shap.KernelExplainer(pred_fn, X_bg[:30])
                shap_matrix = _extract_shap_matrix(explainer.shap_values(X_sample[:25], nsamples=60))
                latest_shap = _extract_shap_matrix(explainer.shap_values(X_latest, nsamples=60))[0]
    except Exception as err:
        logger.warning("SHAP computation fallback for %s/%s (%s): %s", city, metric, model_name, err)

    global_top: list[dict[str, Any]] = []
    latest_top: list[dict[str, Any]] = []
    chart_path: str | None = None

    if shap_matrix is not None and latest_shap is not None:
        mean_abs = np.mean(np.abs(shap_matrix), axis=0)
        order = np.argsort(mean_abs)[::-1][:10]
        global_top = [
            {"feature": feature_names[i], "mean_abs_shap": round(float(mean_abs[i]), 4)}
            for i in order
        ]

        latest_order = np.argsort(np.abs(latest_shap))[::-1][:8]
        latest_top = [
            {
                "feature": feature_names[i],
                "shap_value": round(float(latest_shap[i]), 4),
                "feature_value": round(float(X_latest[0, i]), 3),
                "direction": "up" if latest_shap[i] >= 0 else "down",
            }
            for i in latest_order
        ]

        fig_file = out_dir / f"shap_{city}_{metric}.png"
        _plot_shap_card(global_top, latest_top, city, metric, model_name, fig_file)
        chart_path = str(fig_file.name)

    lime_top: list[dict[str, Any]] = []
    try:
        mode = "classification" if task == "classification" else "regression"
        lime_exp = LimeTabularExplainer(
            training_data=X_train[bg_idx],
            feature_names=feature_names,
            mode=mode,
            random_state=42,
        )
        if mode == "classification" and hasattr(model, "predict_proba"):
            exp = lime_exp.explain_instance(X_latest[0], model.predict_proba, num_features=6)
        else:
            exp = lime_exp.explain_instance(X_latest[0], model.predict, num_features=6)
        lime_top = [
            {"rule": rule, "weight": round(float(weight), 4)}
            for rule, weight in exp.as_list()
        ]
    except Exception as err:
        logger.warning("LIME computation skipped for %s/%s: %s", city, metric, err)

    return {
        "city": city,
        "metric": metric,
        "explained_model": model_name,
        "shap_global_top10": global_top,
        "shap_latest_drivers": latest_top,
        "lime_latest_rules": lime_top,
        "chart_file": chart_path,
    }


def _plot_shap_card(
    global_top: list[dict[str, Any]],
    latest_top: list[dict[str, Any]],
    city: str,
    metric: str,
    model_name: str,
    out_path: Path,
) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_CANVAS,
            "axes.facecolor": BG_PANEL,
            "axes.edgecolor": BORDER_SUBTLE,
            "axes.labelcolor": TEXT_PRIMARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_PRIMARY,
            "text.color": TEXT_PRIMARY,
            "axes.grid": True,
            "grid.color": "#FFFFFF",
            "grid.alpha": 0.06,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8))
    metric_lbl = _pretty_feature_name(metric)
    fig.suptitle(
        f"SHAP Attribution — {city.title()} · {metric_lbl} ({model_name})",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    g_feats = [_pretty_feature_name(d["feature"]) for d in reversed(global_top)]
    g_vals = [d["mean_abs_shap"] for d in reversed(global_top)]
    axes[0].barh(g_feats, g_vals, color="#3B82F6", height=0.62)
    axes[0].set_title("Global Feature Importance (Mean |SHAP|)")
    axes[0].set_xlabel("Mean |SHAP Contribution|")

    l_feats = [_pretty_feature_name(d["feature"]) for d in reversed(latest_top)]
    l_vals = [d["shap_value"] for d in reversed(latest_top)]
    l_colors = [POS_COLOR if v >= 0 else NEG_COLOR for v in l_vals]
    axes[1].barh(l_feats, l_vals, color=l_colors, height=0.62)
    axes[1].axvline(0.0, color=TEXT_MUTED, linewidth=0.9)
    axes[1].set_title("Latest Forecast Drivers (+ Raises / - Lowers)")
    axes[1].set_xlabel("SHAP Impact on 24h Forecast")

    axes[0].xaxis.set_major_locator(MaxNLocator(nbins=5))
    axes[1].xaxis.set_major_locator(MaxNLocator(nbins=5))

    fig.tight_layout(rect=[0.02, 0.01, 0.99, 0.93], w_pad=2.8)
    fig.savefig(out_path, dpi=150, facecolor=BG_CANVAS, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def save_explainability_report(records: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)