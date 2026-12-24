from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from agentweather.config import CityConfig
from agentweather.data.cleaner import evaluate_imputation_quality

logger = logging.getLogger(__name__)

# Restrained dark-mode editorial palette (shared with dashboard)
BG_CANVAS = "#0B0E13"
BG_PANEL = "#11151C"
BORDER_SUBTLE = "#232A36"
TEXT_PRIMARY = "#E6E8EB"
TEXT_MUTED = "#8B949E"
CITY_COLORS = {
    "karachi": "#3B82F6",  # muted cobalt
    "lahore": "#E07A5F",   # muted terracotta
    "london": "#34D399",   # muted emerald
}

METRICS_META: list[tuple[str, str, str]] = [
    ("aqi", "US AQI", "Index"),
    ("temperature_c", "Temperature", "°C"),
    ("precipitation_mm", "Precipitation", "mm/h"),
    ("humidity_pct", "Humidity", "%"),
    ("uv_index", "UV Index", "Index"),
    ("wind_speed_kmh", "Wind Speed", "km/h"),
]


def _safe_autocorr(series: pd.Series, lag: int) -> float | None:
    """Compute lag autocorrelation safely without divide-by-zero on constant/dry slices."""
    if len(series) <= lag + 2:
        return None
    x = series.iloc[:-lag].to_numpy(dtype=float)
    y = series.iloc[lag:].to_numpy(dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 3:
        return None
    x_valid, y_valid = x[mask], y[mask]
    if np.std(x_valid) == 0.0 or np.std(y_valid) == 0.0:
        return None
    return float(np.corrcoef(x_valid, y_valid)[0, 1])


def _apply_editorial_theme() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_CANVAS,
            "axes.facecolor": BG_PANEL,
            "axes.edgecolor": BORDER_SUBTLE,
            "axes.labelcolor": TEXT_PRIMARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.grid": True,
            "grid.color": "#FFFFFF",
            "grid.alpha": 0.07,
            "grid.linewidth": 0.7,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "text.color": TEXT_PRIMARY,
            "legend.facecolor": BG_PANEL,
            "legend.edgecolor": BORDER_SUBTLE,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 11,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
        }
    )


def compute_summary_stats(
    df: pd.DataFrame,
    cities: dict[str, CityConfig],
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    """Compute descriptive statistics, 24h autocorrelation, hazard frequencies, and seasonality."""
    summary: dict[str, Any] = {"cities": {}, "hardest_metric_analysis": {}}
    hazards = thresholds.get("hazards", {})

    for city_key, city_cfg in cities.items():
        cdf = df[df["city"] == city_key].sort_values("timestamp").copy()
        if cdf.empty:
            continue

        metrics_stats: dict[str, Any] = {}
        for col, label, unit in METRICS_META:
            if col not in cdf.columns:
                continue
            s = cdf[col].dropna().astype(float)
            acf_1h = _safe_autocorr(s, lag=1)
            acf_24h = _safe_autocorr(s, lag=24)
            acf_168h = _safe_autocorr(s, lag=168)

            # Hazard exceedance rate (advisory threshold)
            exceed_pct = 0.0
            if col == "aqi":
                exceed_pct = float((s >= hazards["aqi"]["advisory"]).mean() * 100.0)
            elif col == "temperature_c":
                exceed_pct = float(
                    (
                        (s >= hazards["temperature_c"]["high_advisory"])
                        | (s <= hazards["temperature_c"]["low_advisory"])
                    ).mean()
                    * 100.0
                )
            elif col == "precipitation_mm":
                exceed_pct = float((s >= hazards["precipitation_mm"]["advisory"]).mean() * 100.0)
            elif col == "humidity_pct":
                exceed_pct = float((s >= hazards["humidity_pct"]["high_advisory"]).mean() * 100.0)
            elif col == "uv_index":
                exceed_pct = float((s >= hazards["uv_index"]["advisory"]).mean() * 100.0)
            elif col == "wind_speed_kmh":
                exceed_pct = float((s >= hazards["wind_speed_kmh"]["advisory"]).mean() * 100.0)

            metrics_stats[col] = {
                "label": label,
                "unit": unit,
                "count": int(len(s)),
                "missing_pct": round(float(cdf[col].isna().mean() * 100.0), 4),
                "mean": round(float(s.mean()), 2),
                "std": round(float(s.std()), 2),
                "min": round(float(s.min()), 2),
                "p25": round(float(s.quantile(0.25)), 2),
                "median": round(float(s.median()), 2),
                "p75": round(float(s.quantile(0.75)), 2),
                "p95": round(float(s.quantile(0.95)), 2),
                "p99": round(float(s.quantile(0.99)), 2),
                "max": round(float(s.max()), 2),
                "zero_pct": round(float((s == 0).mean() * 100.0), 2),
                "acf_1h": round(acf_1h, 3) if acf_1h is not None else None,
                "acf_24h": round(acf_24h, 3) if acf_24h is not None else None,
                "acf_168h": round(acf_168h, 3) if acf_168h is not None else None,
                "hazard_advisory_pct": round(exceed_pct, 2),
            }

        imputed_rows = int(cdf["is_imputed"].sum()) if "is_imputed" in cdf.columns else 0
        rain_hours_pct = (
            float((cdf["precipitation_mm"] >= 0.1).mean() * 100.0)
            if "precipitation_mm" in cdf.columns
            else 0.0
        )

        summary["cities"][city_key] = {
            "display_name": city_cfg.display_name,
            "country": city_cfg.country,
            "rows": int(len(cdf)),
            "start_utc": str(cdf["timestamp"].min()),
            "end_utc": str(cdf["timestamp"].max()),
            "imputed_rows": imputed_rows,
            "rain_hours_pct": round(rain_hours_pct, 2),
            "metrics": metrics_stats,
        }

    # Rank metrics by mean 24h autocorrelation across cities (lowest ACF_24h = hardest 24h target)
    avg_acf24: dict[str, float] = {}
    for col, _, _ in METRICS_META:
        vals = [
            summary["cities"][c]["metrics"][col]["acf_24h"]
            for c in summary["cities"]
            if col in summary["cities"][c]["metrics"]
            and summary["cities"][c]["metrics"][col]["acf_24h"] is not None
        ]
        if vals:
            avg_acf24[col] = round(float(np.mean(vals)), 3)

    summary["hardest_metric_analysis"] = {
        "mean_acf_24h_by_metric": dict(sorted(avg_acf24.items(), key=lambda kv: kv[1])),
        "hardest_metric": min(avg_acf24, key=avg_acf24.get) if avg_acf24 else None,
        "easiest_metric": max(avg_acf24, key=avg_acf24.get) if avg_acf24 else None,
    }
    return summary


def plot_distributions(df: pd.DataFrame, out_path: Path) -> None:
    _apply_editorial_theme()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    fig.suptitle(
        "2-Year Metric Distributions Across Contrasting Climates (Karachi · Lahore · London)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    city_order = [c for c in ["karachi", "lahore", "london"] if c in df["city"].unique()]
    for ax, (col, label, unit) in zip(axes.flat, METRICS_META):
        plot_df = df[["city", col]].dropna()
        if col == "precipitation_mm":
            wet = plot_df[plot_df[col] > 0]
            if not wet.empty:
                plot_df = wet
                ax.set_title(f"{label} (Wet Hours > 0 {unit})")
            else:
                ax.set_title(f"{label} ({unit})")
        else:
            ax.set_title(f"{label} ({unit})")

        sns.boxplot(
            data=plot_df,
            x="city",
            y=col,
            hue="city",
            order=city_order,
            hue_order=city_order,
            palette=CITY_COLORS,
            legend=False,
            showfliers=False,
            width=0.52,
            linewidth=1.1,
            ax=ax,
        )
        ax.set_xlabel("")
        ax.set_ylabel(unit)
        ax.set_xticks(range(len(city_order)))
        ax.set_xticklabels([c.title() for c in city_order])

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160, facecolor=BG_CANVAS)
    plt.close(fig)


def plot_diurnal_and_seasonal(df: pd.DataFrame, cities: dict[str, CityConfig], out_path: Path) -> None:
    _apply_editorial_theme()
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.5))
    fig.suptitle(
        "Diurnal (Local Solar Hour) & Seasonal (Monthly) Cycles — AQI, Temperature & Humidity",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    key_metrics = [
        ("aqi", "US AQI"),
        ("temperature_c", "Temperature (°C)"),
        ("humidity_pct", "Humidity (%)"),
    ]

    for city_key, city_cfg in cities.items():
        cdf = df[df["city"] == city_key].copy()
        if cdf.empty:
            continue
        ts_local = pd.to_datetime(cdf["timestamp"], utc=True).dt.tz_convert(city_cfg.timezone)
        cdf["local_hour"] = ts_local.dt.hour
        cdf["month"] = ts_local.dt.month
        color = CITY_COLORS.get(city_key, "#94A3B8")

        for col_idx, (col, title) in enumerate(key_metrics):
            diurnal = cdf.groupby("local_hour")[col].mean()
            monthly = cdf.groupby("month")[col].mean()

            axes[0, col_idx].plot(
                diurnal.index, diurnal.values, label=city_cfg.display_name, color=color, linewidth=2.0
            )
            axes[0, col_idx].set_title(f"{title} — Diurnal Profile")
            axes[0, col_idx].set_xlabel("Local Hour (0–23)")
            axes[0, col_idx].set_xticks([0, 4, 8, 12, 16, 20, 23])

            axes[1, col_idx].plot(
                monthly.index,
                monthly.values,
                label=city_cfg.display_name,
                color=color,
                linewidth=2.0,
                marker="o",
                markersize=4,
            )
            axes[1, col_idx].set_title(f"{title} — Monthly Seasonality")
            axes[1, col_idx].set_xlabel("Month")
            axes[1, col_idx].set_xticks(range(1, 13))

    axes[0, 0].legend(frameon=True, loc="best")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160, facecolor=BG_CANVAS)
    plt.close(fig)


def plot_autocorrelation_profile(df: pd.DataFrame, cities: dict[str, CityConfig], out_path: Path) -> None:
    _apply_editorial_theme()
    lags = list(range(1, 169))
    day_ticks = [24, 48, 72, 96, 120, 144, 168]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2))
    fig.suptitle(
        "Autocorrelation Across Forecast Lags (1h to 168h) — Identifying 24h Predictability",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    for ax, (col, label, _) in zip(axes.flat, METRICS_META):
        min_val = 0.0
        for city_key, city_cfg in cities.items():
            cdf = df[df["city"] == city_key].sort_values("timestamp")
            if cdf.empty or col not in cdf.columns:
                continue
            s = cdf[col].astype(float)
            acfs = [
                val if (val := _safe_autocorr(s, lag=k)) is not None else np.nan
                for k in lags
            ]
            finite = [v for v in acfs if np.isfinite(v)]
            if finite:
                min_val = min(min_val, min(finite))
            color = CITY_COLORS.get(city_key, "#94A3B8")
            ax.plot(
                lags,
                acfs,
                linewidth=1.5,
                alpha=0.92,
                label=city_cfg.display_name,
                color=color,
            )
            # Highlight 24h multiples cleanly on the continuous wave
            day_vals = [acfs[k - 1] for k in day_ticks]
            ax.scatter(day_ticks, day_vals, color=color, s=16, zorder=4)

        ax.axvline(
            24,
            color="#F59E0B",
            linestyle="--",
            linewidth=1.1,
            alpha=0.85,
            label="24h Horizon" if col == "aqi" else None,
        )
        ax.axhline(0.0, color=TEXT_MUTED, linewidth=0.8, alpha=0.5)
        ax.set_title(label)
        ax.set_xlabel("Lag (Hours)")
        ax.set_ylabel("ACF")
        ax.set_ylim(min(-0.25, min_val - 0.08), 1.06)
        ax.set_xticks([1, 24, 48, 72, 120, 168])

    axes[0, 0].legend(frameon=True, loc="lower left", fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160, facecolor=BG_CANVAS)
    plt.close(fig)


def plot_correlation_heatmaps(df: pd.DataFrame, cities: dict[str, CityConfig], out_path: Path) -> None:
    _apply_editorial_theme()
    cols = [
        "aqi",
        "temperature_c",
        "humidity_pct",
        "precipitation_mm",
        "uv_index",
        "wind_speed_kmh",
        "surface_pressure_hpa",
        "cloud_cover_pct",
    ]
    short_labels = ["AQI", "Temp", "Hum", "Precip", "UV", "Wind", "Press", "Cloud"]

    city_keys = [c for c in ["karachi", "lahore", "london"] if c in df["city"].unique()]
    fig, axes = plt.subplots(1, len(city_keys), figsize=(5.4 * len(city_keys), 5.0))
    if len(city_keys) == 1:
        axes = [axes]

    fig.suptitle("Spearman Cross-Metric Correlations by City", fontsize=13.5, fontweight="bold", y=0.98)

    for ax, city_key in zip(axes, city_keys):
        cdf = df[df["city"] == city_key]
        avail = [c for c in cols if c in cdf.columns]
        corr = cdf[avail].corr(method="spearman")
        sns.heatmap(
            corr,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0.0,
            vmin=-1.0,
            vmax=1.0,
            cbar=False,
            square=True,
            annot_kws={"size": 7.5},
            xticklabels=short_labels[: len(avail)],
            yticklabels=short_labels[: len(avail)],
            ax=ax,
        )
        ax.set_title(cities[city_key].display_name)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160, facecolor=BG_CANVAS)
    plt.close(fig)


def plot_imputation_audit(audit_df: pd.DataFrame, out_path: Path) -> None:
    _apply_editorial_theme()
    label_map = {
        "aqi": "US AQI",
        "temperature_c": "Temperature",
        "humidity_pct": "Humidity",
        "wind_speed_kmh": "Wind Speed",
        "uv_index": "UV Index",
    }
    work = audit_df.copy()
    work["metric_label"] = work["metric"].map(lambda m: label_map.get(m, m))
    work["city_label"] = work["city"].str.title()

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    fig.suptitle(
        "Synthetic Gap-Masking Imputation Audit — Accuracy & High-Peak Preservation",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    sns.barplot(
        data=work.dropna(subset=["peak_preservation_ratio"]),
        x="metric_label",
        y="peak_preservation_ratio",
        hue="gap_regime",
        palette={"short_2h": "#3B82F6", "medium_8h": "#E07A5F"},
        ax=axes[0],
    )
    axes[0].axhline(1.0, color="#34D399", linestyle="--", linewidth=1.2, label="Ideal (1.0)")
    axes[0].axhline(0.85, color="#F59E0B", linestyle=":", linewidth=1.1, label="Min Alert Safety (0.85)")
    axes[0].set_title("Top-15% Peak Preservation Ratio (1.0 = No Peak Smoothing)")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Imputed / Ground Truth Peak Ratio")
    axes[0].set_ylim(0.5, 1.25)
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].legend(frameon=True, fontsize=8)

    aqi_audit = work[work["metric"] == "aqi"]
    sns.barplot(
        data=aqi_audit,
        x="city_label",
        y="mae",
        hue="gap_regime",
        palette={"short_2h": "#3B82F6", "medium_8h": "#E07A5F"},
        ax=axes[1],
    )
    axes[1].set_title("US AQI Imputation MAE (Log-Scale 2h vs Same-Hour-Yesterday 8h)")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("MAE (US AQI Points)")
    axes[1].legend(frameon=True, fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160, facecolor=BG_CANVAS)
    plt.close(fig)


def run_full_eda(
    df: pd.DataFrame,
    cities: dict[str, CityConfig],
    thresholds: dict[str, Any],
    out_dir: Path,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run full EDA + multi-city synthetic imputation audit and write all JSON/PNG artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = compute_summary_stats(df, cities, thresholds)

    audit_frames: list[pd.DataFrame] = []
    for city_key in cities:
        cdf = df[df["city"] == city_key].sort_values("timestamp").reset_index(drop=True)
        if len(cdf) < 120:
            continue
        sample = cdf.tail(min(len(cdf), 2000)).reset_index(drop=True)
        res = evaluate_imputation_quality(sample, seed=42)
        res["city"] = city_key
        audit_frames.append(res)

    audit_df = pd.concat(audit_frames, ignore_index=True) if audit_frames else pd.DataFrame()

    with (out_dir / "eda_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if not audit_df.empty:
        audit_df.to_json(out_dir / "imputation_audit.json", orient="records", indent=2)

    plot_distributions(df, out_dir / "distributions_by_city.png")
    plot_diurnal_and_seasonal(df, cities, out_dir / "diurnal_and_seasonal_profiles.png")
    plot_autocorrelation_profile(df, cities, out_dir / "autocorrelation_24h_lags.png")
    plot_correlation_heatmaps(df, cities, out_dir / "correlation_heatmap.png")
    if not audit_df.empty:
        plot_imputation_audit(audit_df, out_dir / "imputation_peak_audit.png")

    logger.info("EDA & Imputation Audit artifacts written to %s", out_dir)
    return summary, audit_df