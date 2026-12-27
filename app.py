from __future__ import annotations

import base64
import html
import json
import math
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pydeck as pdk
import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
AGENTS_SNAPSHOT = PROJECT_ROOT / "artifacts" / "agents" / "latest_run.json"
TOURNAMENT_PATH = PROJECT_ROOT / "artifacts" / "models" / "tournament_summary.json"
BACKTEST_PATH = PROJECT_ROOT / "artifacts" / "models" / "backtest_series.json"
EXPLAIN_DIR = PROJECT_ROOT / "artifacts" / "explainability"
EDA_DIR = PROJECT_ROOT / "artifacts" / "eda"

LIVE_DATA_BASE = os.getenv(
    "AGENTWEATHER_LIVE_DATA_URL",
    "https://raw.githubusercontent.com/mmohibali/agentweather/live-data",
).rstrip("/")

# Atmospheric Product Palette
BG_CANVAS = "#070B12"
BG_PANEL = "#0F1623"
BG_ELEVATED = "#162032"
BORDER_HAIRLINE = "rgba(255, 255, 255, 0.08)"
BORDER_STRONG = "rgba(255, 255, 255, 0.16)"
TEXT_PRIMARY = "#F1F5F9"
TEXT_SECONDARY = "#CBD5E1"
TEXT_MUTED = "#8392A7"
ACCENT_CYAN = "#38BDF8"
ACCENT_BLUE = "#3B82F6"
ACCENT_TERRA = "#F07D5B"
ACCENT_GREEN = "#34D399"
ACCENT_AMBER = "#FBBF24"
ACCENT_RED = "#F87171"

NAV_VIEWS = [
    "Weather Report",
    "Accuracy & Ledger",
    "Agent Activity",
    "Models & Explainability",
    "Drift & EDA",
]

SEV_META: dict[str, tuple[str, str, str]] = {
    "NONE": (ACCENT_GREEN, "All Clear", "rgba(52, 211, 153, 0.14)"),
    "ADVISORY": (ACCENT_AMBER, "Advisory", "rgba(251, 191, 36, 0.15)"),
    "WARNING": (ACCENT_TERRA, "Warning", "rgba(240, 125, 91, 0.18)"),
    "EMERGENCY": (ACCENT_RED, "Emergency", "rgba(248, 113, 113, 0.22)"),
}

DRIFT_META: dict[str, tuple[str, str]] = {
    "HEALTHY": (ACCENT_GREEN, "Healthy"),
    "DRIFT_WARNING": (ACCENT_AMBER, "Warning"),
    "CRITICAL_DRIFT": (ACCENT_RED, "Critical Shift"),
    "COLLECTING_BASELINE": (ACCENT_CYAN, "Collecting Pairs"),
    "AWAITING_MATURE_FORECASTS": (ACCENT_CYAN, "Awaiting 24h"),
    "DEGRADED": (ACCENT_RED, "Degraded"),
    "INSUFFICIENT_HISTORY": (TEXT_MUTED, "Low History"),
}

CITY_GEO: dict[str, dict[str, Any]] = {
    "karachi": {
        "lat": 24.8607,
        "lon": 67.0011,
        "country": "Pakistan",
        "climate": "Arid Coastal",
        "coords": "24.86°N, 67.00°E",
        "tz": "Asia/Karachi",
        "tz_fallback": (5, "PKT"),
        "color": "#38BDF8",
        "label_offset": [0, 26],
    },
    "lahore": {
        "lat": 31.5204,
        "lon": 74.3587,
        "country": "Pakistan",
        "climate": "Indo-Gangetic Basin",
        "coords": "31.52°N, 74.36°E",
        "tz": "Asia/Karachi",
        "tz_fallback": (5, "PKT"),
        "color": "#F07D5B",
        "label_offset": [0, -24],
    },
    "london": {
        "lat": 51.5072,
        "lon": -0.1276,
        "country": "United Kingdom",
        "climate": "Temperate Maritime",
        "coords": "51.51°N, 0.13°W",
        "tz": "Europe/London",
        "tz_fallback": (0, "GMT"),
        "color": "#34D399",
        "label_offset": [0, -22],
    },
}

METRIC_META: dict[str, tuple[str, str, str]] = {
    "aqi": ("Air Quality (US AQI)", "AQI", ACCENT_TERRA),
    "temperature_c": ("Temperature", "°C", ACCENT_CYAN),
    "humidity_pct": ("Humidity", "%", ACCENT_GREEN),
    "precipitation_mm": ("Rainfall Rate", "mm/h", ACCENT_BLUE),
    "rain_probability_pct": ("Rain Chance", "%", ACCENT_BLUE),
    "uv_index": ("UV Index", "UV", ACCENT_AMBER),
    "wind_speed_kmh": ("Wind Speed", "km/h", "#CBD5E1"),
    "wind_u": ("Wind Vector U", "km/h", "#94A3B8"),
    "wind_v": ("Wind Vector V", "km/h", "#94A3B8"),
}

SHORT_METRIC_NAME: dict[str, str] = {
    "aqi": "US AQI",
    "temperature_c": "Temperature",
    "humidity_pct": "Humidity",
    "precipitation_mm": "Rainfall",
    "rain_probability_pct": "Rain Chance",
    "uv_index": "UV Index",
    "wind_speed_kmh": "Wind Speed",
    "wind_u": "Wind U",
    "wind_v": "Wind V",
}

FEATURE_LABELS: dict[str, str] = {
    "aqi": "US AQI",
    "temperature_c": "Temperature",
    "humidity_pct": "Humidity",
    "precipitation_mm": "Rainfall",
    "rain_probability_pct": "Rain Chance",
    "uv_index": "UV Index",
    "wind_speed_kmh": "Wind Speed",
    "surface_pressure_hpa": "Surface Pressure",
    "pm2_5": "PM2.5",
    "pm10": "PM10",
    "so2": "SO2",
    "no2": "NO2",
    "o3": "Ozone (O3)",
    "co": "CO",
    "doy_cos": "Season (DOY cos)",
    "doy_sin": "Season (DOY sin)",
    "month_cos": "Month (cos)",
    "month_sin": "Month (sin)",
    "aqi_lag_1h": "AQI (Lag 1h)",
    "aqi_lag_6h": "AQI (Lag 6h)",
    "aqi_lag_24h": "AQI (Lag 24h)",
    "aqi_lag_168h": "AQI (Lag 7d)",
    "aqi_roll24_max": "AQI 24h Max",
    "aqi_diff_3h": "AQI 3h Delta",
    "pm2_5_lag_1h": "PM2.5 (Lag 1h)",
    "pm2_5_lag_6h": "PM2.5 (Lag 6h)",
    "pm2_5_lag_24h": "PM2.5 (Lag 24h)",
    "uv_index_roll24_max": "UV 24h Max",
    "uv_index_diff_3h": "UV 3h Delta",
    "temperature_c_roll24_mean": "Temp 24h Mean",
    "temperature_c_lag_24h": "Temp (Lag 24h)",
    "temperature_c_lag_48h": "Temp (Lag 48h)",
    "humidity_pct_roll6_std": "Humidity 6h Std",
    "humidity_pct_roll24_std": "Humidity 24h Std",
    "precipitation_mm_roll24_sum": "Rain 24h Sum",
    "hour_local_sin": "Local Hour (sin)",
    "hour_local_cos": "Local Hour (cos)",
    "wind_u": "Wind Vector U",
    "wind_v": "Wind Vector V",
    "all_targets": "All Targets",
}

FAMILY_LABELS: dict[str, str] = {
    "classical_boosting": "Gradient Boosting",
    "classical_tree": "Random Forest",
    "classical_linear": "Linear / Ridge",
    "deep_learning": "Deep Learning (LSTM)",
    "statistical": "Statistical (SARIMAX)",
    "baseline": "24h Persistence",
}

ACTION_LABELS: dict[str, str] = {
    "dispatch_retrain_with_cooldown": "Dispatch Retrain (20h)",
    "alert_team_monitor": "Alert & Monitor",
    "collecting_baseline_pairs": "Collecting Pairs (<12)",
    "awaiting_24h_ground_truth": "Awaiting 24h Truth",
    "no_action": "No Action",
}

EDA_PLATES: list[tuple[str, str, str]] = [
    (
        "Distributions",
        "distributions_by_city.png",
        "Two-year hourly distributions contrasting Karachi (arid coastal), Lahore (smog-prone basin), and London (temperate maritime).",
    ),
    (
        "Diurnal & Seasonal",
        "diurnal_and_seasonal_profiles.png",
        "Local solar-hour and monthly cycles isolating Lahore's winter inversion smog vs. London's maritime stability.",
    ),
    (
        "Autocorrelation",
        "autocorrelation_24h_lags.png",
        "Continuous 1h–168h autocorrelation curves quantifying 24-hour predictability across all six weather metrics.",
    ),
    (
        "Correlations",
        "correlation_heatmap.png",
        "Per-city Spearman rank correlations highlighting pressure, humidity, and particulate couplings.",
    ),
    (
        "Imputation Audit",
        "imputation_peak_audit.png",
        "Synthetic 2h and 8h gap-masking audit confirming top-15% hazard peaks remain preserved for safety alerts.",
    ),
]

st.set_page_config(
    page_title="AgentWeather | 24-Hour Weather & Air Quality Forecast",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Timezone, Formatting & Utility Helpers
# ---------------------------------------------------------------------------

def _plural(n: int, singular: str, plural: str | None = None) -> str:
    word = singular if n == 1 else (plural or f"{singular}s")
    return f"{n} {word}"


def _chart_header(title: str, subtitle: str = "", sub_color: str = TEXT_MUTED) -> None:
    """Render crisp HTML chart title/subtitle outside ECharts canvas to prevent legend/axis collisions."""
    sub_html = (
        f"<div class='aw-mono' style='font-size:0.71rem;color:{sub_color};margin-top:3px;line-height:1.35;'>{html.escape(subtitle)}</div>"
        if subtitle
        else ""
    )
    st.html(
        f"""
        <div style="padding:2px 4px 6px 4px;">
          <div style="font-size:0.92rem;font-weight:700;color:{TEXT_PRIMARY};line-height:1.28;">{html.escape(title)}</div>
          {sub_html}
        </div>
        """
    )


def _to_local_dt(iso_str: str | None, city_key: str, tz_name: str | None = None) -> tuple[datetime | None, str]:
    if not iso_str:
        return None, "UTC"
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        target_tz = tz_name or CITY_GEO.get(city_key, {}).get("tz", "UTC")
        try:
            loc = dt.astimezone(ZoneInfo(target_tz))
            abbr = loc.tzname() or target_tz
            return loc, abbr
        except Exception:
            hrs, abbr = CITY_GEO.get(city_key, {}).get("tz_fallback", (0, "UTC"))
            loc = dt.astimezone(timezone(timedelta(hours=hrs)))
            return loc, abbr
    except Exception:
        return None, "UTC"


def _fmt_local(iso_str: str | None, city_key: str, tz_name: str | None = None, include_date: bool = True) -> str:
    loc, abbr = _to_local_dt(iso_str, city_key, tz_name)
    if loc is None:
        return iso_str or "N/A"
    if include_date:
        return f"{loc.strftime('%a %d %b, %I:%M %p').lstrip('0').replace(' 0', ' ')} {abbr}"
    return f"{loc.strftime('%I:%M %p').lstrip('0')} {abbr}"


def _fmt_local_hour_short(iso_str: str, city_key: str, tz_name: str | None = None) -> str:
    loc, _ = _to_local_dt(iso_str, city_key, tz_name)
    if loc is None:
        return iso_str
    return loc.strftime("%I %p").lstrip("0")


def _fmt_local_axis(iso_str: str, city_key: str, tz_name: str | None = None) -> str:
    loc, _ = _to_local_dt(iso_str, city_key, tz_name)
    if loc is None:
        return iso_str
    return loc.strftime("%d %b %H:%M")


def _fmt_utc(iso_str: str | None, short: bool = False) -> str:
    if not iso_str:
        return "N/A"
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.strftime("%d %b, %H:%M UTC") if short else dt.strftime("%d %b %Y, %H:%M UTC")
    except Exception:
        return iso_str


def _compass_label(deg: float) -> str:
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return dirs[int(((deg % 360.0) + 22.5) // 45.0) % 8]


def _aqi_category(val: float) -> tuple[str, str]:
    if val <= 50:
        return "Good", ACCENT_GREEN
    if val <= 100:
        return "Moderate", ACCENT_AMBER
    if val <= 150:
        return "Sensitive Groups", "#FB923C"
    if val <= 200:
        return "Unhealthy", ACCENT_TERRA
    if val <= 300:
        return "Very Unhealthy", ACCENT_RED
    return "Hazardous", "#DC2626"


def _weather_condition(
    temp_c: float,
    aqi: float,
    precip_mm: float,
    rain_prob: float,
    humidity: float,
    uv: float,
    wind_kmh: float,
    local_hour: int,
) -> tuple[str, str, str]:
    is_day = 6 <= local_hour <= 18
    if precip_mm >= 0.4 or rain_prob >= 55:
        return (
            "Rain Likely",
            "rain",
            "linear-gradient(135deg, rgba(59, 130, 246, 0.24) 0%, rgba(15, 22, 35, 0.96) 62%, rgba(14, 116, 144, 0.16) 100%)",
        )
    if aqi >= 151:
        return (
            "Smog & Haze",
            "haze",
            "linear-gradient(135deg, rgba(240, 125, 91, 0.24) 0%, rgba(15, 22, 35, 0.96) 58%, rgba(239, 68, 68, 0.14) 100%)",
        )
    if humidity >= 88 and wind_kmh <= 8:
        return (
            "Misty & Foggy",
            "fog",
            "linear-gradient(135deg, rgba(148, 163, 184, 0.22) 0%, rgba(15, 22, 35, 0.96) 62%, rgba(56, 189, 248, 0.12) 100%)",
        )
    if aqi >= 101:
        return (
            "Hazy Skies" if is_day else "Hazy Night",
            "haze_sun" if is_day else "fog",
            "linear-gradient(135deg, rgba(251, 191, 36, 0.19) 0%, rgba(15, 22, 35, 0.96) 62%, rgba(56, 189, 248, 0.10) 100%)",
        )
    if is_day and uv >= 2.0:
        return (
            "Mostly Sunny",
            "sun",
            "linear-gradient(135deg, rgba(56, 189, 248, 0.22) 0%, rgba(15, 22, 35, 0.96) 60%, rgba(251, 191, 36, 0.14) 100%)",
        )
    if is_day:
        return (
            "Partly Cloudy",
            "partly_cloudy",
            "linear-gradient(135deg, rgba(56, 189, 248, 0.20) 0%, rgba(15, 22, 35, 0.96) 65%, rgba(52, 211, 153, 0.10) 100%)",
        )
    return (
        "Clear & Cool" if temp_c < 16 else "Clear Night",
        "moon",
        "linear-gradient(135deg, rgba(56, 189, 248, 0.18) 0%, rgba(15, 22, 35, 0.96) 62%, rgba(99, 102, 241, 0.14) 100%)",
    )


def _human_feature(name: str) -> str:
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    out = name
    out = re.sub(r"_roll(\d+)_mean$", r" \1h Mean", out)
    out = re.sub(r"_roll(\d+)_std$", r" \1h Std", out)
    out = re.sub(r"_roll(\d+)_max$", r" \1h Max", out)
    out = re.sub(r"_roll(\d+)_sum$", r" \1h Sum", out)
    out = re.sub(r"_lag_(\d+h)$", r" (Lag \1)", out)
    out = re.sub(r"_diff_(\d+h)$", r" \1 Delta", out)
    for raw, pretty in sorted(FEATURE_LABELS.items(), key=lambda x: len(x[0]), reverse=True):
        out = re.sub(rf"\b{re.escape(raw)}\b", pretty, out)
    return out.replace("_", " ").strip()


def _human_rule(rule: str) -> str:
    tokens = re.split(r"(\s*<=?\s*|\s*>=?\s*|\s*==\s*)", rule)
    return "".join(_human_feature(t.strip()) if i % 2 == 0 else t for i, t in enumerate(tokens))


def _hex_to_rgb(hex_color: str) -> list[int]:
    h = hex_color.lstrip("#")
    return [int(h[i : i + 2], 16) for i in (0, 2, 4)]


def _pill_html(label: str, color: str) -> str:
    return (
        f"<span class='aw-pill' style='background:{color}1E;color:{color};border:1px solid {color}66;'>"
        f"<span class='aw-dot' style='background:{color};'></span>{html.escape(label)}</span>"
    )


def _stable_segmented(
    label: str,
    options: list[str],
    state_key: str,
    default_val: str | None = None,
    format_func: Any = None,
    width: str = "content",
) -> str:
    fallback = default_val if (default_val in options) else options[0]
    last_key = f"{state_key}__last"

    if state_key not in st.session_state or st.session_state[state_key] not in options:
        st.session_state[state_key] = fallback
    if last_key not in st.session_state or st.session_state[last_key] not in options:
        st.session_state[last_key] = st.session_state[state_key]

    kwargs: dict[str, Any] = {
        "options": options,
        "key": state_key,
        "label_visibility": "collapsed",
        "width": width,
    }
    if format_func is not None:
        kwargs["format_func"] = format_func

    val = st.segmented_control(label, **kwargs)
    if val in options:
        st.session_state[last_key] = val
        return val
    return st.session_state[last_key]


def _get_metric_mae(tournament: dict[str, Any], city_key: str, metric_key: str) -> float | None:
    m = tournament.get("cities", {}).get(city_key, {}).get("metrics", {}).get(metric_key)
    if not m:
        return None
    champ = m.get("champion_model")
    if not champ or champ not in m.get("candidates", {}):
        return None
    return float(m["candidates"][champ]["test"]["mae"])


def _compute_network_stats(tournament: dict[str, Any]) -> dict[str, Any]:
    cities_map = tournament.get("cities", {})
    total_rows = 0
    feature_count = 0
    val_beats = 0
    test_beats = 0
    total_targets = 0
    skills = []
    for cdata in cities_map.values():
        total_rows += int(cdata.get("total_rows", 0))
        feature_count = max(feature_count, int(cdata.get("feature_count", 0)))
        skills.append(float(cdata.get("mean_val_skill_pct", 0.0)))
        for m_info in cdata.get("metrics", {}).values():
            total_targets += 1
            if m_info.get("beats_baseline_val"):
                val_beats += 1
            if float(m_info.get("test_rmse_skill_pct", 0.0)) > 0:
                test_beats += 1
    mean_skill = sum(skills) / len(skills) if skills else 0.0
    return {
        "total_rows": total_rows,
        "feature_count": feature_count,
        "val_beats": val_beats,
        "test_beats": test_beats,
        "total_targets": total_targets,
        "mean_skill": mean_skill,
    }


# ---------------------------------------------------------------------------
# SVG Vector Instruments & Weather Icons (Base64-Encoded, Sanitizer-Safe)
# ---------------------------------------------------------------------------

def _svg_img_tag(svg_markup: str, width: str = "100%", alt: str = "") -> str:
    b64 = base64.b64encode(svg_markup.strip().encode("utf-8")).decode("ascii")
    return f'<img src="data:image/svg+xml;base64,{b64}" alt="{html.escape(alt)}" style="width:{width};height:auto;display:block;" />'


def _svg_brand_mark() -> str:
    svg = f"""
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 28 28">
      <defs>
        <linearGradient id="bm" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stop-color="{ACCENT_CYAN}"/>
          <stop offset="100%" stop-color="{ACCENT_TERRA}"/>
        </linearGradient>
      </defs>
      <circle cx="19" cy="8.5" r="4.2" fill="{ACCENT_AMBER}" opacity="0.9"/>
      <path d="M 4 17 Q 9 10 14.5 14.5 T 24 12" fill="none" stroke="url(#bm)" stroke-width="2.5" stroke-linecap="round"/>
      <path d="M 4 21.5 Q 10 16.5 15.5 20 T 24 18" fill="none" stroke="rgba(241,245,249,0.45)" stroke-width="1.8" stroke-linecap="round"/>
    </svg>
    """
    return _svg_img_tag(svg, width="26px", alt="AgentWeather")


def _svg_weather_icon(kind: str, size: str = "52px") -> str:
    if kind == "sun":
        body = f"""
          <circle cx="32" cy="32" r="11" fill="{ACCENT_AMBER}"/>
          <g stroke="{ACCENT_AMBER}" stroke-width="2.8" stroke-linecap="round">
            <line x1="32" y1="8" x2="32" y2="14"/><line x1="32" y1="50" x2="32" y2="56"/>
            <line x1="8" y1="32" x2="14" y2="32"/><line x1="50" y1="32" x2="56" y2="32"/>
            <line x1="15" y1="15" x2="19.5" y2="19.5"/><line x1="44.5" y1="44.5" x2="49" y2="49"/>
            <line x1="49" y1="15" x2="44.5" y2="19.5"/><line x1="19.5" y1="44.5" x2="15" y2="49"/>
          </g>
        """
    elif kind == "moon":
        body = f"""
          <path d="M 38 14 A 18 18 0 1 0 50 42 A 14 14 0 1 1 38 14 Z" fill="{ACCENT_CYAN}"/>
          <circle cx="46" cy="18" r="2.2" fill="{ACCENT_AMBER}" opacity="0.85"/>
          <circle cx="52" cy="26" r="1.5" fill="{TEXT_PRIMARY}" opacity="0.65"/>
        """
    elif kind == "rain":
        body = f"""
          <path d="M 18 36 H 46 A 9 9 0 0 0 45 18 A 13 13 0 0 0 20 20 A 8 8 0 0 0 18 36 Z" fill="#94A3B8"/>
          <g stroke="{ACCENT_CYAN}" stroke-width="2.8" stroke-linecap="round">
            <line x1="22" y1="42" x2="19" y2="51"/>
            <line x1="32" y1="42" x2="29" y2="53"/>
            <line x1="42" y1="42" x2="39" y2="51"/>
          </g>
        """
    elif kind == "haze":
        body = f"""
          <circle cx="32" cy="24" r="10" fill="{ACCENT_TERRA}" opacity="0.9"/>
          <g stroke="{ACCENT_TERRA}" stroke-width="3" stroke-linecap="round" opacity="0.85">
            <line x1="12" y1="38" x2="52" y2="38"/>
            <line x1="16" y1="45" x2="48" y2="45" opacity="0.72"/>
            <line x1="20" y1="52" x2="44" y2="52" opacity="0.5"/>
          </g>
        """
    elif kind == "haze_sun":
        body = f"""
          <circle cx="32" cy="24" r="10" fill="{ACCENT_AMBER}" opacity="0.95"/>
          <g stroke="#CBD5E1" stroke-width="3" stroke-linecap="round" opacity="0.82">
            <line x1="12" y1="38" x2="52" y2="38"/>
            <line x1="16" y1="45" x2="48" y2="45" opacity="0.65"/>
            <line x1="22" y1="52" x2="42" y2="52" opacity="0.45"/>
          </g>
        """
    elif kind == "fog":
        body = f"""
          <path d="M 16 32 H 48 A 8 8 0 0 0 47 16 A 12 12 0 0 0 24 18 A 7 7 0 0 0 16 32 Z" fill="#CBD5E1" opacity="0.85"/>
          <g stroke="{TEXT_MUTED}" stroke-width="2.8" stroke-linecap="round">
            <line x1="12" y1="40" x2="52" y2="40"/>
            <line x1="18" y1="47" x2="46" y2="47"/>
            <line x1="22" y1="54" x2="42" y2="54"/>
          </g>
        """
    else:
        body = f"""
          <circle cx="24" cy="23" r="9" fill="{ACCENT_AMBER}"/>
          <path d="M 22 44 H 48 A 8.5 8.5 0 0 0 47 27 A 11.5 11.5 0 0 0 25 29 A 7.5 7.5 0 0 0 22 44 Z" fill="#E2E8F0"/>
        """
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">{body}</svg>'
    return _svg_img_tag(svg, width=size, alt=kind)


def _svg_aqi_instrument(aqi_24h: float) -> str:
    cat, col = _aqi_category(aqi_24h)
    frac = min(max(aqi_24h / 400.0, 0.0), 1.0)
    angle_rad = math.pi * (1.0 - frac)
    cx, cy, r = 155.0, 122.0, 96.0
    nx = cx + r * math.cos(angle_rad)
    ny = cy - r * math.sin(angle_rad)

    tick_svg = []
    for val in (0, 100, 200, 300, 400):
        ang = math.pi * (1.0 - val / 400.0)
        x1 = cx + (r - 13) * math.cos(ang)
        y1 = cy - (r - 13) * math.sin(ang)
        x2 = cx + (r - 6) * math.cos(ang)
        y2 = cy - (r - 6) * math.sin(ang)
        tick_svg.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="rgba(255,255,255,0.24)" stroke-width="1.4"/>'
        )

    svg = f"""
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 310 144">
      <defs>
        <linearGradient id="aqiSpectrum" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stop-color="#34D399"/>
          <stop offset="24%" stop-color="#FBBF24"/>
          <stop offset="42%" stop-color="#FB923C"/>
          <stop offset="60%" stop-color="#F07D5B"/>
          <stop offset="80%" stop-color="#F87171"/>
          <stop offset="100%" stop-color="#B91C1C"/>
        </linearGradient>
      </defs>
      <path d="M 59 122 A 96 96 0 0 1 251 122" fill="none" stroke="rgba(255,255,255,0.08)" stroke-width="16" stroke-linecap="round"/>
      <path d="M 59 122 A 96 96 0 0 1 251 122" fill="none" stroke="url(#aqiSpectrum)" stroke-width="12.5" stroke-linecap="round"/>
      {''.join(tick_svg)}
      <circle cx="{nx:.1f}" cy="{ny:.1f}" r="10.5" fill="{col}" opacity="0.28"/>
      <circle cx="{nx:.1f}" cy="{ny:.1f}" r="6.2" fill="#FFFFFF" stroke="{BG_PANEL}" stroke-width="2.4"/>
      <text x="155" y="92" text-anchor="middle" fill="{col}" font-size="40" font-weight="700" font-family="IBM Plex Mono, monospace">{aqi_24h:.0f}</text>
      <text x="155" y="116" text-anchor="middle" fill="{TEXT_PRIMARY}" font-size="13" font-weight="600" font-family="Plus Jakarta Sans, sans-serif">{cat}</text>
      <text x="38" y="136" text-anchor="middle" fill="{TEXT_MUTED}" font-size="10" font-family="IBM Plex Mono, monospace">0</text>
      <text x="272" y="136" text-anchor="middle" fill="{TEXT_MUTED}" font-size="10" font-family="IBM Plex Mono, monospace">400+</text>
    </svg>
    """
    return _svg_img_tag(svg, width="100%", alt=f"US AQI {aqi_24h:.0f}")


def _svg_wind_instrument(speed_kmh: float, deg: float) -> str:
    cardinal = _compass_label(deg)
    cx, cy, r_outer = 74.0, 68.0, 56.0
    ticks = []
    for a in range(0, 360, 15):
        rad = math.radians(a)
        r_in = 48.0 if a % 90 == 0 else (51.0 if a % 45 == 0 else 53.0)
        x1, y1 = cx + r_in * math.sin(rad), cy - r_in * math.cos(rad)
        x2, y2 = cx + r_outer * math.sin(rad), cy - r_outer * math.cos(rad)
        stroke = "rgba(255,255,255,0.44)" if a % 90 == 0 else "rgba(255,255,255,0.14)"
        ticks.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="1.3"/>')

    svg = f"""
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 330 136">
      <circle cx="{cx}" cy="{cy}" r="{r_outer}" fill="{BG_ELEVATED}" stroke="rgba(255,255,255,0.13)" stroke-width="1.5"/>
      <circle cx="{cx}" cy="{cy}" r="35" fill="none" stroke="rgba(255,255,255,0.07)" stroke-dasharray="2 3"/>
      {''.join(ticks)}
      <text x="{cx}" y="27" text-anchor="middle" fill="{TEXT_PRIMARY}" font-size="10.5" font-weight="700" font-family="IBM Plex Mono, monospace">N</text>
      <text x="116" y="72" text-anchor="middle" fill="{TEXT_MUTED}" font-size="10" font-family="IBM Plex Mono, monospace">E</text>
      <text x="{cx}" y="114" text-anchor="middle" fill="{TEXT_MUTED}" font-size="10" font-family="IBM Plex Mono, monospace">S</text>
      <text x="32" y="72" text-anchor="middle" fill="{TEXT_MUTED}" font-size="10" font-family="IBM Plex Mono, monospace">W</text>
      <g transform="rotate({deg:.1f} {cx} {cy})">
        <line x1="{cx}" y1="88" x2="{cx}" y2="34" stroke="{ACCENT_CYAN}" stroke-width="3.2" stroke-linecap="round"/>
        <polygon points="{cx},24 66,39 82,39" fill="{ACCENT_CYAN}"/>
      </g>
      <circle cx="{cx}" cy="{cy}" r="4.6" fill="#FFFFFF"/>

      <text x="154" y="36" fill="{TEXT_MUTED}" font-size="11" font-family="Plus Jakarta Sans, sans-serif">24h Wind Speed</text>
      <text x="154" y="74" fill="{TEXT_PRIMARY}" font-size="34" font-weight="700" font-family="IBM Plex Mono, monospace">{speed_kmh:.1f}<tspan dx="5" fill="{TEXT_MUTED}" font-size="13" font-weight="500">km/h</tspan></text>
      <text x="154" y="100" fill="{ACCENT_CYAN}" font-size="14" font-weight="600" font-family="IBM Plex Mono, monospace">{deg:.1f}° ({cardinal})</text>
      <text x="154" y="120" fill="{TEXT_MUTED}" font-size="10.5" font-family="Plus Jakarta Sans, sans-serif">Vector U/V bearing</text>
    </svg>
    """
    return _svg_img_tag(svg, width="100%", alt=f"Wind {speed_kmh:.1f} km/h at {deg:.0f} degrees")


def _svg_sparkline(values: list[float], color: str) -> str:
    if len(values) < 2:
        return ""
    lo, hi = min(values), max(values)
    span = max(hi - lo, 1e-6)
    w, h = 280.0, 40.0
    pts = []
    for idx, val in enumerate(values):
        x = (idx / (len(values) - 1)) * (w - 8.0) + 4.0
        y = h - 5.0 - ((val - lo) / span) * (h - 10.0)
        pts.append(f"{x:.1f},{y:.1f}")
    poly = " ".join(pts)
    area = f"4,{h} {poly} {w - 4},{h}"
    last_x, last_y = pts[-1].split(",")
    svg = f"""
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {int(w)} {int(h)}">
      <defs>
        <linearGradient id="sp_{color.lstrip('#')}" x1="0%" y1="0%" x2="0%" y2="100%">
          <stop offset="0%" stop-color="{color}" stop-opacity="0.28"/>
          <stop offset="100%" stop-color="{color}" stop-opacity="0.01"/>
        </linearGradient>
      </defs>
      <polygon points="{area}" fill="url(#sp_{color.lstrip('#')})"/>
      <polyline points="{poly}" fill="none" stroke="{color}" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="{last_x}" cy="{last_y}" r="3.4" fill="{color}"/>
    </svg>
    """
    return _svg_img_tag(svg, width="100%", alt="24h trend")


def _svg_agent_pipeline(call_logs: list[dict[str, Any]], failed_count: int, retrain_flag: bool) -> str:
    alert_lats = [float(c["latency_ms"]) for c in call_logs if c.get("agent_name") == "alert_agent"]
    rep_lats = [float(c["latency_ms"]) for c in call_logs if c.get("agent_name") == "report_agent"]
    a_lat = f"{sum(alert_lats)/len(alert_lats):.0f} ms avg" if alert_lats else "Rule-only"
    r_lat = f"{sum(rep_lats)/len(rep_lats):.0f} ms avg" if rep_lats else "Fallback"
    fail_clr = ACCENT_RED if failed_count else ACCENT_GREEN
    drift_clr = ACCENT_AMBER if retrain_flag else ACCENT_GREEN
    drift_txt = "Retrain gate ON" if retrain_flag else "Within bounds"

    nodes = [
        (12, "1. Forecast Agent", "27 champion targets", "Hopsworks ledger", ACCENT_CYAN),
        (244, "2. Alert Agent", a_lat, "3 audiences · Groq", fail_clr),
        (476, "3. Drift Agent", "Seasonal DOY ±30d", drift_txt, drift_clr),
        (708, "4. Report Agent", r_lat, "Plain-English outlook", fail_clr),
    ]
    blocks = []
    for x, title, line1, line2, clr in nodes:
        blocks.append(
            f"""
            <rect x="{x}" y="12" width="198" height="86" rx="10" fill="{BG_ELEVATED}" stroke="rgba(255,255,255,0.12)" stroke-width="1.2"/>
            <rect x="{x}" y="12" width="4" height="86" rx="2" fill="{clr}"/>
            <circle cx="{x + 180}" cy="30" r="4.2" fill="{clr}"/>
            <text x="{x + 16}" y="34" fill="{TEXT_PRIMARY}" font-size="13" font-weight="600" font-family="Plus Jakarta Sans, sans-serif">{title}</text>
            <text x="{x + 16}" y="58" fill="{clr}" font-size="12" font-weight="600" font-family="IBM Plex Mono, monospace">{line1}</text>
            <text x="{x + 16}" y="80" fill="{TEXT_MUTED}" font-size="10.8" font-family="Plus Jakarta Sans, sans-serif">{line2}</text>
            """
        )
    arrows = []
    for ax in (210, 442, 674):
        arrows.append(
            f'<line x1="{ax + 4}" y1="55" x2="{ax + 26}" y2="55" stroke="rgba(255,255,255,0.32)" stroke-width="1.7"/>'
            f'<polygon points="{ax + 32},55 {ax + 24},50 {ax + 24},60" fill="rgba(255,255,255,0.45)"/>'
        )
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 918 110">{"".join(blocks)}{"".join(arrows)}</svg>'
    return _svg_img_tag(svg, width="100%", alt="LangGraph 4-Agent Flow")


def _parse_audience_sections(advisory_md: str) -> tuple[str, dict[str, str]]:
    pattern = re.compile(
        r"\*\*(General Public|Sensitive Groups|Outdoor Workers):?\*\*\s*:?",
        re.IGNORECASE,
    )
    matches = list(pattern.finditer(advisory_md))
    if not matches:
        return advisory_md.strip(), {}

    intro = advisory_md[: matches[0].start()].strip()
    sections: dict[str, str] = {}
    for idx, m in enumerate(matches):
        key = m.group(1).title()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(advisory_md)
        body = advisory_md[start:end].strip()
        lines = [ln.strip().lstrip("-• ").strip() for ln in body.splitlines() if ln.strip()]
        sections[key] = " ".join(lines)
    return intro, sections


# ---------------------------------------------------------------------------
# Artifact Loaders (Orphan live-data First, Local Fallback)
# ---------------------------------------------------------------------------

@st.cache_data(ttl=600, show_spinner=False)
def load_artifact_json(remote_rel: str, local_path: Path, prefer_remote: bool = True) -> tuple[Any, str]:
    if prefer_remote and LIVE_DATA_BASE:
        url = f"{LIVE_DATA_BASE}/{remote_rel}"
        try:
            resp = requests.get(url, timeout=4.5)
            if resp.ok:
                return resp.json(), "live-data"
        except Exception:
            pass
    if local_path.exists():
        return json.loads(local_path.read_text(encoding="utf-8")), "local"
    return None, "missing"


@st.cache_data(ttl=600, show_spinner=False)
def load_artifact_bytes(remote_rel: str, local_path: Path, prefer_remote: bool = True) -> tuple[bytes | None, str]:
    if prefer_remote and LIVE_DATA_BASE:
        url = f"{LIVE_DATA_BASE}/{remote_rel}"
        try:
            resp = requests.get(url, timeout=5.0)
            if resp.ok and resp.content:
                return resp.content, "live-data"
        except Exception:
            pass
    if local_path.exists():
        return local_path.read_bytes(), "local"
    return None, "missing"


# ---------------------------------------------------------------------------
# Theme & CSS
# ---------------------------------------------------------------------------

def inject_theme_css() -> None:
    st.html(
        f"""
        <style>
          @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

          html, body, [class*="css"] {{
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: {TEXT_PRIMARY};
          }}
          .stApp {{
            background-color: {BG_CANVAS};
            background-image:
              radial-gradient(ellipse 85% 48% at 18% -10%, rgba(56, 189, 248, 0.11), transparent 58%),
              radial-gradient(ellipse 65% 40% at 88% -4%, rgba(240, 125, 91, 0.08), transparent 55%),
              linear-gradient(180deg, #070B12 0%, #090E18 100%);
          }}
          header[data-testid="stHeader"] {{
            background: rgba(7, 11, 18, 0.78);
            backdrop-filter: blur(14px);
            border-bottom: 1px solid {BORDER_HAIRLINE};
          }}
          section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #0B101B 0%, #070B12 100%);
            border-right: 1px solid {BORDER_HAIRLINE};
          }}
          section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
            padding: 0.25rem 1rem 1rem 1rem !important;
          }}
          section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
            gap: 0.55rem !important;
          }}
          .block-container {{
            padding-top: 3.6rem !important;
            padding-bottom: 2.5rem;
            max-width: 1440px;
          }}
          [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {BG_PANEL};
            border: 1px solid {BORDER_HAIRLINE} !important;
            border-radius: 14px !important;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05), 0 12px 32px rgba(0, 0, 0, 0.28);
          }}
          div[data-testid="stButtonGroup"] button {{
            border-radius: 9px !important;
            font-size: 0.82rem !important;
            font-weight: 600 !important;
            border-color: {BORDER_HAIRLINE} !important;
            transition: all 140ms ease-out !important;
          }}
          div[data-testid="stButtonGroup"] button[kind="segmented_controlActive"],
          div[data-testid="stButtonGroup"] button[aria-pressed="true"] {{
            background: linear-gradient(180deg, rgba(56, 189, 248, 0.20), rgba(59, 130, 246, 0.13)) !important;
            border-color: rgba(56, 189, 248, 0.55) !important;
            color: #FFFFFF !important;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.14) !important;
          }}
          section[data-testid="stSidebar"] .stButton > button {{
            background: rgba(15, 22, 35, 0.92) !important;
            border: 1px solid {BORDER_HAIRLINE} !important;
            border-radius: 9px !important;
            color: {TEXT_SECONDARY} !important;
            font-family: 'IBM Plex Mono', monospace !important;
            font-size: 0.74rem !important;
            font-weight: 500 !important;
            padding: 0.44rem 0.75rem !important;
          }}
          section[data-testid="stSidebar"] .stButton > button:hover {{
            border-color: rgba(56, 189, 248, 0.55) !important;
            color: #FFFFFF !important;
          }}
          .aw-mono {{
            font-family: 'IBM Plex Mono', monospace;
            font-variant-numeric: tabular-nums;
          }}
          .aw-panel {{
            background: linear-gradient(180deg, #131C2C 0%, {BG_PANEL} 100%);
            border: 1px solid {BORDER_HAIRLINE};
            border-radius: 14px;
            padding: 18px 22px;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06), 0 12px 30px rgba(0, 0, 0, 0.30);
            box-sizing: border-box;
          }}
          .aw-weather-hero {{
            border: 1px solid rgba(255, 255, 255, 0.11);
            border-radius: 16px;
            padding: 22px 26px;
            margin: 8px 0 14px 0;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08), 0 16px 40px rgba(0, 0, 0, 0.35);
          }}
          .aw-hero-top {{
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            flex-wrap: wrap;
            gap: 16px;
          }}
          .aw-hero-metrics {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 12px;
            margin-top: 18px;
            padding-top: 16px;
            border-top: 1px solid rgba(255, 255, 255, 0.09);
          }}
          .aw-hero-stat {{
            background: rgba(7, 11, 18, 0.45);
            border: 1px solid rgba(255, 255, 255, 0.07);
            border-radius: 11px;
            padding: 11px 14px;
          }}
          .aw-hour-strip {{
            display: grid;
            grid-template-columns: repeat(8, minmax(0, 1fr));
            gap: 9px;
            margin: 10px 0 16px 0;
          }}
          .aw-hour-card {{
            background: rgba(15, 22, 35, 0.85);
            border: 1px solid {BORDER_HAIRLINE};
            border-radius: 12px;
            padding: 11px 6px;
            text-align: center;
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 5px;
          }}
          .aw-hour-card-final {{
            background: linear-gradient(180deg, rgba(56, 189, 248, 0.14), rgba(15, 22, 35, 0.94));
            border-color: rgba(56, 189, 248, 0.45);
          }}
          .aw-ribbon {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            background: rgba(15, 22, 35, 0.78);
            border: 1px solid {BORDER_HAIRLINE};
            border-radius: 14px;
            margin: 10px 0 16px 0;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
          }}
          .aw-ribbon-cell {{
            padding: 14px 18px;
            border-right: 1px solid {BORDER_HAIRLINE};
          }}
          .aw-ribbon-cell:last-child {{
            border-right: none;
          }}
          .aw-ribbon-label {{
            font-size: 0.74rem;
            color: {TEXT_MUTED};
            font-weight: 500;
            margin-bottom: 5px;
          }}
          .aw-ribbon-val {{
            font-family: 'IBM Plex Mono', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 1.42rem;
            font-weight: 600;
            color: {TEXT_PRIMARY};
            line-height: 1.15;
          }}
          .aw-ribbon-sub {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.71rem;
            color: {TEXT_MUTED};
            margin-top: 4px;
          }}
          .aw-section-head {{
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            gap: 14px;
            margin: 8px 0 12px 0;
          }}
          .aw-h1 {{
            font-size: 1.56rem;
            font-weight: 800;
            letter-spacing: -0.025em;
            color: {TEXT_PRIMARY};
            margin: 0;
            line-height: 1.2;
          }}
          .aw-h2 {{
            font-size: 1.02rem;
            font-weight: 700;
            letter-spacing: -0.01em;
            color: {TEXT_PRIMARY};
            margin: 0;
          }}
          .aw-sub {{
            font-size: 0.85rem;
            color: {TEXT_MUTED};
            margin-top: 4px;
          }}
          .aw-pill {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 10px;
            border-radius: 999px;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.70rem;
            font-weight: 600;
            white-space: nowrap;
            flex-shrink: 0;
          }}
          .aw-dot {{
            width: 6.5px;
            height: 6.5px;
            border-radius: 50%;
            display: inline-block;
          }}
          .aw-chip {{
            display: inline-block;
            padding: 3px 9px;
            margin: 3px 5px 3px 0;
            border-radius: 6px;
            background: {BG_ELEVATED};
            border: 1px solid {BORDER_HAIRLINE};
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.72rem;
            color: {TEXT_SECONDARY};
          }}
          .aw-audience-card {{
            background: rgba(22, 32, 50, 0.72);
            border: 1px solid {BORDER_HAIRLINE};
            border-radius: 10px;
            padding: 12px 15px;
            margin-bottom: 10px;
          }}
          .aw-station-strip {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 14px;
            margin: 12px 0 16px 0;
          }}
          .aw-sb-head {{
            padding: 0 2px 10px 2px;
            border-bottom: 1px solid {BORDER_HAIRLINE};
            margin-bottom: 2px;
          }}
          .aw-sb-label {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.65rem;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: {TEXT_MUTED};
            margin: 6px 0 4px 2px;
          }}
          .aw-sb-list {{
            background: rgba(15, 22, 35, 0.8);
            border: 1px solid {BORDER_HAIRLINE};
            border-radius: 11px;
            overflow: hidden;
          }}
          .aw-sb-item {{
            padding: 9px 11px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.06);
          }}
          .aw-sb-item:last-child {{
            border-bottom: none;
          }}
          .aw-sb-grid {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            background: rgba(15, 22, 35, 0.8);
            border: 1px solid {BORDER_HAIRLINE};
            border-radius: 11px;
            overflow: hidden;
          }}
          .aw-sb-cell {{
            padding: 8px 10px;
            border-right: 1px solid rgba(255, 255, 255, 0.06);
            border-bottom: 1px solid rgba(255, 255, 255, 0.06);
          }}
          .aw-sb-cell:nth-child(2n) {{ border-right: none; }}
          .aw-sb-cell:nth-last-child(-n+2) {{ border-bottom: none; }}
          .aw-codebox {{
            background: #080C14;
            border: 1px solid {BORDER_HAIRLINE};
            border-radius: 9px;
            padding: 12px 14px;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.75rem;
            line-height: 1.55;
            color: {TEXT_SECONDARY};
            white-space: pre-wrap;
            word-break: break-word;
            max-height: 230px;
            overflow-y: auto;
          }}
          .aw-arch-footer {{
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 10px;
            padding: 11px 16px;
            margin-top: 14px;
            border-radius: 11px;
            background: rgba(15, 22, 35, 0.68);
            border: 1px solid {BORDER_HAIRLINE};
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.72rem;
            color: {TEXT_MUTED};
          }}
          @media (max-width: 1180px) {{
            .aw-hour-strip {{ grid-template-columns: repeat(4, minmax(0, 1fr)); }}
            .aw-hero-metrics, .aw-ribbon {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
            .aw-station-strip {{ grid-template-columns: 1fr; }}
          }}
        </style>
        """
    )


# ---------------------------------------------------------------------------
# ECharts & PyDeck Builders (No Inline ECharts Titles — Zero Overlap)
# ---------------------------------------------------------------------------

def build_observed_to_forecast_option(
    fdata: dict[str, Any],
    city_key: str,
    metric_key: str,
) -> tuple[str, str, dict[str, Any]]:
    """Return (title, subtitle, echarts_option) for Past 72h Observed -> Next 24h Forecast."""
    lbl, unit, clr = METRIC_META.get(metric_key, (metric_key, "", ACCENT_CYAN))
    tz_name = fdata.get("timezone")
    obs_ts = list(fdata.get("observed_history_timestamps_utc", []))
    obs_vals = list(fdata.get("observed_history_curves", {}).get(metric_key, []))
    fc_ts = list(fdata.get("hourly_timestamps_utc", []))
    fc_vals = list(fdata.get("hourly_curves", {}).get(metric_key, []))

    if not obs_ts or not obs_vals:
        obs_ts = [fdata["origin_timestamp_utc"]]
        obs_vals = [round(float(fdata["current_observation"].get(metric_key, 0.0)), 2)]

    n_obs = len(obs_ts)
    all_ts = obs_ts + fc_ts
    xs = [_fmt_local_axis(t, city_key, tz_name) for t in all_ts]
    now_label = xs[n_obs - 1]
    end_label = xs[-1]

    obs_series: list[Any] = [v for v in obs_vals] + [None] * len(fc_vals)
    fc_series: list[Any] = [None] * (n_obs - 1) + [obs_vals[-1]] + [round(float(v), 2) for v in fc_vals]

    option = {
        "backgroundColor": BG_PANEL,
        "tooltip": {
            "trigger": "axis",
            "backgroundColor": BG_ELEVATED,
            "borderColor": BORDER_STRONG,
            "textStyle": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 11.5},
        },
        "legend": {
            "top": 4,
            "right": 12,
            "textStyle": {"color": TEXT_SECONDARY, "fontSize": 11.5, "fontFamily": "Plus Jakarta Sans"},
        },
        "grid": {"left": 54, "right": 20, "top": 44, "bottom": 30},
        "xAxis": {
            "type": "category",
            "boundaryGap": False,
            "data": xs,
            "axisLine": {"lineStyle": {"color": "rgba(255,255,255,0.12)"}},
            "axisLabel": {
                "color": TEXT_MUTED,
                "fontSize": 10,
                "fontFamily": "IBM Plex Mono",
                "interval": max(1, len(xs) // 7),
            },
        },
        "yAxis": {
            "type": "value",
            "name": unit,
            "nameGap": 12,
            "nameTextStyle": {"color": TEXT_MUTED, "fontSize": 10.5, "fontFamily": "IBM Plex Mono"},
            "scale": True,
            "axisLabel": {"color": TEXT_MUTED, "fontSize": 10.5, "fontFamily": "IBM Plex Mono"},
            "splitLine": {"lineStyle": {"color": "rgba(255,255,255,0.06)"}},
        },
        "series": [
            {
                "name": f"Observed (Past {n_obs}h)",
                "type": "line",
                "data": obs_series,
                "smooth": 0.22,
                "showSymbol": False,
                "lineStyle": {"width": 2.4, "color": "#E2E8F0"},
                "itemStyle": {"color": "#E2E8F0"},
            },
            {
                "name": "24h Forecast",
                "type": "line",
                "data": fc_series,
                "smooth": 0.25,
                "showSymbol": False,
                "lineStyle": {"width": 2.8, "type": "dashed", "color": clr},
                "itemStyle": {"color": clr},
                "areaStyle": {
                    "color": {
                        "type": "linear",
                        "x": 0,
                        "y": 0,
                        "x2": 0,
                        "y2": 1,
                        "colorStops": [
                            {"offset": 0, "color": f"{clr}45"},
                            {"offset": 1, "color": f"{clr}03"},
                        ],
                    }
                },
                "markArea": {
                    "silent": True,
                    "itemStyle": {"color": "rgba(56, 189, 248, 0.06)"},
                    "label": {
                        "show": True,
                        "position": "insideTop",
                        "color": ACCENT_CYAN,
                        "fontSize": 11,
                        "fontFamily": "IBM Plex Mono",
                    },
                    "data": [[{"name": "Next 24h Forecast", "xAxis": now_label}, {"xAxis": end_label}]],
                },
                "markLine": {
                    "silent": True,
                    "symbol": "none",
                    "lineStyle": {"type": "solid", "color": "rgba(255,255,255,0.35)", "width": 1.3},
                    "label": {
                        "formatter": "Now",
                        "color": TEXT_PRIMARY,
                        "fontSize": 10.5,
                        "fontFamily": "IBM Plex Mono",
                        "backgroundColor": BG_ELEVATED,
                        "padding": [3, 6],
                        "borderRadius": 4,
                    },
                    "data": [{"xAxis": now_label}],
                },
            },
        ],
    }
    title = f"{fdata['display_name']} — {lbl}"
    subtitle = f"Past {n_obs}h observed vs. next {len(fc_vals)}h forecast ({unit}, local time)"
    return title, subtitle, option


def build_station_map(forecasts: dict[str, Any], alerts: dict[str, Any]) -> pdk.Deck:
    rows = []
    for ck, fdata in forecasts.items():
        geo = CITY_GEO.get(ck)
        if not geo:
            continue
        sev = alerts.get(ck, {}).get("max_severity", "NONE")
        sev_hex, sev_lbl, _ = SEV_META.get(sev, (ACCENT_CYAN, sev, ""))
        f24 = fdata["forecast_24h"]
        rows.append(
            {
                "city": fdata["display_name"],
                "country": geo["country"],
                "climate": geo["climate"],
                "lat": geo["lat"],
                "lon": geo["lon"],
                "aqi_24h": round(float(f24["aqi"]), 1),
                "temp_24h": round(float(f24["temperature_c"]), 1),
                "severity": sev_lbl,
                "color": _hex_to_rgb(sev_hex) + [240],
                "halo": _hex_to_rgb(sev_hex) + [62],
                "outer_ring": _hex_to_rgb(sev_hex) + [28],
                "label_offset": geo["label_offset"],
            }
        )
    map_df = pd.DataFrame(rows)
    arcs_df = pd.DataFrame(
        [
            {"from_lon": CITY_GEO["london"]["lon"], "from_lat": CITY_GEO["london"]["lat"], "to_lon": CITY_GEO["lahore"]["lon"], "to_lat": CITY_GEO["lahore"]["lat"]},
            {"from_lon": CITY_GEO["london"]["lon"], "from_lat": CITY_GEO["london"]["lat"], "to_lon": CITY_GEO["karachi"]["lon"], "to_lat": CITY_GEO["karachi"]["lat"]},
            {"from_lon": CITY_GEO["karachi"]["lon"], "from_lat": CITY_GEO["karachi"]["lat"], "to_lon": CITY_GEO["lahore"]["lon"], "to_lat": CITY_GEO["lahore"]["lat"]},
        ]
    )

    layers = [
        pdk.Layer("ArcLayer", data=arcs_df, get_source_position="[from_lon, from_lat]", get_target_position="[to_lon, to_lat]", get_source_color=[56, 189, 248, 90], get_target_color=[240, 125, 91, 110], get_width=1.8, pickable=False),
        pdk.Layer("ScatterplotLayer", data=map_df, get_position="[lon, lat]", get_fill_color="outer_ring", get_radius=620000, radius_min_pixels=20, radius_max_pixels=36, pickable=False),
        pdk.Layer("ScatterplotLayer", data=map_df, get_position="[lon, lat]", get_fill_color="halo", get_radius=340000, radius_min_pixels=12, radius_max_pixels=22, pickable=False),
        pdk.Layer("ScatterplotLayer", data=map_df, get_position="[lon, lat]", get_fill_color="color", get_line_color=[241, 245, 249, 240], line_width_min_pixels=1.8, stroked=True, get_radius=150000, radius_min_pixels=7, radius_max_pixels=12, pickable=True),
        pdk.Layer("TextLayer", data=map_df, get_position="[lon, lat]", get_text="city", get_size=13, get_color=[241, 245, 249, 250], get_pixel_offset="label_offset", get_alignment_baseline="'center'"),
    ]
    return pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(latitude=39.0, longitude=38.0, zoom=1.35, pitch=14),
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        tooltip={
            "html": "<b>{city}, {country}</b><br/>{climate}<br/>24h AQI: <b>{aqi_24h}</b> · Temp: <b>{temp_24h} °C</b><br/>Status: <b>{severity}</b>",
            "style": {"backgroundColor": BG_ELEVATED, "color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono, monospace", "fontSize": "12px", "border": "1px solid rgba(255,255,255,0.18)"},
        },
    )


# ---------------------------------------------------------------------------
# View 1: Weather Report (Default Product Landing View)
# ---------------------------------------------------------------------------

def render_weather_report(
    city_key: str,
    forecasts: dict[str, Any],
    alerts: dict[str, Any],
    reports: dict[str, Any],
    tournament: dict[str, Any],
) -> None:
    fdata = forecasts[city_key]
    adata = alerts.get(city_key, {})
    report_city = reports.get("cities", {}).get(city_key, {})

    obs = fdata["current_observation"]
    f24 = fdata["forecast_24h"]
    curves = fdata.get("hourly_curves", {})
    ts_list = fdata.get("hourly_timestamps_utc", [])
    models_used = fdata.get("models_used", {})
    tz_name = fdata.get("timezone")
    geo = CITY_GEO.get(city_key, {})

    sev = adata.get("max_severity", "NONE")
    sev_clr, sev_lbl, _ = SEV_META.get(sev, (ACCENT_CYAN, sev, "transparent"))

    loc_now, _ = _to_local_dt(fdata["origin_timestamp_utc"], city_key, tz_name)
    loc_hour = loc_now.hour if loc_now else 12
    cond_lbl, icon_kind, hero_bg = _weather_condition(
        float(f24["temperature_c"]),
        float(f24["aqi"]),
        float(f24["precipitation_mm"]),
        float(f24["rain_probability_pct"]),
        float(f24["humidity_pct"]),
        float(f24["uv_index"]),
        float(f24["wind_speed_kmh"]),
        loc_hour,
    )

    aqi_cat, aqi_col = _aqi_category(float(f24["aqi"]))
    aqi_peak = max([float(f24["aqi"])] + [float(x) for x in curves.get("aqi", [])])
    t_curve = curves.get("temperature_c", [])
    t_lo = min(t_curve) if t_curve else float(f24["temperature_c"])
    t_hi = max(t_curve) if t_curve else float(f24["temperature_c"])
    uv_peak = max([float(f24["uv_index"])] + [float(x) for x in curves.get("uv_index", [])])

    temp_mae = _get_metric_mae(tournament, city_key, "temperature_c")
    aqi_mae = _get_metric_mae(tournament, city_key, "aqi")
    reliability_txt = (
        f"Typical 24h accuracy: ±{temp_mae:.1f}°C · ±{aqi_mae:.0f} AQI"
        if (temp_mae is not None and aqi_mae is not None)
        else f"Model skill +{fdata.get('mean_val_skill_pct', 0):.1f}% vs. persistence"
    )

    # 1. Atmospheric Weather Hero
    st.html(
        f"""
        <div class="aw-weather-hero" style="background:{hero_bg};">
          <div class="aw-hero-top">
            <div style="display:flex;align-items:center;gap:18px;">
              <div style="background:rgba(7,11,18,0.42);border:1px solid rgba(255,255,255,0.10);border-radius:14px;padding:12px;">
                {_svg_weather_icon(icon_kind, size="54px")}
              </div>
              <div>
                <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
                  <span style="font-size:2.05rem;font-weight:800;letter-spacing:-0.03em;line-height:1.08;">{fdata['display_name']}</span>
                  {_pill_html(f"{sev_lbl} ({adata.get('active_alert_count', 0)})", sev_clr)}
                  {_pill_html(cond_lbl, ACCENT_CYAN)}
                </div>
                <div style="font-size:0.86rem;color:{TEXT_SECONDARY};margin-top:5px;">
                  {geo.get('country', '')} · {geo.get('climate', '')} · Local Forecast Horizon: <b>{_fmt_local(fdata['target_timestamp_utc'], city_key, tz_name)}</b>
                </div>
                <div class="aw-mono" style="font-size:0.73rem;color:{TEXT_MUTED};margin-top:4px;">
                  Observed {_fmt_local(fdata['origin_timestamp_utc'], city_key, tz_name)} ({_fmt_utc(fdata['origin_timestamp_utc'], short=True)}) · {reliability_txt}
                </div>
              </div>
            </div>
            <div style="text-align:right;">
              <div style="font-size:0.72rem;color:{TEXT_MUTED};text-transform:uppercase;letter-spacing:0.08em;">24-Hour Temperature</div>
              <div class="aw-mono" style="font-size:2.8rem;font-weight:700;line-height:1.05;margin-top:2px;">{f24['temperature_c']:.1f}°C</div>
              <div class="aw-mono" style="font-size:0.78rem;color:{TEXT_SECONDARY};margin-top:4px;">
                Now {obs['temperature_c']:.1f}°C ({f24['temperature_c']-obs['temperature_c']:+.1f}°C) · 24h Range {t_lo:.0f}–{t_hi:.0f}°C
              </div>
            </div>
          </div>

          <div class="aw-hero-metrics">
            <div class="aw-hero-stat">
              <div style="font-size:0.72rem;color:{TEXT_MUTED};">24h Air Quality (US AQI)</div>
              <div style="display:flex;align-items:baseline;justify-content:space-between;margin-top:4px;">
                <span class="aw-mono" style="font-size:1.45rem;font-weight:700;color:{aqi_col};">{f24['aqi']:.0f}</span>
                <span style="font-size:0.76rem;font-weight:600;color:{aqi_col};">{aqi_cat}</span>
              </div>
              <div class="aw-mono" style="font-size:0.71rem;color:{TEXT_MUTED};margin-top:3px;">Now {obs['aqi']:.0f} · 24h Peak {aqi_peak:.0f}</div>
            </div>
            <div class="aw-hero-stat">
              <div style="font-size:0.72rem;color:{TEXT_MUTED};">Rain Chance & Rate</div>
              <div style="display:flex;align-items:baseline;justify-content:space-between;margin-top:4px;">
                <span class="aw-mono" style="font-size:1.45rem;font-weight:700;">{f24['rain_probability_pct']:.0f}%</span>
                <span class="aw-mono" style="font-size:0.76rem;color:{ACCENT_CYAN};">{f24['precipitation_mm']:.2f} mm/h</span>
              </div>
              <div class="aw-mono" style="font-size:0.71rem;color:{TEXT_MUTED};margin-top:3px;">24h Sum {sum(curves.get('precipitation_mm', [f24['precipitation_mm']])):.2f} mm</div>
            </div>
            <div class="aw-hero-stat">
              <div style="font-size:0.72rem;color:{TEXT_MUTED};">Humidity & UV Peak</div>
              <div style="display:flex;align-items:baseline;justify-content:space-between;margin-top:4px;">
                <span class="aw-mono" style="font-size:1.45rem;font-weight:700;">{f24['humidity_pct']:.0f}%</span>
                <span class="aw-mono" style="font-size:0.76rem;color:{ACCENT_AMBER};">Peak {uv_peak:.1f} UV</span>
              </div>
              <div class="aw-mono" style="font-size:0.71rem;color:{TEXT_MUTED};margin-top:3px;">Now {obs['humidity_pct']:.0f}% · +24h UV {f24['uv_index']:.1f}</div>
            </div>
            <div class="aw-hero-stat">
              <div style="font-size:0.72rem;color:{TEXT_MUTED};">Wind Speed & Direction</div>
              <div style="display:flex;align-items:baseline;justify-content:space-between;margin-top:4px;">
                <span class="aw-mono" style="font-size:1.45rem;font-weight:700;">{f24['wind_speed_kmh']:.1f} <span style="font-size:0.75rem;color:{TEXT_MUTED};">km/h</span></span>
                <span class="aw-mono" style="font-size:0.78rem;color:{ACCENT_CYAN};">{_compass_label(float(f24.get('wind_direction_deg', 0.0)))}</span>
              </div>
              <div class="aw-mono" style="font-size:0.71rem;color:{TEXT_MUTED};margin-top:3px;">Bearing {f24.get('wind_direction_deg', 0.0):.0f}° (from vector U/V)</div>
            </div>
          </div>
        </div>
        """
    )

    # 2. Scannable 24-Hour Strip (every 3 hours in local time)
    if ts_list and curves.get("temperature_c"):
        strip_cards = []
        indices = [2, 5, 8, 11, 14, 17, 20, len(ts_list) - 1]
        for idx in indices:
            if idx >= len(ts_list):
                continue
            t_iso = ts_list[idx]
            h_loc, _ = _to_local_dt(t_iso, city_key, tz_name)
            hr_num = h_loc.hour if h_loc else 12
            t_v = float(curves["temperature_c"][idx])
            a_v = float(curves.get("aqi", [f24["aqi"]] * len(ts_list))[idx])
            p_v = float(curves.get("precipitation_mm", [0.0] * len(ts_list))[idx])
            h_v = float(curves.get("humidity_pct", [50.0] * len(ts_list))[idx])
            u_v = float(curves.get("uv_index", [0.0] * len(ts_list))[idx])
            w_v = float(curves.get("wind_speed_kmh", [5.0] * len(ts_list))[idx])
            _, ic, _ = _weather_condition(t_v, a_v, p_v, 0.0, h_v, u_v, w_v, hr_num)
            _, a_clr = _aqi_category(a_v)
            is_final = idx == len(ts_list) - 1
            cls = "aw-hour-card aw-hour-card-final" if is_final else "aw-hour-card"
            time_lbl = _fmt_local_hour_short(t_iso, city_key, tz_name)
            step_lbl = "+24h" if is_final else f"+{idx + 1}h"
            strip_cards.append(
                f"""
                <div class="{cls}">
                  <div class="aw-mono" style="font-size:0.72rem;font-weight:700;color:{ACCENT_CYAN if is_final else TEXT_SECONDARY};">{time_lbl}</div>
                  <div class="aw-mono" style="font-size:0.64rem;color:{TEXT_MUTED};">{step_lbl}</div>
                  {_svg_weather_icon(ic, size="32px")}
                  <div class="aw-mono" style="font-size:1.02rem;font-weight:700;color:{TEXT_PRIMARY};">{t_v:.0f}°C</div>
                  <div class="aw-mono" style="font-size:0.68rem;padding:2px 7px;border-radius:999px;background:{a_clr}1F;color:{a_clr};white-space:nowrap;">AQI {a_v:.0f}</div>
                  <div class="aw-mono" style="font-size:0.64rem;color:{TEXT_MUTED};white-space:nowrap;">{p_v:.1f}mm · {h_v:.0f}%</div>
                </div>
                """
            )
        st.html(
            f"<div class='aw-h2' style='margin:6px 0 4px 0;'>Next 24 Hours at a Glance ({fdata['display_name']} Local Time)</div>"
            f"<div class='aw-hour-strip'>{''.join(strip_cards)}</div>"
        )

    # 3. Past 3 Days Observed -> Next 24h Forecast Continuous Timeline
    st.html("<div class='aw-h2' style='margin:6px 0 6px 0;'>Recent Trend & 24-Hour Trajectory</div>")
    tl_metric = _stable_segmented(
        "Timeline Metric",
        options=["temperature_c", "aqi", "humidity_pct", "wind_speed_kmh", "uv_index", "precipitation_mm"],
        state_key=f"wr_timeline_{city_key}",
        default_val="temperature_c",
        format_func=lambda k: METRIC_META[k][0],
    )
    tl_title, tl_sub, tl_opt = build_observed_to_forecast_option(fdata, city_key, tl_metric)
    with st.container(border=True):
        _chart_header(tl_title, tl_sub)
        st.echarts_chart(tl_opt, width="stretch", height=300, theme=None, key=f"wr_tl_chart_{city_key}_{tl_metric}")

    # 4. Weather Outlook & Health Advisory
    col_outlook, col_adv = st.columns([1.12, 1.0], gap="medium")
    with col_outlook:
        with st.container(border=True):
            trig_raw = report_city.get("report_trigger", "daily_schedule")
            trig_lbl = "Updated on Active Advisory" if trig_raw == "alert_triggered" else "Daily Weather Desk"
            st.html(
                f"""
                <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:10px;">
                  <div class="aw-h2">{fdata['display_name']} Weather Outlook</div>
                  {_pill_html(trig_lbl, ACCENT_CYAN)}
                </div>
                """
            )
            st.markdown(report_city.get("briefing_markdown", "Forecast outlook is refreshing."))
            plain_aqi = report_city.get("aqi_plain_causes")
            plain_tmp = report_city.get("temp_plain_causes")
            if plain_aqi or plain_tmp:
                st.html(
                    f"""
                    <div style="border-top:1px solid {BORDER_HAIRLINE};margin-top:12px;padding-top:10px;font-size:0.79rem;color:{TEXT_MUTED};line-height:1.55;">
                      <b style="color:{TEXT_SECONDARY};">What's driving tomorrow's forecast:</b>
                      Air quality driven by {html.escape(plain_aqi or 'local particulate trends')};
                      temperature guided by {html.escape(plain_tmp or 'the daily heating cycle')}.
                    </div>
                    """
                )

    with col_adv:
        with st.container(border=True):
            st.html(
                f"""
                <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:10px;">
                  <div class="aw-h2">Health & Safety Advisory</div>
                  {_pill_html(sev_lbl, sev_clr)}
                </div>
                """
            )
            adv_msg = adata.get("advisory_message", "Conditions are within normal safety limits.")
            intro, aud_sections = _parse_audience_sections(adv_msg)
            if aud_sections:
                if intro:
                    st.markdown(intro)
                aud_colors = {
                    "General Public": ACCENT_CYAN,
                    "Sensitive Groups": ACCENT_AMBER,
                    "Outdoor Workers": ACCENT_TERRA,
                }
                for grp in ("General Public", "Sensitive Groups", "Outdoor Workers"):
                    if grp in aud_sections:
                        c = aud_colors[grp]
                        st.html(
                            f"""
                            <div class="aw-audience-card" style="border-left:3px solid {c};">
                              <div style="font-size:0.78rem;font-weight:700;color:{c};margin-bottom:4px;">{grp}</div>
                              <div style="font-size:0.83rem;color:{TEXT_SECONDARY};line-height:1.52;">{html.escape(aud_sections[grp])}</div>
                            </div>
                            """
                        )
            else:
                st.markdown(adv_msg)

    # 5. Detailed Instruments (AQI Gauge + Wind Compass)
    c_aqi, c_wind = st.columns(2, gap="medium")
    with c_aqi:
        aqi_delta = float(f24["aqi"]) - float(obs["aqi"])
        st.html(
            f"""
            <div class="aw-panel">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
                <span class="aw-h2">Air Quality Index Gauge (+24h)</span>
                <span class="aw-chip" style="margin:0;">{html.escape(models_used.get('aqi', 'champion'))}</span>
              </div>
              {_svg_aqi_instrument(float(f24['aqi']))}
              <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px;border-top:1px solid {BORDER_HAIRLINE};padding-top:10px;margin-top:4px;">
                <div><div style="font-size:0.7rem;color:{TEXT_MUTED};">Observed Now</div><div class="aw-mono" style="font-size:0.95rem;font-weight:700;">{obs['aqi']:.0f}</div></div>
                <div style="text-align:center;"><div style="font-size:0.7rem;color:{TEXT_MUTED};">24h Change</div><div class="aw-mono" style="font-size:0.95rem;font-weight:700;color:{ACCENT_GREEN if aqi_delta <= 0 else ACCENT_TERRA};">{aqi_delta:+.0f}</div></div>
                <div style="text-align:right;"><div style="font-size:0.7rem;color:{TEXT_MUTED};">24h Peak</div><div class="aw-mono" style="font-size:0.95rem;font-weight:700;color:{aqi_col};">{aqi_peak:.0f}</div></div>
              </div>
            </div>
            """
        )
    with c_wind:
        u_val = float(f24.get("wind_u", 0.0))
        v_val = float(f24.get("wind_v", 0.0))
        st.html(
            f"""
            <div class="aw-panel">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
                <span class="aw-h2">Wind Vector Compass (+24h)</span>
                <span class="aw-chip" style="margin:0;">{html.escape(models_used.get('wind_speed_kmh', 'champion'))}</span>
              </div>
              {_svg_wind_instrument(float(f24['wind_speed_kmh']), float(f24.get('wind_direction_deg', 0.0)))}
              <div style="display:grid;grid-template-columns:repeat(2,1fr);gap:8px;border-top:1px solid {BORDER_HAIRLINE};padding-top:10px;margin-top:4px;">
                <div><div style="font-size:0.7rem;color:{TEXT_MUTED};">East-West Component (U)</div><div class="aw-mono" style="font-size:0.95rem;font-weight:700;">{u_val:+.2f} km/h</div></div>
                <div style="text-align:right;"><div style="font-size:0.7rem;color:{TEXT_MUTED};">North-South Component (V)</div><div class="aw-mono" style="font-size:0.95rem;font-weight:700;">{v_val:+.2f} km/h</div></div>
              </div>
            </div>
            """
        )

    # 6. Multi-City Comparison & Network Map
    st.html("<div class='aw-h2' style='margin:18px 0 8px 0;'>All Monitored Cities — 24-Hour Comparison</div>")
    cards_html = []
    for ck, cf in forecasts.items():
        c_obs = cf["current_observation"]
        c_f24 = cf["forecast_24h"]
        c_sev = alerts.get(ck, {}).get("max_severity", "NONE")
        sc, sl, sg = SEV_META.get(c_sev, (ACCENT_CYAN, c_sev, "transparent"))
        _, c_aqi_col = _aqi_category(float(c_f24["aqi"]))
        c_geo = CITY_GEO.get(ck, {})
        spark = _svg_sparkline(cf.get("hourly_curves", {}).get("aqi", []), c_geo.get("color", ACCENT_CYAN))
        active_border = f"2px solid {ACCENT_CYAN}" if ck == city_key else f"1px solid {BORDER_HAIRLINE}"
        cards_html.append(
            f"""
            <div class="aw-panel" style="padding:15px 17px;border:{active_border};border-top:3px solid {sc};background:radial-gradient(circle at 92% 8%, {sg}, {BG_PANEL} 62%);">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
                <span style="font-size:1.08rem;font-weight:700;">{cf['display_name']}</span>
                {_pill_html(sl, sc)}
              </div>
              <div class="aw-mono" style="font-size:0.70rem;color:{TEXT_MUTED};margin:3px 0 10px 0;">{c_geo.get('climate', '')} · {_fmt_local(cf['target_timestamp_utc'], ck, cf.get('timezone'), include_date=False)}</div>
              <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:10px;padding-bottom:10px;border-bottom:1px solid {BORDER_HAIRLINE};">
                <div><div style="font-size:0.68rem;color:{TEXT_MUTED};">24h AQI</div><div class="aw-mono" style="font-size:1.12rem;font-weight:700;color:{c_aqi_col};">{c_f24['aqi']:.0f}</div></div>
                <div><div style="font-size:0.68rem;color:{TEXT_MUTED};">Temp</div><div class="aw-mono" style="font-size:1.12rem;font-weight:700;">{c_f24['temperature_c']:.1f}°C</div></div>
                <div><div style="font-size:0.68rem;color:{TEXT_MUTED};">Rain</div><div class="aw-mono" style="font-size:1.12rem;font-weight:700;">{c_f24['rain_probability_pct']:.0f}%</div></div>
              </div>
              <div style="margin-top:8px;">
                <div style="display:flex;justify-content:space-between;font-size:0.69rem;color:{TEXT_MUTED};margin-bottom:3px;">
                  <span>24h AQI Curve</span>
                  <span class="aw-mono">{c_f24['aqi']-c_obs['aqi']:+.0f} vs now</span>
                </div>
                {spark}
              </div>
            </div>
            """
        )
    st.html(f"<div class='aw-station-strip'>{''.join(cards_html)}</div>")

    with st.expander("Interactive 3-City Monitoring Network Map"):
        st.pydeck_chart(build_station_map(forecasts, alerts), width="stretch", height=340)


# ---------------------------------------------------------------------------
# View 2: Accuracy & Forecast Ledger (Live + 7-Day Predicted vs. Actual)
# ---------------------------------------------------------------------------

def render_accuracy_and_ledger(
    city_key: str,
    fdata: dict[str, Any],
    ddata: dict[str, Any],
    tournament: dict[str, Any],
    backtest: dict[str, Any],
) -> None:
    display_name = fdata["display_name"]
    tz_name = fdata.get("timezone")
    md = ddata.get("model_drift", {})
    realized_pairs = int(md.get("realized_pairs", 0))
    min_gate = int(md.get("min_pairs_for_gate", 12))
    realized_hist = md.get("realized_history", [])
    live_metrics = md.get("metrics", {})

    city_tour = tournament.get("cities", {}).get(city_key, {})
    t_mae = _get_metric_mae(tournament, city_key, "temperature_c")
    a_mae = _get_metric_mae(tournament, city_key, "aqi")
    h_mae = _get_metric_mae(tournament, city_key, "humidity_pct")

    st.html(
        f"""
        <div class="aw-section-head">
          <div>
            <h1 class="aw-h1">{display_name} Forecast Accuracy & Verification</h1>
            <div class="aw-sub">Proof of forecast reliability: live realized predictions vs. actual weather from Hopsworks Forecast Ledger, paired with a 7-day unseen test backtest.</div>
          </div>
          {_pill_html(_plural(realized_pairs, "Mature Live Pair"), ACCENT_GREEN if realized_pairs >= min_gate else ACCENT_CYAN)}
        </div>
        <div class="aw-ribbon">
          <div class="aw-ribbon-cell">
            <div class="aw-ribbon-label">Typical Temp Error (MAE)</div>
            <div class="aw-ribbon-val" style="color:{ACCENT_CYAN};">{f'±{t_mae:.2f}°C' if t_mae is not None else 'N/A'}</div>
            <div class="aw-ribbon-sub">Average miss 24 hours ahead</div>
          </div>
          <div class="aw-ribbon-cell">
            <div class="aw-ribbon-label">Typical AQI Error (MAE)</div>
            <div class="aw-ribbon-val" style="color:{ACCENT_TERRA};">{f'±{a_mae:.1f}' if a_mae is not None else 'N/A'}</div>
            <div class="aw-ribbon-sub">US AQI points on unseen test</div>
          </div>
          <div class="aw-ribbon-cell">
            <div class="aw-ribbon-label">Typical Humidity Error</div>
            <div class="aw-ribbon-val" style="color:{ACCENT_GREEN};">{f'±{h_mae:.1f}%' if h_mae is not None else 'N/A'}</div>
            <div class="aw-ribbon-sub">Mean skill +{city_tour.get('mean_val_skill_pct', 0):.2f}% vs. 24h ago</div>
          </div>
          <div class="aw-ribbon-cell">
            <div class="aw-ribbon-label">Live Realized Ledger Pairs</div>
            <div class="aw-ribbon-val">{realized_pairs}</div>
            <div class="aw-ribbon-sub">{'Drift gate active' if realized_pairs >= min_gate else f'{realized_pairs}/{min_gate} pairs before drift gate'}</div>
          </div>
        </div>
        """
    )

    # Section 1: Live Realized Predictions vs. Actuals
    st.html("<div class='aw-h2' style='margin:6px 0 6px 0;'>1. Live Production Verification (Predicted 24h Ago vs. Actual Weather)</div>")
    if realized_hist:
        live_metric_opts = [
            m for m in ["aqi", "temperature_c", "humidity_pct", "wind_speed_kmh", "uv_index", "precipitation_mm"]
            if any(m in row for row in realized_hist)
        ]
        sel_live_m = _stable_segmented(
            "Live Ledger Metric",
            options=live_metric_opts,
            state_key=f"live_acc_metric_{city_key}",
            default_val=live_metric_opts[0],
            format_func=lambda k: METRIC_META[k][0],
        )
        lbl, unit, clr = METRIC_META[sel_live_m]
        xs = [_fmt_local_axis(r["target_timestamp_utc"], city_key, tz_name) for r in realized_hist if sel_live_m in r]
        actuals = [r[sel_live_m]["actual"] for r in realized_hist if sel_live_m in r]
        preds = [r[sel_live_m]["pred"] for r in realized_hist if sel_live_m in r]
        m_stat = live_metrics.get(sel_live_m, {})

        use_bar = len(xs) <= 2
        if use_bar:
            series_live = [
                {"name": "Actual Observed", "type": "bar", "barMaxWidth": 44, "data": actuals, "itemStyle": {"color": "#E2E8F0", "borderRadius": [5, 5, 0, 0]}, "label": {"show": True, "position": "top", "color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 11}},
                {"name": "Predicted 24h Earlier", "type": "bar", "barMaxWidth": 44, "data": preds, "itemStyle": {"color": clr, "borderRadius": [5, 5, 0, 0]}, "label": {"show": True, "position": "top", "color": clr, "fontFamily": "IBM Plex Mono", "fontSize": 11}},
            ]
        else:
            series_live = [
                {"name": "Actual Observed", "type": "line", "data": actuals, "symbolSize": 6, "lineStyle": {"width": 2.5, "color": "#F1F5F9"}, "itemStyle": {"color": "#F1F5F9"}},
                {"name": "Predicted 24h Earlier", "type": "line", "data": preds, "symbolSize": 6, "lineStyle": {"width": 2.5, "type": "dashed", "color": clr}, "itemStyle": {"color": clr}},
            ]

        live_opt = {
            "backgroundColor": BG_PANEL,
            "tooltip": {"trigger": "axis", "backgroundColor": BG_ELEVATED, "borderColor": BORDER_STRONG, "textStyle": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 11}},
            "legend": {"top": 4, "right": 12, "textStyle": {"color": TEXT_SECONDARY, "fontSize": 11.5}},
            "grid": {"left": 54, "right": 20, "top": 44, "bottom": 30},
            "xAxis": {"type": "category", "data": xs, "axisLabel": {"color": TEXT_MUTED, "fontFamily": "IBM Plex Mono", "fontSize": 10.5}},
            "yAxis": {"type": "value", "name": unit, "nameGap": 12, "nameTextStyle": {"color": TEXT_MUTED, "fontFamily": "IBM Plex Mono", "fontSize": 10.5}, "scale": not use_bar, "axisLabel": {"color": TEXT_MUTED, "fontFamily": "IBM Plex Mono", "fontSize": 10.5}, "splitLine": {"lineStyle": {"color": "rgba(255,255,255,0.06)"}}},
            "series": series_live,
        }
        with st.container(border=True):
            _chart_header(
                f"Live Realized {lbl} — Predicted vs. Actual ({_plural(len(xs), 'Mature Hour')})",
                f"Live MAE: ±{m_stat.get('live_mae', 0):.2f} {unit} · Live RMSE: {m_stat.get('live_rmse', 0):.2f} · Bias: {m_stat.get('live_bias', 0):+.2f}",
            )
            st.echarts_chart(live_opt, width="stretch", height=265, theme=None, key=f"live_pva_{city_key}_{sel_live_m}")

        rows_tbl = [
            {
                "Target Time (Local)": _fmt_local(r["target_timestamp_utc"], city_key, tz_name),
                f"Predicted ({unit})": r[sel_live_m]["pred"],
                f"Actual ({unit})": r[sel_live_m]["actual"],
                f"Error ({unit})": r[sel_live_m]["error"],
            }
            for r in reversed(realized_hist[-24:])
            if sel_live_m in r
        ]
        with st.expander(f"Inspect Recent Matured Forecast Ledger Rows ({len(rows_tbl)} shown)"):
            st.dataframe(pd.DataFrame(rows_tbl), width="stretch", hide_index=True)
    else:
        st.info(
            f"Live 24-hour predictions are logged every hour in Hopsworks `forecast_ledger`. "
            f"Currently `{realized_pairs}` matured pairs exist for {display_name}; live Predicted-vs-Actual comparisons appear here automatically as each forecast crosses its 24h target."
        )

    # Section 2: 7-Day Held-Out Predicted vs. Actual vs. Baseline Backtest
    st.html("<div class='aw-h2' style='margin:16px 0 6px 0;'>2. 7-Day Unseen Backtest (Champion Forecast vs. Actual vs. 24h Ago Baseline)</div>")
    city_bt = (backtest or {}).get("cities", {}).get(city_key, {}).get("metrics", {})
    if city_bt:
        bt_opts = [m for m in ["temperature_c", "aqi", "humidity_pct", "wind_speed_kmh", "uv_index", "precipitation_mm", "rain_probability_pct"] if m in city_bt]
        sel_bt = _stable_segmented(
            "Backtest Metric",
            options=bt_opts,
            state_key=f"bt_metric_{city_key}",
            default_val=bt_opts[0],
            format_func=lambda k: METRIC_META[k][0],
        )
        binfo = city_bt[sel_bt]
        lbl, unit, clr = METRIC_META[sel_bt]
        xs = [_fmt_local_axis(t, city_key, tz_name) for t in binfo["target_timestamps_utc"]]

        bt_opt = {
            "backgroundColor": BG_PANEL,
            "tooltip": {"trigger": "axis", "backgroundColor": BG_ELEVATED, "borderColor": BORDER_STRONG, "textStyle": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 11}},
            "legend": {"top": 4, "right": 12, "textStyle": {"color": TEXT_SECONDARY, "fontSize": 11.5}},
            "grid": {"left": 54, "right": 20, "top": 44, "bottom": 30},
            "xAxis": {
                "type": "category",
                "boundaryGap": False,
                "data": xs,
                "axisLabel": {"color": TEXT_MUTED, "fontFamily": "IBM Plex Mono", "fontSize": 10, "interval": max(1, len(xs) // 7)},
            },
            "yAxis": {
                "type": "value",
                "name": unit,
                "nameGap": 12,
                "nameTextStyle": {"color": TEXT_MUTED, "fontSize": 10.5, "fontFamily": "IBM Plex Mono"},
                "scale": True,
                "axisLabel": {"color": TEXT_MUTED, "fontFamily": "IBM Plex Mono", "fontSize": 10.5},
                "splitLine": {"lineStyle": {"color": "rgba(255,255,255,0.06)"}},
            },
            "series": [
                {"name": "Actual Observed", "type": "line", "data": binfo["actual"], "showSymbol": False, "smooth": 0.18, "lineStyle": {"width": 2.5, "color": "#F1F5F9"}, "itemStyle": {"color": "#F1F5F9"}},
                {"name": f"Champion ({binfo['champion_model']})", "type": "line", "data": binfo["predicted"], "showSymbol": False, "smooth": 0.18, "lineStyle": {"width": 2.6, "color": clr}, "itemStyle": {"color": clr}},
                {"name": "24h Persistence Baseline", "type": "line", "data": binfo["baseline"], "showSymbol": False, "smooth": 0.18, "lineStyle": {"width": 1.6, "type": "dotted", "color": "#64748B"}, "itemStyle": {"color": "#64748B"}},
            ],
        }
        with st.container(border=True):
            _chart_header(
                f"7-Day Out-of-Sample Proof — {display_name} {lbl} ({binfo['champion_model']})",
                f"Avg Error (MAE): ±{binfo['test_mae']:.2f} {unit} (vs. ±{binfo['baseline_mae']:.2f} baseline) · RMSE Skill: {binfo['skill_pct']:+.1f}%",
                sub_color=ACCENT_GREEN if binfo["skill_pct"] > 0 else TEXT_MUTED,
            )
            st.echarts_chart(bt_opt, width="stretch", height=320, theme=None, key=f"bt_chart_{city_key}_{sel_bt}")
    else:
        st.info("7-day backtest series will appear automatically as soon as the Daily Retrain workflow publishes `backtest_series.json` to `live-data`.")

    # Section 3: Plain-English Accuracy Summary Table
    if city_tour.get("metrics"):
        st.html("<div class='aw-h2' style='margin:14px 0 8px 0;'>3. Plain-English Accuracy Scorecard (Held-Out Test Set)</div>")
        rows = []
        for m_name, m_info in city_tour["metrics"].items():
            ck = m_info["champion_model"]
            tm = m_info["candidates"][ck]["test"]
            bm = m_info["candidates"]["persistence_24h"]["test"]
            unit = METRIC_META.get(m_name, (m_name, m_info.get("unit", ""), ""))[1]
            rows.append(
                {
                    "Metric": SHORT_METRIC_NAME.get(m_name, m_name),
                    "Avg Miss (MAE)": f"±{tm['mae']:.2f} {unit}",
                    "24h Ago Miss": f"±{bm['mae']:.2f} {unit}",
                    "Test RMSE": float(tm["rmse"]),
                    "Skill": float(m_info["test_rmse_skill_pct"]),
                    "Test R²": float(tm["r2"]),
                    "Champion": ck,
                }
            )
        st.dataframe(
            pd.DataFrame(rows),
            width="stretch",
            hide_index=True,
            column_config={
                "Metric": st.column_config.TextColumn("Metric", width="small"),
                "Avg Miss (MAE)": st.column_config.TextColumn("Avg Miss (MAE)", width="small"),
                "24h Ago Miss": st.column_config.TextColumn("24h Ago Miss", width="small"),
                "Test RMSE": st.column_config.NumberColumn("Test RMSE", format="%.3f", width="small"),
                "Skill": st.column_config.NumberColumn("Skill", format="%+.2f%%", width="small"),
                "Test R²": st.column_config.NumberColumn("Test R²", format="%.3f", width="small"),
                "Champion": st.column_config.TextColumn("Champion", width="small"),
            },
        )


# ---------------------------------------------------------------------------
# View 3: Agent Activity (Rubric-Matched Panel with Alerts & Failed Calls)
# ---------------------------------------------------------------------------

def render_agent_activity(latest: dict[str, Any], alerts: dict[str, Any]) -> None:
    call_logs: list[dict[str, Any]] = latest.get("agent_call_logs", [])
    failed_calls: list[dict[str, Any]] = latest.get(
        "failed_agent_calls",
        [c for c in call_logs if c.get("status") != "ok" or c.get("fallback_used")],
    )
    total_calls = len(call_logs)
    ok_calls = sum(1 for c in call_logs if c.get("status") == "ok")
    avg_lat = sum(float(c.get("latency_ms", 0.0)) for c in call_logs) / max(total_calls, 1)
    total_tok = sum(int(c.get("total_tokens", 0)) for c in call_logs)
    fail_color = ACCENT_RED if failed_calls else ACCENT_GREEN

    st.html(
        f"""
        <div class="aw-section-head">
          <div>
            <h1 class="aw-h1">Agent Activity & Failure Audit</h1>
            <div class="aw-sub">Four-node LangGraph StateGraph telemetry, active multi-city alerts, Groq latency, and failure/fallback logging persisted to Hopsworks v2.</div>
          </div>
          {_pill_html("0 Live Failures" if not failed_calls else _plural(len(failed_calls), "Failure"), fail_color)}
        </div>
        """
    )

    with st.container(border=True):
        st.html(
            f"""
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
              <div class="aw-h2">Live StateGraph Execution Flow</div>
              <span class="aw-mono" style="font-size:0.75rem;color:{TEXT_MUTED};">Run: {_fmt_utc(latest.get('run_started_utc'), short=True)}</span>
            </div>
            {_svg_agent_pipeline(call_logs, len(failed_calls), bool(latest.get('any_retrain_recommended')))}
            """
        )

    st.html(
        f"""
        <div class="aw-ribbon">
          <div class="aw-ribbon-cell">
            <div class="aw-ribbon-label">LLM Calls Logged (v2)</div>
            <div class="aw-ribbon-val">{total_calls}</div>
            <div class="aw-ribbon-sub">{ok_calls}/{total_calls} succeeded live</div>
          </div>
          <div class="aw-ribbon-cell">
            <div class="aw-ribbon-label">Failed / Fallback Calls</div>
            <div class="aw-ribbon-val" style="color:{fail_color};">{len(failed_calls)}</div>
            <div class="aw-ribbon-sub">504 timeout fallback verified in CI</div>
          </div>
          <div class="aw-ribbon-cell">
            <div class="aw-ribbon-label">Mean Groq Latency</div>
            <div class="aw-ribbon-val">{avg_lat:.0f} <span style="font-size:0.82rem;color:{TEXT_MUTED};">ms</span></div>
            <div class="aw-ribbon-sub">Primary: openai/gpt-oss-120b</div>
          </div>
          <div class="aw-ribbon-cell">
            <div class="aw-ribbon-label">Total Run Tokens</div>
            <div class="aw-ribbon-val">{total_tok:,}</div>
            <div class="aw-ribbon-sub">Persisted in agent_call_logs v2</div>
          </div>
        </div>
        """
    )

    st.html("<div class='aw-h2' style='margin:6px 0 10px 0;'>Active Hazard Alerts Across Network</div>")
    alert_cols = st.columns(len(alerts), gap="small")
    for ui_col, (ck, ad) in zip(alert_cols, alerts.items()):
        sev = ad.get("max_severity", "NONE")
        sev_col, sev_lbl, sev_glow = SEV_META.get(sev, (ACCENT_CYAN, sev, "transparent"))
        hazards_html = "".join(
            f"<div class='aw-mono' style='font-size:0.78rem;color:{TEXT_SECONDARY};margin-top:6px;'>• {html.escape(h['label'])}: <b style='color:{TEXT_PRIMARY};'>{h['peak_value']} {html.escape(h['unit'])}</b></div>"
            for h in ad.get("hazards", [])
        ) or f"<div style='font-size:0.8rem;color:{TEXT_MUTED};margin-top:6px;'>No thresholds breached over next 24h.</div>"
        with ui_col:
            st.html(
                f"""
                <div class="aw-panel" style="border-top:2px solid {sev_col};background:radial-gradient(circle at 90% 10%, {sev_glow}, {BG_PANEL} 66%);min-height:116px;padding:14px 16px;">
                  <div style="display:flex;justify-content:space-between;align-items:center;">
                    <span style="font-weight:700;font-size:1rem;">{ck.title()}</span>
                    {_pill_html(sev_lbl, sev_col)}
                  </div>
                  {hazards_html}
                </div>
                """
            )

    st.html("<div style='height:10px;'></div>")

    col_lat, col_fail = st.columns([1.2, 1.0], gap="medium")
    with col_lat:
        if call_logs:
            labels = [f"{c['agent_name'].replace('_agent', '').title()} · {c['city'].title()}" for c in call_logs]
            lat_opt = {
                "backgroundColor": BG_PANEL,
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "backgroundColor": BG_ELEVATED, "borderColor": BORDER_STRONG, "textStyle": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 11}},
                "grid": {"left": 124, "right": 26, "top": 14, "bottom": 26},
                "xAxis": {"type": "value", "axisLabel": {"color": TEXT_MUTED, "fontFamily": "IBM Plex Mono", "fontSize": 10}, "splitLine": {"lineStyle": {"color": "rgba(255,255,255,0.06)"}}},
                "yAxis": {"type": "category", "data": labels[::-1], "axisLabel": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 10.5}, "axisTick": {"show": False}},
                "series": [
                    {
                        "type": "bar",
                        "barWidth": 15,
                        "data": [
                            {
                                "value": round(float(c["latency_ms"]), 1),
                                "itemStyle": {"color": ACCENT_CYAN if "alert" in c["agent_name"] else ACCENT_TERRA, "borderRadius": [0, 4, 4, 0]},
                            }
                            for c in call_logs[::-1]
                        ],
                    }
                ],
            }
            with st.container(border=True):
                _chart_header("Groq Call Latency by Node (ms)", "Blue = Alert Agent · Terracotta = Report Agent")
                st.echarts_chart(lat_opt, width="stretch", height=215, theme=None, key="agent_lat_chart")

    with col_fail:
        with st.container(border=True):
            st.html(
                f"""
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                  <div class="aw-h2">Failed Agent Calls & Failover Log</div>
                  {_pill_html("All Calls Healthy" if not failed_calls else f"{len(failed_calls)} Failed", fail_color)}
                </div>
                """
            )
            if failed_calls:
                st.dataframe(pd.DataFrame(failed_calls), width="stretch", hide_index=True)
            else:
                st.markdown(
                    "Zero failed LLM calls in the latest hourly execution (`status=ok`, `fallback_used=False`).\n\n"
                    "**Verified Failover Chain:** `openai/gpt-oss-120b` → `openai/gpt-oss-20b` → deterministic "
                    "multi-audience safety & weather outlook templates. Continuously verified via simulated HTTP 504 "
                    "timeout injection in `tests/test_agents.py`."
                )

    if call_logs:
        st.html("<div class='aw-h2' style='margin:14px 0 8px 0;'>Complete LLM Audit Trail (agent_call_logs v2)</div>")
        log_df = pd.DataFrame(
            [
                {
                    "Agent": c["agent_name"].replace("_agent", "").title(),
                    "City": c["city"].title(),
                    "Model": c["model"],
                    "Status": c["status"].upper(),
                    "Fallback": bool(c["fallback_used"]),
                    "Latency (ms)": float(c["latency_ms"]),
                    "Tokens": int(c["total_tokens"]),
                    "Run (UTC)": _fmt_utc(c["timestamp"], short=True).replace(" UTC", "Z"),
                }
                for c in call_logs
            ]
        )
        st.dataframe(
            log_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Agent": st.column_config.TextColumn("Agent", width="small"),
                "City": st.column_config.TextColumn("City", width="small"),
                "Status": st.column_config.TextColumn("Status", width="small"),
                "Fallback": st.column_config.CheckboxColumn("Fallback", width="small"),
                "Latency (ms)": st.column_config.ProgressColumn("Latency (ms)", format="%.0f ms", min_value=0, max_value=2000),
                "Tokens": st.column_config.NumberColumn("Tokens", format="%d", width="small"),
                "Run (UTC)": st.column_config.TextColumn("Run (UTC)", width="small"),
            },
        )
        sel_call = st.selectbox(
            "Inspect Logged Prompt & Response",
            options=call_logs,
            format_func=lambda r: f"{r['agent_name']} · {r['city'].title()} · {r['status']} ({r['latency_ms']} ms)",
        )
        c_p, c_r = st.columns(2, gap="medium")
        with c_p:
            with st.container(border=True):
                st.html(
                    f"<div class='aw-h2' style='margin-bottom:8px;'>Prompt Preview ({sel_call.get('prompt_chars', 0)} chars)</div>"
                    f"<div class='aw-codebox'>{html.escape(sel_call.get('prompt_preview', 'Not captured'))}</div>"
                )
        with c_r:
            with st.container(border=True):
                st.html(
                    f"<div class='aw-h2' style='margin-bottom:8px;'>Response Preview ({sel_call.get('total_tokens', 0)} tokens)</div>"
                    f"<div class='aw-codebox'>{html.escape(sel_call.get('response_preview', ''))}</div>"
                )


# ---------------------------------------------------------------------------
# View 4: Models & Explainability (5-Family Tournament + Live-Synced SHAP/LIME)
# ---------------------------------------------------------------------------

def render_models_and_explainability(
    city_key: str,
    display_name: str,
    tournament: dict[str, Any],
    explains: list[dict[str, Any]],
) -> None:
    net = _compute_network_stats(tournament)
    city_tour = tournament.get("cities", {}).get(city_key, {})

    st.html(
        f"""
        <div class="aw-section-head">
          <div>
            <h1 class="aw-h1">{display_name} Models & Explainability</h1>
            <div class="aw-sub">Five-family chronological tournament (SARIMAX, Ridge, Random Forest, LightGBM, PyTorch LSTM) paired with SHAP & LIME feature attribution.</div>
          </div>
          <div class="aw-mono" style="font-size:0.78rem;color:{TEXT_MUTED};white-space:nowrap;">{net['total_rows']:,} network rows · {net['feature_count']} features</div>
        </div>
        """
    )

    sub_view = _stable_segmented(
        "Model Section",
        options=["SHAP & LIME Explainability", "5-Family Model Tournament"],
        state_key="models_subview",
        default_val="SHAP & LIME Explainability",
    )

    if sub_view == "SHAP & LIME Explainability":
        city_explains = [r for r in explains if r.get("city") == city_key]
        if not city_explains:
            st.info("No SHAP/LIME explainability records available for this city.")
            return

        metric_opts = [r["metric"] for r in city_explains]
        exp_metric = _stable_segmented(
            "Explainability Metric",
            options=metric_opts,
            state_key=f"explain_metric_{city_key}",
            default_val=metric_opts[0],
            format_func=lambda m: METRIC_META.get(m, (m, "", ""))[0],
        )

        rec = next(r for r in city_explains if r["metric"] == exp_metric)
        tour_champ = city_tour.get("metrics", {}).get(exp_metric, {}).get("champion_model", "")
        model_lbl = rec.get("explained_model") or rec.get("champion_model") or tour_champ or "champion"
        shap_drivers = rec.get("shap_latest_drivers", [])
        lime_rules = rec.get("lime_latest_rules", [])

        col_shap, col_lime = st.columns(2, gap="medium")
        with col_shap:
            if shap_drivers:
                sdf = pd.DataFrame(shap_drivers).iloc[::-1]
                shap_opt = {
                    "backgroundColor": BG_PANEL,
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "backgroundColor": BG_ELEVATED, "borderColor": BORDER_STRONG, "textStyle": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 11}},
                    "grid": {"left": 148, "right": 20, "top": 12, "bottom": 26},
                    "xAxis": {"type": "value", "axisLabel": {"color": TEXT_MUTED, "fontFamily": "IBM Plex Mono", "fontSize": 10}, "splitLine": {"lineStyle": {"color": "rgba(255,255,255,0.06)"}}},
                    "yAxis": {"type": "category", "data": [_human_feature(f) for f in sdf["feature"].tolist()], "axisLabel": {"color": TEXT_PRIMARY, "fontSize": 11}, "axisTick": {"show": False}},
                    "series": [{"type": "bar", "barWidth": 15, "data": [{"value": round(float(v), 4), "itemStyle": {"color": ACCENT_TERRA if v >= 0 else ACCENT_CYAN, "borderRadius": [0, 4, 4, 0] if v >= 0 else [4, 0, 0, 4]}} for v in sdf["shap_value"].tolist()]}],
                }
                with st.container(border=True):
                    _chart_header(f"Local SHAP Attribution ({model_lbl})", "Terracotta raises forecast · Cyan lowers forecast")
                    st.echarts_chart(shap_opt, width="stretch", height=290, theme=None, key=f"shap_{city_key}_{exp_metric}")

        with col_lime:
            if lime_rules:
                ldf = pd.DataFrame(lime_rules).iloc[::-1]
                short_rules = [r if len(r) <= 26 else (r[:25] + "…") for r in (_human_rule(x) for x in ldf["rule"].tolist())]
                lime_opt = {
                    "backgroundColor": BG_PANEL,
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "backgroundColor": BG_ELEVATED, "borderColor": BORDER_STRONG, "textStyle": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 11}},
                    "grid": {"left": 182, "right": 20, "top": 12, "bottom": 26},
                    "xAxis": {"type": "value", "axisLabel": {"color": TEXT_MUTED, "fontFamily": "IBM Plex Mono", "fontSize": 10}, "splitLine": {"lineStyle": {"color": "rgba(255,255,255,0.06)"}}},
                    "yAxis": {"type": "category", "data": short_rules, "axisLabel": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 10.5}, "axisTick": {"show": False}},
                    "series": [{"type": "bar", "barWidth": 15, "data": [{"value": round(float(v), 4), "itemStyle": {"color": ACCENT_AMBER if v >= 0 else ACCENT_GREEN, "borderRadius": [0, 4, 4, 0] if v >= 0 else [4, 0, 0, 4]}} for v in ldf["weight"].tolist()]}],
                }
                with st.container(border=True):
                    _chart_header("Local LIME Surrogate Rules", "Perturbation-fitted local linear feature weights")
                    st.echarts_chart(lime_opt, width="stretch", height=290, theme=None, key=f"lime_{city_key}_{exp_metric}")

        t1, t2 = st.columns(2, gap="medium")
        with t1:
            if shap_drivers:
                st.html("<div class='aw-h2' style='margin:8px 0 6px 0;'>SHAP Feature Contributions</div>")
                st.dataframe(
                    pd.DataFrame([{"Feature": _human_feature(d["feature"]), "SHAP": float(d["shap_value"]), "Value": float(d["feature_value"]), "Dir": "↑" if float(d["shap_value"]) >= 0 else "↓"} for d in shap_drivers]),
                    width="stretch",
                    hide_index=True,
                    column_config={"SHAP": st.column_config.NumberColumn("SHAP", format="%+.3f", width="small"), "Value": st.column_config.NumberColumn("Value", format="%.2f", width="small"), "Dir": st.column_config.TextColumn("Dir", width="small")},
                )
        with t2:
            if lime_rules:
                st.html("<div class='aw-h2' style='margin:8px 0 6px 0;'>Full LIME Decision Rules</div>")
                st.dataframe(
                    pd.DataFrame([{"Decision Rule": _human_rule(r["rule"]), "Weight": float(r["weight"])} for r in lime_rules]),
                    width="stretch",
                    hide_index=True,
                    column_config={"Weight": st.column_config.NumberColumn("Weight", format="%+.4f", width="small")},
                )

        if rec.get("chart_file"):
            png_bytes, png_src = load_artifact_bytes(
                f"explainability/{rec['chart_file']}",
                EXPLAIN_DIR / rec["chart_file"],
            )
            if png_bytes:
                with st.expander(f"Global Mean |SHAP| + Local Attribution Report Plate (Source: {png_src})"):
                    st.image(png_bytes, width="stretch")
        return

    # Sub-view 2: 5-Family Model Tournament
    if not city_tour:
        st.info("No tournament benchmark summary found for this city.")
        return

    splits = city_tour["split_sizes"]
    st.html(
        f"""
        <div class="aw-ribbon">
          <div class="aw-ribbon-cell">
            <div class="aw-ribbon-label">Mean Validation Skill</div>
            <div class="aw-ribbon-val" style="color:{ACCENT_GREEN};">+{city_tour.get('mean_val_skill_pct', 0):.2f}%</div>
            <div class="aw-ribbon-sub">Network: {net['val_beats']}/{net['total_targets']} val · {net['test_beats']}/{net['total_targets']} test beat baseline</div>
          </div>
          <div class="aw-ribbon-cell">
            <div class="aw-ribbon-label">Wind Direction MAE</div>
            <div class="aw-ribbon-val">{city_tour.get('wind_direction_circular_mae_deg', 0):.1f}°</div>
            <div class="aw-ribbon-sub">Circular U/V reconstruction</div>
          </div>
          <div class="aw-ribbon-cell">
            <div class="aw-ribbon-label">Feature Space</div>
            <div class="aw-ribbon-val">{city_tour.get('feature_count', 0)}</div>
            <div class="aw-ribbon-sub">Counterfactual leakage verified</div>
          </div>
          <div class="aw-ribbon-cell">
            <div class="aw-ribbon-label">Chronological Split</div>
            <div class="aw-ribbon-val">{splits['train']:,}</div>
            <div class="aw-ribbon-sub">Val {splits['val']:,} · Test {splits['test']:,}</div>
          </div>
        </div>
        """
    )

    champ_rows = []
    fam_counts: dict[str, int] = {}
    for m_name, m_info in city_tour.get("metrics", {}).items():
        ck = m_info["champion_model"]
        fam_lbl = FAMILY_LABELS.get(m_info["champion_family"], m_info["champion_family"])
        fam_counts[fam_lbl] = fam_counts.get(fam_lbl, 0) + 1
        t_m = m_info["candidates"][ck]["test"]
        b_m = m_info["candidates"]["persistence_24h"]["test"]
        champ_rows.append(
            {
                "Metric": SHORT_METRIC_NAME.get(m_name, m_name),
                "Champion": ck,
                "Family": fam_lbl,
                "Test RMSE": float(t_m["rmse"]),
                "Baseline RMSE": float(b_m["rmse"]),
                "Skill (%)": float(m_info["test_rmse_skill_pct"]),
                "Test MAE": float(t_m["mae"]),
                "Test R²": float(t_m["r2"]),
            }
        )
    champ_df = pd.DataFrame(champ_rows)

    col_skill, col_donut = st.columns([1.5, 1.0], gap="medium")
    with col_skill:
        sorted_skill = champ_df.sort_values("Skill (%)")
        skill_opt = {
            "backgroundColor": BG_PANEL,
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "backgroundColor": BG_ELEVATED, "borderColor": BORDER_STRONG, "textStyle": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 11}},
            "grid": {"left": 108, "right": 26, "top": 12, "bottom": 26},
            "xAxis": {"type": "value", "axisLabel": {"color": TEXT_MUTED, "fontSize": 10, "fontFamily": "IBM Plex Mono", "formatter": "{value}%"}, "splitLine": {"lineStyle": {"color": "rgba(255,255,255,0.06)"}}},
            "yAxis": {"type": "category", "data": sorted_skill["Metric"].tolist(), "axisLabel": {"color": TEXT_PRIMARY, "fontSize": 11}, "axisLine": {"show": False}, "axisTick": {"show": False}},
            "series": [{"type": "bar", "barWidth": 15, "data": [{"value": round(float(v), 2), "itemStyle": {"color": ACCENT_GREEN if v >= 0 else ACCENT_RED, "borderRadius": [0, 4, 4, 0] if v >= 0 else [4, 0, 0, 4]}} for v in sorted_skill["Skill (%)"].tolist()]}],
        }
        with st.container(border=True):
            _chart_header("Test RMSE Skill Over 24h Persistence (%)", "Higher is better — positive beats naive 24h-ago forecast")
            st.echarts_chart(skill_opt, width="stretch", height=280, theme=None, key=f"skill_{city_key}")

    with col_donut:
        total_targets = sum(fam_counts.values())
        donut_opt = {
            "backgroundColor": BG_PANEL,
            "title": {
                "text": str(total_targets),
                "subtext": "Targets",
                "left": "center",
                "top": "34%",
                "itemGap": 2,
                "textStyle": {"color": TEXT_PRIMARY, "fontSize": 24, "fontWeight": 700, "fontFamily": "IBM Plex Mono"},
                "subtextStyle": {"color": TEXT_MUTED, "fontSize": 11},
            },
            "tooltip": {"trigger": "item", "formatter": "{b}: {c} ({d}%)", "backgroundColor": BG_ELEVATED, "borderColor": BORDER_STRONG, "textStyle": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 11}},
            "legend": {"bottom": 4, "left": "center", "itemWidth": 12, "itemHeight": 8, "textStyle": {"color": TEXT_SECONDARY, "fontSize": 10.5}},
            "color": [ACCENT_CYAN, ACCENT_TERRA, ACCENT_GREEN, ACCENT_AMBER, ACCENT_BLUE],
            "series": [
                {
                    "name": "Champions",
                    "type": "pie",
                    "radius": ["46%", "72%"],
                    "center": ["50%", "42%"],
                    "itemStyle": {"borderRadius": 5, "borderColor": BG_PANEL, "borderWidth": 2.5},
                    "label": {"show": True, "position": "inside", "formatter": "{c}", "color": "#070B12", "fontWeight": 700, "fontSize": 12, "fontFamily": "IBM Plex Mono"},
                    "labelLine": {"show": False},
                    "data": [{"name": k, "value": v} for k, v in fam_counts.items()],
                }
            ],
        }
        with st.container(border=True):
            _chart_header("Champion Wins by Family", "Promoted strictly by lowest validation RMSE")
            st.echarts_chart(donut_opt, width="stretch", height=280, theme=None, key=f"donut_{city_key}")

    st.html("<div class='aw-h2' style='margin:10px 0 8px 0;'>Head-to-Head Family Comparison</div>")
    metric_keys = list(city_tour.get("metrics", {}).keys())
    sel_metric = _stable_segmented(
        "Comparison Metric",
        options=metric_keys,
        state_key=f"tour_metric_{city_key}",
        default_val="aqi" if "aqi" in metric_keys else metric_keys[0],
        format_func=lambda m: METRIC_META.get(m, (m, "", ""))[0],
    )
    cands = city_tour["metrics"][sel_metric]["candidates"]
    cand_df = pd.DataFrame(
        [
            {"Model": k, "Family": FAMILY_LABELS.get(v["family"], v["family"]), "Val RMSE": float(v["val"]["rmse"]), "Test RMSE": float(v["test"]["rmse"]), "Test MAE": float(v["test"]["mae"]), "Test R²": float(v["test"]["r2"])}
            for k, v in cands.items()
        ]
    ).sort_values("Val RMSE")

    unit_lbl = city_tour["metrics"][sel_metric]["unit"]
    cmp_opt = {
        "backgroundColor": BG_PANEL,
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "backgroundColor": BG_ELEVATED, "borderColor": BORDER_STRONG, "textStyle": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 12}},
        "legend": {"top": 4, "right": 14, "textStyle": {"color": TEXT_PRIMARY}},
        "grid": {"left": 56, "right": 20, "top": 40, "bottom": 30},
        "xAxis": {"type": "category", "data": cand_df["Model"].tolist(), "axisLabel": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 11, "interval": 0}},
        "yAxis": {"type": "value", "axisLabel": {"color": TEXT_MUTED, "fontFamily": "IBM Plex Mono", "fontSize": 11}, "splitLine": {"lineStyle": {"color": "rgba(255,255,255,0.06)"}}},
        "series": [
            {"name": "Validation RMSE", "type": "bar", "barMaxWidth": 34, "itemStyle": {"color": ACCENT_CYAN, "borderRadius": [4, 4, 0, 0]}, "data": cand_df["Val RMSE"].tolist()},
            {"name": "Test RMSE", "type": "bar", "barMaxWidth": 34, "itemStyle": {"color": ACCENT_TERRA, "borderRadius": [4, 4, 0, 0]}, "data": cand_df["Test RMSE"].tolist()},
        ],
    }
    with st.container(border=True):
        _chart_header(f"{METRIC_META.get(sel_metric, (sel_metric, '', ''))[0]} RMSE ({unit_lbl})", "Lower is better — sorted by Validation RMSE")
        st.echarts_chart(cmp_opt, width="stretch", height=275, theme=None, key=f"cmp_{city_key}_{sel_metric}")

    st.dataframe(
        cand_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Val RMSE": st.column_config.NumberColumn("Val RMSE", format="%.4f", width="small"),
            "Test RMSE": st.column_config.NumberColumn("Test RMSE", format="%.4f", width="small"),
            "Test MAE": st.column_config.NumberColumn("Test MAE", format="%.4f", width="small"),
            "Test R²": st.column_config.NumberColumn("Test R²", format="%.4f", width="small"),
        },
    )


# ---------------------------------------------------------------------------
# View 5: Drift & EDA (Zero Overlap Charts + Full-Width Diagnostics Table)
# ---------------------------------------------------------------------------

def render_drift_and_eda(
    city_key: str,
    display_name: str,
    ddata: dict[str, Any],
    all_drift_events: list[dict[str, Any]],
    eda_summary: dict[str, Any],
    tournament: dict[str, Any],
) -> None:
    dd = ddata.get("data_drift", {})
    md = ddata.get("model_drift", {})
    dd_col, dd_lbl = DRIFT_META.get(dd.get("status", ""), (TEXT_MUTED, dd.get("status", "Unknown")))
    md_col, md_lbl = DRIFT_META.get(md.get("status", ""), (TEXT_MUTED, md.get("status", "Unknown")))
    retrain = bool(ddata.get("retrain_recommended", False))

    psi_warn = float(dd.get("psi_warning_threshold", 0.25))
    psi_crit = float(dd.get("psi_critical_threshold", 0.50))
    n_pairs = int(md.get("realized_pairs", 0))

    st.html(
        f"""
        <div class="aw-section-head">
          <div>
            <h1 class="aw-h1">{display_name} Drift Monitor & EDA Archive</h1>
            <div class="aw-sub">Seasonally matched DOY ±30d baseline ({dd.get('reference_rows', 0):,} historical hours) — 5-bin Laplace PSI, KS tests, rolling realized error, and 2-year EDA.</div>
          </div>
          {_pill_html(f"{display_name} Gate: {'Dispatch' if retrain else 'Hold'}", ACCENT_AMBER if retrain else ACCENT_GREEN)}
        </div>
        <div class="aw-ribbon">
          <div class="aw-ribbon-cell">
            <div class="aw-ribbon-label">Data Drift Status</div>
            <div class="aw-ribbon-val" style="color:{dd_col};">{dd_lbl}</div>
            <div class="aw-ribbon-sub">5-bin quintile PSI + KS</div>
          </div>
          <div class="aw-ribbon-cell">
            <div class="aw-ribbon-label">Peak Seasonal PSI</div>
            <div class="aw-ribbon-val">{dd.get('max_psi', 0.0):.4f}</div>
            <div class="aw-ribbon-sub">Warn ≥ {psi_warn:.2f} · Crit ≥ {psi_crit:.2f}</div>
          </div>
          <div class="aw-ribbon-cell">
            <div class="aw-ribbon-label">Model Drift Status</div>
            <div class="aw-ribbon-val" style="color:{md_col};">{md_lbl}</div>
            <div class="aw-ribbon-sub">{_plural(n_pairs, 'mature 24h pair')}</div>
          </div>
          <div class="aw-ribbon-cell">
            <div class="aw-ribbon-label">Retrain Cooldown</div>
            <div class="aw-ribbon-val">20h Gate</div>
            <div class="aw-ribbon-sub">GitHub Actions dispatch guard</div>
          </div>
        </div>
        """
    )

    checks = dd.get("feature_checks", {})
    if checks:
        # Row 1: Seasonal PSI Bar Chart | Training vs. Live Quintile Distribution Overlay
        col_psi, col_dist = st.columns([0.96, 1.04], gap="medium")
        with col_psi:
            sorted_items = sorted(checks.items(), key=lambda kv: float(kv[1]["psi"]))
            labels = [_human_feature(k) for k, _ in sorted_items]
            vals = [round(float(v["psi"]), 4) for _, v in sorted_items]
            psi_opt = {
                "backgroundColor": BG_PANEL,
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "backgroundColor": BG_ELEVATED, "borderColor": BORDER_STRONG, "textStyle": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 11}},
                "grid": {"left": 116, "right": 24, "top": 28, "bottom": 26},
                "xAxis": {"type": "value", "splitNumber": 3, "axisLabel": {"color": TEXT_MUTED, "fontFamily": "IBM Plex Mono", "fontSize": 10.5}, "splitLine": {"lineStyle": {"color": "rgba(255,255,255,0.06)"}}},
                "yAxis": {"type": "category", "data": labels, "axisLabel": {"color": TEXT_PRIMARY, "fontSize": 11.5}, "axisTick": {"show": False}},
                "series": [
                    {
                        "name": "PSI",
                        "type": "bar",
                        "barWidth": 18,
                        "data": [{"value": v, "itemStyle": {"color": ACCENT_RED if v >= psi_crit else (ACCENT_AMBER if v >= psi_warn else ACCENT_GREEN), "borderRadius": [0, 4, 4, 0]}} for v in vals],
                        "markLine": {
                            "silent": True,
                            "symbol": "none",
                            "lineStyle": {"type": "dashed", "width": 1.3},
                            "data": [
                                {"xAxis": psi_warn, "name": "Warn", "lineStyle": {"color": ACCENT_AMBER}, "label": {"color": ACCENT_AMBER, "fontSize": 10, "fontFamily": "IBM Plex Mono", "formatter": f"{psi_warn:.2f}"}},
                                {"xAxis": psi_crit, "name": "Crit", "lineStyle": {"color": ACCENT_RED}, "label": {"color": ACCENT_RED, "fontSize": 10, "fontFamily": "IBM Plex Mono", "formatter": f"{psi_crit:.2f}"}},
                            ],
                        },
                    }
                ],
            }
            with st.container(border=True):
                _chart_header(f"Seasonal PSI by Feature ({display_name})", f"Dashed thresholds: {psi_warn:.2f} Warning · {psi_crit:.2f} Critical")
                st.echarts_chart(psi_opt, width="stretch", height=255, theme=None, key=f"psi_{city_key}")

        with col_dist:
            dist_feats = [k for k, v in checks.items() if v.get("distribution_overlay")]
            with st.container(border=True):
                if dist_feats:
                    sel_df = _stable_segmented(
                        "Distribution Feature",
                        options=dist_feats,
                        state_key=f"drift_dist_feat_{city_key}",
                        default_val=dist_feats[0],
                        format_func=_human_feature,
                    )
                    ov = checks[sel_df]["distribution_overlay"]
                    _chart_header(
                        f"Training vs. Live Distribution — {_human_feature(sel_df)}",
                        "Seasonal reference quintiles (20% each) vs. trailing 7d live share (%)",
                    )
                    dist_opt = {
                        "backgroundColor": BG_PANEL,
                        "tooltip": {"trigger": "axis", "backgroundColor": BG_ELEVATED, "borderColor": BORDER_STRONG, "textStyle": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 11}},
                        "legend": {"top": 2, "right": 10, "textStyle": {"color": TEXT_SECONDARY, "fontSize": 11}},
                        "grid": {"left": 44, "right": 16, "top": 34, "bottom": 28},
                        "xAxis": {"type": "category", "data": ov["bin_labels"], "axisLabel": {"color": TEXT_MUTED, "fontFamily": "IBM Plex Mono", "fontSize": 9.5}},
                        "yAxis": {"type": "value", "axisLabel": {"color": TEXT_MUTED, "fontFamily": "IBM Plex Mono", "fontSize": 10, "formatter": "{value}%"}, "splitLine": {"lineStyle": {"color": "rgba(255,255,255,0.06)"}}},
                        "series": [
                            {"name": "Seasonal Ref", "type": "bar", "barMaxWidth": 26, "itemStyle": {"color": "rgba(148,163,184,0.45)", "borderRadius": [4, 4, 0, 0]}, "data": ov["ref_pct"]},
                            {"name": "Live 7d", "type": "line", "smooth": 0.25, "symbolSize": 7, "lineStyle": {"width": 2.6, "type": "dashed", "color": ACCENT_CYAN}, "itemStyle": {"color": ACCENT_CYAN}, "data": ov["recent_pct"]},
                        ],
                    }
                    st.echarts_chart(dist_opt, width="stretch", height=215, theme=None, key=f"dist_ov_{city_key}_{sel_df}")
                else:
                    _chart_header("Training vs. Live Distribution", "Awaiting next hourly snapshot with 5-bin overlays.")

        # Row 2: Full-Width Covariate Shift Diagnostics Table
        st.html("<div class='aw-h2' style='margin:14px 0 8px 0;'>Covariate Shift Diagnostics (7-Day Live vs. Seasonal Reference)</div>")
        chk_df = pd.DataFrame(
            [
                {
                    "Feature": _human_feature(k),
                    "PSI Score": float(v["psi"]),
                    "KS Statistic": float(v["ks_stat"]),
                    "KS p-value": float(v["ks_pvalue"]),
                    "Seasonal Mean": float(v["ref_mean"]),
                    "7-Day Live Mean": float(v["recent_mean"]),
                    "Status": "Drifted" if v["drifted"] else "Healthy",
                }
                for k, v in checks.items()
            ]
        )
        st.dataframe(
            chk_df,
            width="stretch",
            hide_index=True,
            column_config={
                "PSI Score": st.column_config.ProgressColumn("PSI Score", format="%.3f", min_value=0.0, max_value=1.5),
                "KS Statistic": st.column_config.NumberColumn("KS Statistic", format="%.3f", width="small"),
                "KS p-value": st.column_config.NumberColumn("KS p-value", format="%.4f", width="small"),
                "Seasonal Mean": st.column_config.NumberColumn("Seasonal Mean", format="%.2f", width="small"),
                "7-Day Live Mean": st.column_config.NumberColumn("7-Day Live Mean", format="%.2f", width="small"),
                "Status": st.column_config.TextColumn("Status", width="small"),
            },
        )

        # Row 3: Model Drift Rolling Live RMSE (Full-Width Clean Card with Gate Headroom)
        rolling_err = md.get("rolling_error", [])
        st.html("<div class='aw-h2' style='margin:14px 0 8px 0;'>Model Drift — Rolling Live Forecast Error vs. Retrain Gate</div>")
        if rolling_err:
            sel_rm = _stable_segmented(
                "Rolling Error Metric",
                options=["aqi", "temperature_c", "humidity_pct"],
                state_key=f"drift_roll_m_{city_key}",
                default_val="aqi",
                format_func=lambda k: SHORT_METRIC_NAME[k],
            )
            rk = f"{sel_rm}_rmse"
            r_xs = [_fmt_local_axis(r["target_timestamp_utc"], city_key) for r in rolling_err if rk in r]
            r_ys = [r[rk] for r in rolling_err if rk in r]
            ref_val_rmse = md.get("metrics", {}).get(sel_rm, {}).get("ref_val_rmse")
            thresh_val = round(float(ref_val_rmse) * 1.35, 2) if ref_val_rmse else None

            roll_series: dict[str, Any] = {
                "name": "Rolling Live RMSE",
                "type": "line",
                "data": r_ys,
                "smooth": 0.2,
                "symbolSize": 8,
                "lineStyle": {"width": 2.6, "color": ACCENT_TERRA},
                "itemStyle": {"color": ACCENT_TERRA},
            }
            if thresh_val is not None:
                roll_series["markLine"] = {
                    "silent": True,
                    "symbol": "none",
                    "lineStyle": {"type": "dashed", "color": ACCENT_RED, "width": 1.6},
                    "label": {
                        "position": "insideEndTop",
                        "color": ACCENT_RED,
                        "fontFamily": "IBM Plex Mono",
                        "fontSize": 10.5,
                        "formatter": f"Retrain Gate ({thresh_val})",
                    },
                    "data": [{"yAxis": thresh_val}],
                }
            y_candidates = [float(v) for v in r_ys]
            if thresh_val is not None:
                y_candidates.append(float(thresh_val))
            y_hi = max(y_candidates) if y_candidates else 1.0
            roll_opt = {
                "backgroundColor": BG_PANEL,
                "tooltip": {"trigger": "axis", "backgroundColor": BG_ELEVATED, "borderColor": BORDER_STRONG, "textStyle": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 11}},
                "grid": {"left": 52, "right": 24, "top": 24, "bottom": 30},
                "xAxis": {"type": "category", "data": r_xs, "axisLabel": {"color": TEXT_MUTED, "fontFamily": "IBM Plex Mono", "fontSize": 10.5}},
                "yAxis": {
                    "type": "value",
                    "min": 0,
                    "max": round(y_hi * 1.18, 2) if y_hi > 0 else 1.0,
                    "axisLabel": {"color": TEXT_MUTED, "fontFamily": "IBM Plex Mono", "fontSize": 10.5},
                    "splitLine": {"lineStyle": {"color": "rgba(255,255,255,0.06)"}},
                },
                "series": [roll_series],
            }
            with st.container(border=True):
                _chart_header(
                    f"Rolling Live RMSE — {display_name} {SHORT_METRIC_NAME[sel_rm]} ({_plural(n_pairs, 'Mature Pair')})",
                    f"Dashed line = 1.35× validation RMSE ({thresh_val or 'N/A'}) · Gate activates once 12+ mature pairs accumulate",
                )
                st.echarts_chart(roll_opt, width="stretch", height=240, theme=None, key=f"roll_err_{city_key}_{sel_rm}")
        else:
            st.info("Rolling realized RMSE vs. the 1.35× validation degradation gate will plot here automatically as hourly forecasts mature past 24 hours.")

    if all_drift_events:
        st.html("<div class='aw-h2' style='margin:14px 0 8px 0;'>Granular Drift Event Log (Hopsworks drift_logs v2)</div>")
        scope = _stable_segmented("Event Scope", options=["Selected City", "All Cities"], state_key="drift_event_scope", default_val="Selected City")
        filtered = [e for e in all_drift_events if scope == "All Cities" or e.get("city") == city_key]
        ev_df = pd.DataFrame(
            [
                {
                    "City": e.get("city", "").title(),
                    "Metric": _human_feature(e.get("metric", "")),
                    "Drift Type": "Data (PSI)" if "data" in e.get("drift_type", "") else "Model (RMSE)",
                    "Score": float(e.get("score", 0.0)),
                    "Threshold": float(e.get("threshold", 0.0)),
                    "Status": DRIFT_META.get(e.get("status", ""), (TEXT_MUTED, e.get("status", "")))[1],
                    "Action Taken": ACTION_LABELS.get(e.get("action_taken", ""), e.get("action_taken", "")),
                }
                for e in filtered
            ]
        )
        st.dataframe(
            ev_df,
            width="stretch",
            hide_index=True,
            column_config={
                "City": st.column_config.TextColumn("City", width="small"),
                "Metric": st.column_config.TextColumn("Metric", width="small"),
                "Drift Type": st.column_config.TextColumn("Drift Type", width="small"),
                "Score": st.column_config.NumberColumn("Score", format="%.4f", width="small"),
                "Threshold": st.column_config.NumberColumn("Threshold", format="%.2f", width="small"),
                "Status": st.column_config.TextColumn("Status", width="small"),
            },
        )

    st.divider()
    st.html("<div class='aw-h2' style='margin-bottom:6px;'>Two-Year Exploratory Data Analysis & Imputation Peak Audit</div>")
    if eda_summary.get("hardest_metric_analysis"):
        acf_map = eda_summary["hardest_metric_analysis"].get("mean_acf_24h_by_metric", {})
        chips = "".join(f"<span class='aw-chip'>{_human_feature(k)}: {v:.3f}</span>" for k, v in acf_map.items())
        st.html(f"<div style='margin-bottom:10px;font-size:0.8rem;color:{TEXT_MUTED};'>24h Predictability Ranking (Mean ACF 24h): {chips}</div>")

    plate_titles = [p[0] for p in EDA_PLATES]
    chosen_plate = _stable_segmented("EDA Plate", options=plate_titles, state_key="eda_plate_choice", default_val=plate_titles[0])
    _, fname, desc = next(p for p in EDA_PLATES if p[0] == chosen_plate)
    fpath = EDA_DIR / fname
    with st.container(border=True):
        st.caption(desc)
        if fpath.exists():
            st.image(str(fpath), width="stretch")
        else:
            st.warning(f"EDA figure not found: `{fname}`")


# ---------------------------------------------------------------------------
# Compact Sidebar
# ---------------------------------------------------------------------------

def render_sidebar(
    city_keys: list[str],
    forecasts: dict[str, Any],
    alerts: dict[str, Any],
    latest: dict[str, Any],
    data_src: str,
) -> str:
    with st.sidebar:
        src_label = "Live Branch" if data_src == "live-data" else "Local Snapshot"
        src_color = ACCENT_GREEN if data_src == "live-data" else ACCENT_CYAN

        st.html(
            f"""
            <div class="aw-sb-head">
              <div style="display:flex;align-items:center;gap:9px;">
                {_svg_brand_mark()}
                <span style="font-size:1.22rem;font-weight:800;letter-spacing:-0.03em;color:{TEXT_PRIMARY};">AgentWeather</span>
              </div>
              <div class="aw-mono" style="display:flex;align-items:center;gap:6px;margin-top:6px;font-size:0.69rem;color:{TEXT_MUTED};">
                <span class="aw-dot" style="background:{src_color};"></span>
                <span style="color:{TEXT_SECONDARY};">{src_label}</span>
                <span>·</span>
                <span>{_fmt_utc(latest.get('run_started_utc'), short=True).replace(' UTC', 'Z')}</span>
              </div>
            </div>
            <div class="aw-sb-label">Select City</div>
            """
        )

        city_key = _stable_segmented(
            "Focus Station",
            options=city_keys,
            state_key="sidebar_active_city",
            default_val="lahore" if "lahore" in city_keys else city_keys[0],
            format_func=lambda k: forecasts[k]["display_name"],
            width="stretch",
        )

        rows_html = []
        for ck in city_keys:
            fdata = forecasts[ck]
            f24 = fdata["forecast_24h"]
            obs = fdata["current_observation"]
            sev = alerts.get(ck, {}).get("max_severity", "NONE")
            sc, sl, _ = SEV_META.get(sev, (TEXT_MUTED, sev, "transparent"))
            _, aqi_col = _aqi_category(float(f24["aqi"]))
            delta_aqi = f24["aqi"] - obs["aqi"]
            is_active = ck == city_key

            bg = "rgba(56, 189, 248, 0.10)" if is_active else "transparent"
            left_bar = f"3px solid {ACCENT_CYAN}" if is_active else f"3px solid {sc}88"
            rows_html.append(
                f"""
                <div class="aw-sb-item" style="background:{bg};border-left:{left_bar};">
                  <div style="display:flex;justify-content:space-between;align-items:center;">
                    <span style="font-size:0.86rem;font-weight:700;color:{'#FFFFFF' if is_active else TEXT_PRIMARY};">{fdata['display_name']}</span>
                    <span class="aw-mono" style="font-size:0.68rem;font-weight:600;color:{sc};display:inline-flex;align-items:center;gap:5px;">
                      <span class="aw-dot" style="background:{sc};width:5.5px;height:5.5px;"></span>{sl}
                    </span>
                  </div>
                  <div class="aw-mono" style="display:flex;justify-content:space-between;align-items:center;margin-top:4px;font-size:0.73rem;">
                    <span><span style="color:{TEXT_MUTED};">AQI </span><b style="color:{aqi_col};">{f24['aqi']:.0f}</b></span>
                    <span style="color:{TEXT_SECONDARY};">{f24['temperature_c']:.1f}°C</span>
                    <span style="color:{ACCENT_GREEN if delta_aqi <= 0 else ACCENT_TERRA};">{delta_aqi:+.0f}</span>
                  </div>
                </div>
                """
            )

        call_logs = latest.get("agent_call_logs", [])
        failed_calls = latest.get("failed_agent_calls", [])
        retrain_on = bool(latest.get("any_retrain_recommended"))
        agent_clr = ACCENT_RED if failed_calls else ACCENT_GREEN
        retrain_clr = ACCENT_AMBER if retrain_on else ACCENT_GREEN
        target_local = _fmt_local(forecasts[city_key].get("target_timestamp_utc"), city_key, forecasts[city_key].get("timezone"), include_date=False)

        st.html(
            f"""
            <div class="aw-sb-list">{''.join(rows_html)}</div>
            <div class="aw-sb-label">Pipeline Status</div>
            <div class="aw-sb-grid">
              <div class="aw-sb-cell">
                <div style="font-size:0.64rem;color:{TEXT_MUTED};">Target (+24h)</div>
                <div class="aw-mono" style="font-size:0.72rem;font-weight:600;color:{TEXT_PRIMARY};margin-top:2px;">{target_local}</div>
              </div>
              <div class="aw-sb-cell">
                <div style="font-size:0.64rem;color:{TEXT_MUTED};">LangGraph</div>
                <div class="aw-mono" style="font-size:0.72rem;font-weight:600;color:{agent_clr};margin-top:2px;">{len(call_logs)-len(failed_calls)}/{len(call_logs)} OK</div>
              </div>
              <div class="aw-sb-cell">
                <div style="font-size:0.64rem;color:{TEXT_MUTED};">Hopsworks</div>
                <div class="aw-mono" style="font-size:0.72rem;font-weight:600;color:{ACCENT_CYAN};margin-top:2px;">5 FGs · 3 Reg</div>
              </div>
              <div class="aw-sb-cell">
                <div style="font-size:0.64rem;color:{TEXT_MUTED};">Network Gate</div>
                <div class="aw-mono" style="font-size:0.72rem;font-weight:600;color:{retrain_clr};margin-top:2px;">{'Dispatch' if retrain_on else 'Hold'}</div>
              </div>
            </div>
            """
        )

        if st.button("↻ Refresh Live Data", width="stretch"):
            load_artifact_json.clear()
            load_artifact_bytes.clear()
            st.rerun()

    return city_key


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    inject_theme_css()

    latest, data_src = load_artifact_json("latest_run.json", AGENTS_SNAPSHOT)
    tournament, _ = load_artifact_json("tournament_summary.json", TOURNAMENT_PATH)
    backtest, _ = load_artifact_json("backtest_series.json", BACKTEST_PATH)
    explains, _ = load_artifact_json("explainability_summary.json", EXPLAIN_DIR / "explainability_summary.json")
    eda_summary, _ = load_artifact_json("eda_summary.json", EDA_DIR / "eda_summary.json")

    if not latest:
        st.error("Missing `latest_run.json`. Run `python scripts/run_agents.py` first.")
        return

    tournament = tournament or {}
    backtest = backtest or {}
    explains = explains or []
    eda_summary = eda_summary or {}

    forecasts: dict[str, Any] = latest.get("forecasts", {})
    alerts: dict[str, Any] = latest.get("alerts", {})
    drift: dict[str, Any] = latest.get("drift", {})
    reports: dict[str, Any] = latest.get("reports", {})
    all_drift_events: list[dict[str, Any]] = latest.get("drift_events", [])
    city_keys = list(forecasts.keys())
    if not city_keys:
        st.error("No city forecasts found in latest agent snapshot.")
        return

    city_key = render_sidebar(city_keys, forecasts, alerts, latest, data_src)

    active_view = _stable_segmented(
        "Console Views",
        options=NAV_VIEWS,
        state_key="nav_view",
        default_val=NAV_VIEWS[0],
        width="stretch",
    )

    fdata = forecasts[city_key]
    ddata = drift.get(city_key, {})

    if active_view == "Weather Report":
        render_weather_report(city_key, forecasts, alerts, reports, tournament)
    elif active_view == "Accuracy & Ledger":
        render_accuracy_and_ledger(city_key, fdata, ddata, tournament, backtest)
    elif active_view == "Agent Activity":
        render_agent_activity(latest, alerts)
    elif active_view == "Models & Explainability":
        render_models_and_explainability(city_key, fdata["display_name"], tournament, explains)
    elif active_view == "Drift & EDA":
        render_drift_and_eda(city_key, fdata["display_name"], ddata, all_drift_events, eda_summary, tournament)

    st.html(
        """
        <div class="aw-arch-footer">
          <span>DATA: Open-Meteo + OpenWeather + AQICN → Hopsworks Feature Store & Model Registry</span>
          <span>AGENTS: LangGraph 4-Node StateGraph (Groq + Deterministic Failover) · GitHub Actions Automated Hourly & Daily</span>
        </div>
        """
    )


if __name__ == "__main__":
    main()