from __future__ import annotations

import base64
import html
import json
import math
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pydeck as pdk
import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
AGENTS_SNAPSHOT = PROJECT_ROOT / "artifacts" / "agents" / "latest_run.json"
TOURNAMENT_PATH = PROJECT_ROOT / "artifacts" / "models" / "tournament_summary.json"
EXPLAIN_DIR = PROJECT_ROOT / "artifacts" / "explainability"
EDA_DIR = PROJECT_ROOT / "artifacts" / "eda"

LIVE_DATA_BASE = os.getenv(
    "AGENTWEATHER_LIVE_DATA_URL",
    "https://raw.githubusercontent.com/mmohibali/agentweather/live-data",
).rstrip("/")

# Atmospheric Observability Palette
BG_CANVAS = "#070A0F"
BG_PANEL = "#0E131D"
BG_ELEVATED = "#141B29"
BORDER_HAIRLINE = "rgba(255, 255, 255, 0.08)"
BORDER_STRONG = "rgba(255, 255, 255, 0.14)"
TEXT_PRIMARY = "#F0F4F8"
TEXT_SECONDARY = "#C2CCD8"
TEXT_MUTED = "#7E8C9E"
ACCENT_CYAN = "#38BDF8"
ACCENT_BLUE = "#3B82F6"
ACCENT_TERRA = "#E07A5F"
ACCENT_GREEN = "#34D399"
ACCENT_AMBER = "#F59E0B"
ACCENT_RED = "#EF4444"

NAV_VIEWS = [
    "Overview",
    "Forecast & Broadcast",
    "Agent Ops",
    "Model Tournament",
    "SHAP & LIME",
    "Drift & EDA",
]

SEV_META: dict[str, tuple[str, str, str]] = {
    "NONE": (ACCENT_GREEN, "All Clear", "rgba(52, 211, 153, 0.14)"),
    "ADVISORY": (ACCENT_AMBER, "Advisory", "rgba(245, 158, 11, 0.15)"),
    "WARNING": (ACCENT_TERRA, "Warning", "rgba(224, 122, 95, 0.17)"),
    "EMERGENCY": (ACCENT_RED, "Emergency", "rgba(239, 68, 68, 0.22)"),
}

DRIFT_META: dict[str, tuple[str, str]] = {
    "HEALTHY": (ACCENT_GREEN, "Healthy"),
    "DRIFT_WARNING": (ACCENT_AMBER, "Warning"),
    "CRITICAL_DRIFT": (ACCENT_RED, "Critical Shift"),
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
        "color": "#38BDF8",
        "label_offset": [0, 26],
    },
    "lahore": {
        "lat": 31.5204,
        "lon": 74.3587,
        "country": "Pakistan",
        "climate": "Indo-Gangetic Basin",
        "coords": "31.52°N, 74.36°E",
        "color": "#E07A5F",
        "label_offset": [0, -24],
    },
    "london": {
        "lat": 51.5072,
        "lon": -0.1276,
        "country": "United Kingdom",
        "climate": "Temperate Maritime",
        "coords": "51.51°N, 0.13°W",
        "color": "#34D399",
        "label_offset": [0, -22],
    },
}

METRIC_META: dict[str, tuple[str, str, str]] = {
    "aqi": ("US AQI", "Index", ACCENT_TERRA),
    "temperature_c": ("Temperature", "°C", ACCENT_CYAN),
    "humidity_pct": ("Humidity", "%", ACCENT_GREEN),
    "precipitation_mm": ("Precipitation", "mm/h", ACCENT_BLUE),
    "rain_probability_pct": ("Rain Probability", "%", ACCENT_BLUE),
    "uv_index": ("UV Index", "UV", ACCENT_AMBER),
    "wind_speed_kmh": ("Wind Speed", "km/h", "#CBD5E1"),
    "wind_u": ("Wind Vector U", "km/h", "#94A3B8"),
    "wind_v": ("Wind Vector V", "km/h", "#94A3B8"),
}

FEATURE_LABELS: dict[str, str] = {
    "aqi": "US AQI",
    "temperature_c": "Temperature",
    "humidity_pct": "Humidity",
    "precipitation_mm": "Precipitation",
    "rain_probability_pct": "Rain Probability",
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
    "dispatch_retrain_with_cooldown": "Dispatch Retrain (20h Cooldown)",
    "alert_team_monitor": "Alert & Monitor",
    "awaiting_24h_ground_truth": "Awaiting 24h Ground Truth",
    "no_action": "No Action Needed",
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
    page_title="AgentWeather | Atmospheric Intelligence Console",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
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


def _human_driver_chip(chip: str) -> str:
    m = re.match(r"^([a-zA-Z0-9_]+)\s*(\([^)]+\))$", chip.strip())
    if m:
        return f"{_human_feature(m.group(1))} {m.group(2)}"
    return chip


def _stable_segmented(
    label: str,
    options: list[str],
    state_key: str,
    default_val: str | None = None,
    format_func: Any = None,
    width: str = "content",
) -> str:
    """Single-click segmented control that never resets on first click or collapses to None."""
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


def inject_theme_css() -> None:
    st.html(
        f"""
        <style>
          @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

          html, body, [class*="css"] {{
            font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: {TEXT_PRIMARY};
          }}
          .stApp {{
            background-color: {BG_CANVAS};
            background-image:
              radial-gradient(ellipse 80% 45% at 22% -8%, rgba(56, 189, 248, 0.08), transparent 60%),
              radial-gradient(ellipse 60% 35% at 88% 0%, rgba(224, 122, 95, 0.06), transparent 55%),
              radial-gradient(rgba(255, 255, 255, 0.032) 1px, transparent 1px);
            background-size: 100% 100%, 100% 100%, 26px 26px;
          }}
          header[data-testid="stHeader"] {{
            background: rgba(7, 10, 15, 0.78);
            backdrop-filter: blur(12px);
            border-bottom: 1px solid {BORDER_HAIRLINE};
          }}
          section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #0A0E16 0%, #070A0F 100%);
            border-right: 1px solid {BORDER_HAIRLINE};
          }}
          section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
            padding: 0.2rem 1rem 1rem 1rem !important;
          }}
          section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
            gap: 0.55rem !important;
          }}
          .block-container {{
            padding-top: 3.75rem !important;
            padding-bottom: 2.5rem;
            max-width: 1460px;
          }}
          [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {BG_PANEL};
            border: 1px solid {BORDER_HAIRLINE} !important;
            border-radius: 12px !important;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.045), 0 10px 30px rgba(0, 0, 0, 0.25);
          }}

          div[data-testid="stButtonGroup"] button {{
            border-radius: 8px !important;
            font-size: 0.81rem !important;
            font-weight: 500 !important;
            border-color: {BORDER_HAIRLINE} !important;
            transition: all 140ms ease-out !important;
          }}
          div[data-testid="stButtonGroup"] button[kind="segmented_controlActive"],
          div[data-testid="stButtonGroup"] button[aria-pressed="true"] {{
            background: linear-gradient(180deg, rgba(56, 189, 248, 0.18), rgba(59, 130, 246, 0.12)) !important;
            border-color: rgba(56, 189, 248, 0.52) !important;
            color: #FFFFFF !important;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.12) !important;
          }}

          section[data-testid="stSidebar"] .stButton > button {{
            background: rgba(14, 19, 29, 0.9) !important;
            border: 1px solid {BORDER_HAIRLINE} !important;
            border-radius: 8px !important;
            color: {TEXT_SECONDARY} !important;
            font-family: 'IBM Plex Mono', monospace !important;
            font-size: 0.74rem !important;
            font-weight: 500 !important;
            padding: 0.42rem 0.7rem !important;
            transition: border-color 140ms ease, color 140ms ease !important;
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
            background: linear-gradient(180deg, #111824 0%, {BG_PANEL} 100%);
            border: 1px solid {BORDER_HAIRLINE};
            border-radius: 12px;
            padding: 18px 20px;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05), 0 10px 28px rgba(0, 0, 0, 0.28);
            box-sizing: border-box;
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
            background: rgba(14, 19, 29, 0.78);
            border: 1px solid {BORDER_HAIRLINE};
            border-radius: 10px;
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
            background: rgba(14, 19, 29, 0.78);
            border: 1px solid {BORDER_HAIRLINE};
            border-radius: 10px;
            overflow: hidden;
          }}
          .aw-sb-cell {{
            padding: 8px 10px;
            border-right: 1px solid rgba(255, 255, 255, 0.06);
            border-bottom: 1px solid rgba(255, 255, 255, 0.06);
          }}
          .aw-sb-cell:nth-child(2n) {{
            border-right: none;
          }}
          .aw-sb-cell:nth-last-child(-n+2) {{
            border-bottom: none;
          }}
          .aw-ribbon {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            background: rgba(14, 19, 29, 0.72);
            border: 1px solid {BORDER_HAIRLINE};
            border-radius: 12px;
            margin: 10px 0 16px 0;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04);
          }}
          .aw-ribbon-cell {{
            padding: 14px 18px;
            border-right: 1px solid {BORDER_HAIRLINE};
          }}
          .aw-ribbon-cell:last-child {{
            border-right: none;
          }}
          .aw-ribbon-label {{
            font-size: 0.73rem;
            color: {TEXT_MUTED};
            font-weight: 500;
            letter-spacing: 0.02em;
            margin-bottom: 5px;
          }}
          .aw-ribbon-val {{
            font-family: 'IBM Plex Mono', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 1.44rem;
            font-weight: 600;
            color: {TEXT_PRIMARY};
            line-height: 1.15;
          }}
          .aw-ribbon-sub {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.72rem;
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
            font-size: 1.6rem;
            font-weight: 700;
            letter-spacing: -0.028em;
            color: {TEXT_PRIMARY};
            margin: 0;
            line-height: 1.18;
          }}
          .aw-h2 {{
            font-size: 1.02rem;
            font-weight: 600;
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
            padding: 3px 9px;
            border-radius: 999px;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.69rem;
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
          .aw-grid-6 {{
            display: grid;
            grid-template-columns: repeat(6, minmax(0, 1fr));
            background: {BG_PANEL};
            border: 1px solid {BORDER_HAIRLINE};
            border-radius: 12px;
            margin: 12px 0 16px 0;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04);
          }}
          .aw-grid-6-cell {{
            padding: 13px 15px;
            border-right: 1px solid {BORDER_HAIRLINE};
          }}
          .aw-grid-6-cell:last-child {{
            border-right: none;
          }}
          .aw-hero-bento {{
            display: grid;
            grid-template-columns: 1.12fr 1fr 1fr;
            gap: 14px;
            margin: 8px 0 12px 0;
            align-items: stretch;
          }}
          .aw-station-strip {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 14px;
            margin: 12px 0 16px 0;
          }}
          .aw-chip {{
            display: inline-block;
            padding: 3px 9px;
            margin: 3px 5px 3px 0;
            border-radius: 6px;
            background: {BG_ELEVATED};
            border: 1px solid {BORDER_HAIRLINE};
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.73rem;
            color: {TEXT_SECONDARY};
          }}
          .aw-codebox {{
            background: #080C12;
            border: 1px solid {BORDER_HAIRLINE};
            border-radius: 8px;
            padding: 12px 14px;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.76rem;
            line-height: 1.55;
            color: {TEXT_SECONDARY};
            white-space: pre-wrap;
            word-break: break-word;
            max-height: 230px;
            overflow-y: auto;
          }}
          .aw-audience-card {{
            background: rgba(20, 27, 41, 0.75);
            border: 1px solid {BORDER_HAIRLINE};
            border-radius: 9px;
            padding: 11px 14px;
            margin-bottom: 9px;
          }}
          .aw-extremes-strip {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 10px;
            margin-top: 12px;
            padding-top: 12px;
            border-top: 1px solid {BORDER_HAIRLINE};
          }}
          .aw-arch-footer {{
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 10px;
            padding: 11px 16px;
            margin-top: 14px;
            border-radius: 10px;
            background: rgba(14, 19, 29, 0.65);
            border: 1px solid {BORDER_HAIRLINE};
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.73rem;
            color: {TEXT_MUTED};
          }}
          @media (max-width: 1150px) {{
            .aw-hero-bento, .aw-station-strip {{ grid-template-columns: 1fr; }}
            .aw-ribbon {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
            .aw-grid-6 {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
          }}
        </style>
        """
    )


def _svg_img_tag(svg_markup: str, width: str = "100%", alt: str = "") -> str:
    b64 = base64.b64encode(svg_markup.strip().encode("utf-8")).decode("ascii")
    return f'<img src="data:image/svg+xml;base64,{b64}" alt="{html.escape(alt)}" style="width:{width};height:auto;display:block;" />'


def _svg_brand_mark() -> str:
    svg = f"""
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">
      <path d="M 3 14.5 Q 7.5 8 12 12 T 21 9.5" fill="none" stroke="{ACCENT_CYAN}" stroke-width="2.2" stroke-linecap="round"/>
      <path d="M 3 18.5 Q 8.5 13 13 16.5 T 21 14.5" fill="none" stroke="rgba(240,244,248,0.45)" stroke-width="1.6" stroke-linecap="round"/>
      <circle cx="20.5" cy="9.5" r="2.2" fill="{ACCENT_TERRA}"/>
    </svg>
    """
    return _svg_img_tag(svg, width="22px", alt="AgentWeather mark")


def _fmt_utc(iso_str: str | None, short: bool = False) -> str:
    if not iso_str:
        return "N/A"
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.strftime("%d %b, %H:%M UTC") if short else dt.strftime("%d %b %Y, %H:%M UTC")
    except Exception:
        return iso_str


def _fmt_hhmm(iso_str: str) -> str:
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.strftime("%H:%M")
    except Exception:
        return iso_str


def _fmt_day_hour(iso_str: str) -> str:
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.strftime("%d %b %H:%M")
    except Exception:
        return iso_str


def _compass_label(deg: float) -> str:
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return dirs[int(((deg % 360.0) + 22.5) // 45.0) % 8]


def _aqi_category(val: float) -> tuple[str, str]:
    if val <= 50:
        return "Good", ACCENT_GREEN
    if val <= 100:
        return "Moderate", "#FBBF24"
    if val <= 150:
        return "Sensitive Groups", ACCENT_AMBER
    if val <= 200:
        return "Unhealthy", ACCENT_TERRA
    if val <= 300:
        return "Very Unhealthy", ACCENT_RED
    return "Hazardous", "#DC2626"


def _hex_to_rgb(hex_color: str) -> list[int]:
    h = hex_color.lstrip("#")
    return [int(h[i : i + 2], 16) for i in (0, 2, 4)]


def _pill_html(label: str, color: str) -> str:
    return (
        f"<span class='aw-pill' style='background:{color}1D;color:{color};border:1px solid {color}66;'>"
        f"<span class='aw-dot' style='background:{color};'></span>{html.escape(label)}</span>"
    )


def _svg_aqi_instrument(aqi_24h: float) -> str:
    cat, col = _aqi_category(aqi_24h)
    frac = min(max(aqi_24h / 400.0, 0.0), 1.0)
    angle_rad = math.pi * (1.0 - frac)
    cx, cy, r = 150.0, 122.0, 96.0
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
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 144">
      <defs>
        <linearGradient id="aqiSpectrum" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stop-color="#34D399"/>
          <stop offset="24%" stop-color="#FBBF24"/>
          <stop offset="42%" stop-color="#F59E0B"/>
          <stop offset="60%" stop-color="#E07A5F"/>
          <stop offset="80%" stop-color="#EF4444"/>
          <stop offset="100%" stop-color="#B91C1C"/>
        </linearGradient>
      </defs>
      <path d="M 54 122 A 96 96 0 0 1 246 122" fill="none" stroke="rgba(255,255,255,0.08)" stroke-width="16" stroke-linecap="round"/>
      <path d="M 54 122 A 96 96 0 0 1 246 122" fill="none" stroke="url(#aqiSpectrum)" stroke-width="12.5" stroke-linecap="round"/>
      {''.join(tick_svg)}
      <circle cx="{nx:.1f}" cy="{ny:.1f}" r="10.5" fill="{col}" opacity="0.28"/>
      <circle cx="{nx:.1f}" cy="{ny:.1f}" r="6.2" fill="#FFFFFF" stroke="{BG_PANEL}" stroke-width="2.4"/>
      <text x="150" y="92" text-anchor="middle" fill="{col}" font-size="42" font-weight="700" font-family="IBM Plex Mono, monospace">{aqi_24h:.0f}</text>
      <text x="150" y="116" text-anchor="middle" fill="{TEXT_PRIMARY}" font-size="13" font-weight="600" font-family="IBM Plex Sans, sans-serif">{cat}</text>
      <text x="34" y="136" text-anchor="middle" fill="{TEXT_MUTED}" font-size="10" font-family="IBM Plex Mono, monospace">0</text>
      <text x="266" y="136" text-anchor="middle" fill="{TEXT_MUTED}" font-size="10" font-family="IBM Plex Mono, monospace">400+</text>
    </svg>
    """
    return _svg_img_tag(svg, width="100%", alt=f"US AQI {aqi_24h:.0f}")


def _svg_wind_instrument(speed_kmh: float, deg: float) -> str:
    cardinal = _compass_label(deg)
    cx, cy, r_outer = 74.0, 68.0, 58.0
    ticks = []
    for a in range(0, 360, 15):
        rad = math.radians(a)
        r_in = 49.5 if a % 90 == 0 else (53.0 if a % 45 == 0 else 55.0)
        x1, y1 = cx + r_in * math.sin(rad), cy - r_in * math.cos(rad)
        x2, y2 = cx + r_outer * math.sin(rad), cy - r_outer * math.cos(rad)
        stroke = "rgba(255,255,255,0.44)" if a % 90 == 0 else "rgba(255,255,255,0.14)"
        ticks.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="1.3"/>')

    svg = f"""
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 136">
      <circle cx="{cx}" cy="{cy}" r="{r_outer}" fill="{BG_ELEVATED}" stroke="rgba(255,255,255,0.13)" stroke-width="1.5"/>
      <circle cx="{cx}" cy="{cy}" r="36" fill="none" stroke="rgba(255,255,255,0.07)" stroke-dasharray="2 3"/>
      {''.join(ticks)}
      <text x="{cx}" y="26" text-anchor="middle" fill="{TEXT_PRIMARY}" font-size="10.5" font-weight="700" font-family="IBM Plex Mono, monospace">N</text>
      <text x="118" y="72" text-anchor="middle" fill="{TEXT_MUTED}" font-size="10" font-family="IBM Plex Mono, monospace">E</text>
      <text x="{cx}" y="116" text-anchor="middle" fill="{TEXT_MUTED}" font-size="10" font-family="IBM Plex Mono, monospace">S</text>
      <text x="30" y="72" text-anchor="middle" fill="{TEXT_MUTED}" font-size="10" font-family="IBM Plex Mono, monospace">W</text>
      <g transform="rotate({deg:.1f} {cx} {cy})">
        <line x1="{cx}" y1="90" x2="{cx}" y2="33" stroke="{ACCENT_CYAN}" stroke-width="3.2" stroke-linecap="round"/>
        <polygon points="{cx},23 66,39 82,39" fill="{ACCENT_CYAN}"/>
      </g>
      <circle cx="{cx}" cy="{cy}" r="4.8" fill="#FFFFFF"/>

      <text x="154" y="38" fill="{TEXT_MUTED}" font-size="10.5" font-family="IBM Plex Sans, sans-serif">Projected Speed</text>
      <text x="154" y="76" fill="{TEXT_PRIMARY}" font-size="36" font-weight="700" font-family="IBM Plex Mono, monospace">{speed_kmh:.1f}<tspan dx="5" fill="{TEXT_MUTED}" font-size="13" font-weight="500">km/h</tspan></text>
      <text x="154" y="102" fill="{ACCENT_CYAN}" font-size="14.5" font-weight="600" font-family="IBM Plex Mono, monospace">{deg:.1f}° ({cardinal})</text>
      <text x="154" y="120" fill="{TEXT_MUTED}" font-size="10.5" font-family="IBM Plex Sans, sans-serif">Circular atan2 bearing</text>
    </svg>
    """
    return _svg_img_tag(svg, width="100%", alt=f"Wind {speed_kmh:.1f} km/h at {deg:.0f} degrees")


def _svg_sparkline(values: list[float], color: str) -> str:
    if len(values) < 2:
        return ""
    lo, hi = min(values), max(values)
    span = max(hi - lo, 1e-6)
    w, h = 280.0, 42.0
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
    return _svg_img_tag(svg, width="100%", alt="24h AQI trajectory")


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
        (708, "4. Report Agent", r_lat, "Broadcast + SHAP", fail_clr),
    ]
    blocks = []
    for x, title, line1, line2, clr in nodes:
        blocks.append(
            f"""
            <rect x="{x}" y="12" width="198" height="86" rx="10" fill="{BG_ELEVATED}" stroke="rgba(255,255,255,0.12)" stroke-width="1.2"/>
            <rect x="{x}" y="12" width="4" height="86" rx="2" fill="{clr}"/>
            <circle cx="{x + 180}" cy="30" r="4.2" fill="{clr}"/>
            <text x="{x + 16}" y="34" fill="{TEXT_PRIMARY}" font-size="13" font-weight="600" font-family="IBM Plex Sans, sans-serif">{title}</text>
            <text x="{x + 16}" y="58" fill="{clr}" font-size="12" font-weight="600" font-family="IBM Plex Mono, monospace">{line1}</text>
            <text x="{x + 16}" y="80" fill="{TEXT_MUTED}" font-size="10.8" font-family="IBM Plex Sans, sans-serif">{line2}</text>
            """
        )
    arrows = []
    for ax in (210, 442, 674):
        arrows.append(
            f'<line x1="{ax + 4}" y1="55" x2="{ax + 26}" y2="55" stroke="rgba(255,255,255,0.32)" stroke-width="1.7"/>'
            f'<polygon points="{ax + 32},55 {ax + 24},50 {ax + 24},60" fill="rgba(255,255,255,0.45)"/>'
        )
    svg = f"""
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 918 110">
      {''.join(blocks)}
      {''.join(arrows)}
    </svg>
    """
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


@st.cache_data(ttl=600, show_spinner=False)
def load_artifact_json(remote_rel: str, local_path: Path, prefer_remote: bool = True) -> tuple[Any, str]:
    """Fetch JSON from orphan live-data branch with instant local fallback."""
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


def build_curve_option(
    timestamps: list[str],
    values: list[float],
    current_val: float,
    origin_ts: str,
    title: str,
    unit: str,
    color: str,
    mark_lines: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    raw_ts = [origin_ts] + list(timestamps)
    xs = [_fmt_hhmm(t) for t in raw_ts]
    ys = [round(float(current_val), 2)] + [round(float(v), 2) for v in values]

    y_min, y_max = min(ys), max(ys)
    visible_marks = []
    if mark_lines:
        for ml in mark_lines:
            val = float(ml["yAxis"])
            if (y_min - 15) <= val <= (y_max + 25):
                visible_marks.append(ml)

    series_item: dict[str, Any] = {
        "name": title,
        "type": "line",
        "data": ys,
        "smooth": 0.28,
        "showSymbol": False,
        "symbolSize": 5,
        "lineStyle": {"width": 2.3, "color": color},
        "itemStyle": {"color": color},
        "areaStyle": {
            "color": {
                "type": "linear",
                "x": 0,
                "y": 0,
                "x2": 0,
                "y2": 1,
                "colorStops": [
                    {"offset": 0, "color": f"{color}40"},
                    {"offset": 1, "color": f"{color}02"},
                ],
            }
        },
    }
    if visible_marks:
        series_item["markLine"] = {
            "silent": True,
            "symbol": "none",
            "lineStyle": {"type": "dashed", "width": 1.1},
            "label": {"color": TEXT_MUTED, "fontSize": 10, "position": "insideEndTop", "formatter": "{b}"},
            "data": visible_marks,
        }

    return {
        "backgroundColor": BG_PANEL,
        "title": {
            "text": title,
            "subtext": f"{unit} · UTC",
            "left": 14,
            "top": 10,
            "itemGap": 2,
            "textStyle": {"color": TEXT_PRIMARY, "fontSize": 13, "fontWeight": 600, "fontFamily": "IBM Plex Sans"},
            "subtextStyle": {"color": TEXT_MUTED, "fontSize": 10.5, "fontFamily": "IBM Plex Mono"},
        },
        "tooltip": {
            "trigger": "axis",
            "backgroundColor": BG_ELEVATED,
            "borderColor": BORDER_STRONG,
            "textStyle": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 11},
        },
        "grid": {"left": 46, "right": 16, "top": 58, "bottom": 30},
        "xAxis": {
            "type": "category",
            "boundaryGap": False,
            "data": xs,
            "axisLine": {"lineStyle": {"color": "rgba(255,255,255,0.12)"}},
            "axisTick": {"show": False},
            "axisLabel": {
                "color": TEXT_MUTED,
                "fontSize": 10,
                "fontFamily": "IBM Plex Mono",
                "interval": 5,
            },
        },
        "yAxis": {
            "type": "value",
            "scale": True,
            "splitNumber": 4,
            "axisLabel": {"color": TEXT_MUTED, "fontSize": 10, "fontFamily": "IBM Plex Mono"},
            "splitLine": {"lineStyle": {"color": "rgba(255,255,255,0.06)"}},
        },
        "series": [series_item],
    }


def build_multicity_overlay_option(forecasts: dict[str, Any], metric_key: str) -> dict[str, Any]:
    _, unit, _ = METRIC_META.get(metric_key, (metric_key, "", ACCENT_CYAN))
    first_city = next(iter(forecasts.values()))
    raw_ts = [first_city["origin_timestamp_utc"]] + list(first_city.get("hourly_timestamps_utc", []))
    xs = [_fmt_day_hour(t) for t in raw_ts]

    series = []
    for ck, fdata in forecasts.items():
        geo = CITY_GEO.get(ck, {})
        color = geo.get("color", ACCENT_CYAN)
        cur = fdata["current_observation"].get(metric_key, 0.0)
        vals = fdata.get("hourly_curves", {}).get(metric_key, [])
        series.append(
            {
                "name": fdata["display_name"],
                "type": "line",
                "data": [round(float(cur), 2)] + [round(float(v), 2) for v in vals],
                "smooth": 0.28,
                "showSymbol": False,
                "lineStyle": {"width": 2.6, "color": color},
                "itemStyle": {"color": color},
                "areaStyle": {
                    "color": {
                        "type": "linear",
                        "x": 0,
                        "y": 0,
                        "x2": 0,
                        "y2": 1,
                        "colorStops": [
                            {"offset": 0, "color": f"{color}24"},
                            {"offset": 1, "color": f"{color}00"},
                        ],
                    }
                },
            }
        )

    return {
        "backgroundColor": BG_PANEL,
        "tooltip": {
            "trigger": "axis",
            "backgroundColor": BG_ELEVATED,
            "borderColor": BORDER_STRONG,
            "textStyle": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 12},
        },
        "legend": {
            "top": 12,
            "right": 18,
            "textStyle": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Sans", "fontSize": 12},
        },
        "grid": {"left": 56, "right": 22, "top": 48, "bottom": 34},
        "xAxis": {
            "type": "category",
            "boundaryGap": False,
            "data": xs,
            "axisLine": {"lineStyle": {"color": "rgba(255,255,255,0.12)"}},
            "axisLabel": {"color": TEXT_MUTED, "fontSize": 10, "fontFamily": "IBM Plex Mono", "interval": 3},
        },
        "yAxis": {
            "type": "value",
            "name": unit,
            "nameGap": 12,
            "nameTextStyle": {"color": TEXT_MUTED, "fontFamily": "IBM Plex Mono", "fontSize": 11},
            "scale": True,
            "axisLabel": {"color": TEXT_MUTED, "fontSize": 11, "fontFamily": "IBM Plex Mono"},
            "splitLine": {"lineStyle": {"color": "rgba(255,255,255,0.06)"}},
        },
        "series": series,
    }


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
            {
                "from_lon": CITY_GEO["london"]["lon"],
                "from_lat": CITY_GEO["london"]["lat"],
                "to_lon": CITY_GEO["lahore"]["lon"],
                "to_lat": CITY_GEO["lahore"]["lat"],
            },
            {
                "from_lon": CITY_GEO["london"]["lon"],
                "from_lat": CITY_GEO["london"]["lat"],
                "to_lon": CITY_GEO["karachi"]["lon"],
                "to_lat": CITY_GEO["karachi"]["lat"],
            },
            {
                "from_lon": CITY_GEO["karachi"]["lon"],
                "from_lat": CITY_GEO["karachi"]["lat"],
                "to_lon": CITY_GEO["lahore"]["lon"],
                "to_lat": CITY_GEO["lahore"]["lat"],
            },
        ]
    )

    arc_layer = pdk.Layer(
        "ArcLayer",
        data=arcs_df,
        get_source_position="[from_lon, from_lat]",
        get_target_position="[to_lon, to_lat]",
        get_source_color=[56, 189, 248, 95],
        get_target_color=[224, 122, 95, 115],
        get_width=1.8,
        pickable=False,
    )
    outer_layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_df,
        get_position="[lon, lat]",
        get_fill_color="outer_ring",
        get_radius=620000,
        radius_min_pixels=22,
        radius_max_pixels=40,
        pickable=False,
    )
    halo_layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_df,
        get_position="[lon, lat]",
        get_fill_color="halo",
        get_radius=340000,
        radius_min_pixels=13,
        radius_max_pixels=24,
        pickable=False,
    )
    pin_layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_df,
        get_position="[lon, lat]",
        get_fill_color="color",
        get_line_color=[240, 244, 248, 240],
        line_width_min_pixels=1.8,
        stroked=True,
        get_radius=150000,
        radius_min_pixels=7,
        radius_max_pixels=12,
        pickable=True,
    )
    text_layer = pdk.Layer(
        "TextLayer",
        data=map_df,
        get_position="[lon, lat]",
        get_text="city",
        get_size=13,
        get_color=[240, 244, 248, 250],
        get_pixel_offset="label_offset",
        get_alignment_baseline="'center'",
    )

    view = pdk.ViewState(latitude=39.5, longitude=37.5, zoom=1.35, pitch=14)
    return pdk.Deck(
        layers=[arc_layer, outer_layer, halo_layer, pin_layer, text_layer],
        initial_view_state=view,
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        tooltip={
            "html": (
                "<b>{city}, {country}</b><br/>"
                "{climate}<br/>"
                "24h AQI: <b>{aqi_24h}</b> · Temp: <b>{temp_24h} °C</b><br/>"
                "Alert Tier: <b>{severity}</b>"
            ),
            "style": {
                "backgroundColor": BG_ELEVATED,
                "color": TEXT_PRIMARY,
                "fontFamily": "IBM Plex Mono, monospace",
                "fontSize": "12px",
                "border": "1px solid rgba(255,255,255,0.18)",
            },
        },
    )


def render_overview(
    forecasts: dict[str, Any],
    alerts: dict[str, Any],
    drift: dict[str, Any],
    latest: dict[str, Any],
) -> None:
    call_logs = latest.get("agent_call_logs", [])
    failed_calls = latest.get("failed_agent_calls", [])
    avg_skill = sum(float(f.get("mean_val_skill_pct", 0.0)) for f in forecasts.values()) / max(len(forecasts), 1)
    emerg_count = sum(1 for a in alerts.values() if a.get("max_severity") == "EMERGENCY")
    total_triggers = sum(int(a.get("active_alert_count", 0)) for a in alerts.values())

    sev_order = {"EMERGENCY": 3, "WARNING": 2, "ADVISORY": 1, "NONE": 0}
    top_ck = max(forecasts.keys(), key=lambda k: sev_order.get(alerts.get(k, {}).get("max_severity", "NONE"), 0))
    top_f = forecasts[top_ck]
    top_a = alerts.get(top_ck, {})
    top_sev = top_a.get("max_severity", "NONE")
    top_clr, top_lbl, top_glow = SEV_META.get(top_sev, (ACCENT_CYAN, top_sev, "transparent"))

    st.html(
        f"""
        <div class="aw-section-head">
          <div>
            <h1 class="aw-h1">Multi-City Atmospheric Command</h1>
            <div class="aw-sub">Serverless 24-hour forecasting network spanning three contrasting climates — Hopsworks Feature Store, 5-family ML champions, and LangGraph orchestration.</div>
          </div>
          <div class="aw-mono" style="font-size:0.78rem;color:{TEXT_MUTED};white-space:nowrap;">
            Target: {_fmt_utc(next(iter(forecasts.values())).get('target_timestamp_utc'), short=True)}
          </div>
        </div>

        <div class="aw-ribbon">
          <div class="aw-ribbon-cell">
            <div class="aw-ribbon-label">Active Monitoring Network</div>
            <div class="aw-ribbon-val">3 Stations</div>
            <div class="aw-ribbon-sub">52,548 training rows · 113 features</div>
          </div>
          <div class="aw-ribbon-cell">
            <div class="aw-ribbon-label">Hazard Alert Load</div>
            <div class="aw-ribbon-val" style="color:{ACCENT_RED if emerg_count else ACCENT_GREEN};">{emerg_count} Emergency</div>
            <div class="aw-ribbon-sub">{total_triggers} total triggers across 6 metrics</div>
          </div>
          <div class="aw-ribbon-cell">
            <div class="aw-ribbon-label">Mean Champion Skill</div>
            <div class="aw-ribbon-val" style="color:{ACCENT_GREEN};">+{avg_skill:.2f}%</div>
            <div class="aw-ribbon-sub">27/27 val · 26/27 test beat persistence</div>
          </div>
          <div class="aw-ribbon-cell">
            <div class="aw-ribbon-label">LangGraph Agent Health</div>
            <div class="aw-ribbon-val" style="color:{ACCENT_RED if failed_calls else ACCENT_GREEN};">{len(call_logs) - len(failed_calls)}/{len(call_logs)} OK</div>
            <div class="aw-ribbon-sub">{len(failed_calls)} LLM failures · 5 Hopsworks FGs</div>
          </div>
        </div>
        """
    )

    col_map, col_spot = st.columns([1.62, 1.0], gap="medium")
    with col_map:
        with st.container(border=True):
            st.pydeck_chart(build_station_map(forecasts, alerts), width="stretch", height=392)

    with col_spot:
        hazards_html = "".join(
            f"""
            <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;padding:9px 12px;margin-top:8px;border-radius:8px;background:rgba(7,10,15,0.55);border:1px solid {BORDER_HAIRLINE};">
              <span style="font-size:0.8rem;color:{TEXT_SECONDARY};">{html.escape(h['label'])}</span>
              <span class="aw-mono" style="font-size:0.82rem;font-weight:700;color:{top_clr};white-space:nowrap;flex-shrink:0;">{h['peak_value']} {html.escape(h['unit'])}</span>
            </div>
            """
            for h in top_a.get("hazards", [])
        )
        intro_txt, aud_map = _parse_audience_sections(top_a.get("advisory_message", ""))
        quick_action = aud_map.get("General Public") or intro_txt or "All monitored thresholds within safe limits."
        st.html(
            f"""
            <div class="aw-panel" style="min-height:426px;height:auto;display:flex;flex-direction:column;justify-content:space-between;gap:14px;border-left:3px solid {top_clr};background:radial-gradient(circle at 88% 12%, {top_glow}, {BG_PANEL} 62%);">
              <div>
                <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
                  <span style="font-size:0.75rem;color:{TEXT_MUTED};font-weight:500;">Priority Station Spotlight</span>
                  {_pill_html(top_lbl, top_clr)}
                </div>
                <div style="font-size:1.58rem;font-weight:700;letter-spacing:-0.02em;margin-top:6px;">{top_f['display_name']}</div>
                <div class="aw-mono" style="font-size:0.74rem;color:{TEXT_MUTED};margin-top:3px;">
                  Current AQI {top_f['current_observation']['aqi']:.0f} → 24h {top_f['forecast_24h']['aqi']:.0f} · Temp {top_f['forecast_24h']['temperature_c']:.1f}°C
                </div>
                <div style="margin-top:14px;">
                  <div style="font-size:0.72rem;color:{TEXT_MUTED};margin-bottom:2px;">Active 24h Peak Triggers</div>
                  {hazards_html or f"<div style='font-size:0.82rem;color:{TEXT_MUTED};margin-top:8px;'>No active hazards.</div>"}
                </div>
              </div>
              <div style="border-top:1px solid {BORDER_HAIRLINE};padding-top:12px;">
                <div style="font-size:0.72rem;color:{TEXT_MUTED};margin-bottom:5px;">Immediate Public Guidance</div>
                <div style="font-size:0.82rem;color:{TEXT_SECONDARY};line-height:1.52;">{html.escape(quick_action[:210])}{'…' if len(quick_action) > 210 else ''}</div>
              </div>
            </div>
            """
        )

    cards_html = []
    for ck, fdata in forecasts.items():
        obs = fdata["current_observation"]
        f24 = fdata["forecast_24h"]
        sev = alerts.get(ck, {}).get("max_severity", "NONE")
        sev_clr, sev_lbl, sev_glow = SEV_META.get(sev, (ACCENT_CYAN, sev, "transparent"))
        dd_st = drift.get(ck, {}).get("data_drift", {}).get("status", "UNKNOWN")
        dd_clr, dd_lbl = DRIFT_META.get(dd_st, (TEXT_MUTED, dd_st))
        aqi_cat, aqi_col = _aqi_category(float(f24["aqi"]))
        geo = CITY_GEO.get(ck, {})
        spark = _svg_sparkline(fdata.get("hourly_curves", {}).get("aqi", []), geo.get("color", ACCENT_CYAN))
        cards_html.append(
            f"""
            <div class="aw-panel" style="padding:16px 18px;border-top:2px solid {sev_clr};background:radial-gradient(circle at 92% 8%, {sev_glow}, {BG_PANEL} 62%);">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:4px;">
                <div style="font-size:1.12rem;font-weight:700;color:{TEXT_PRIMARY};">{fdata['display_name']}</div>
                {_pill_html(sev_lbl, sev_clr)}
              </div>
              <div class="aw-mono" style="font-size:0.71rem;color:{TEXT_MUTED};margin-bottom:12px;">{geo.get('climate', '')} · {geo.get('coords', '')}</div>

              <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;padding-bottom:12px;border-bottom:1px solid {BORDER_HAIRLINE};">
                <div>
                  <div style="font-size:0.7rem;color:{TEXT_MUTED};">24h AQI</div>
                  <div class="aw-mono" style="font-size:1.18rem;font-weight:700;color:{aqi_col};margin-top:3px;">{f24['aqi']:.0f}</div>
                  <div class="aw-mono" style="font-size:0.69rem;color:{TEXT_MUTED};margin-top:2px;">{f24['aqi']-obs['aqi']:+.0f} · {aqi_cat.split()[0]}</div>
                </div>
                <div>
                  <div style="font-size:0.7rem;color:{TEXT_MUTED};">Temp</div>
                  <div class="aw-mono" style="font-size:1.18rem;font-weight:700;margin-top:3px;">{f24['temperature_c']:.1f}°C</div>
                  <div class="aw-mono" style="font-size:0.69rem;color:{TEXT_MUTED};margin-top:2px;">{f24['temperature_c']-obs['temperature_c']:+.1f}°C</div>
                </div>
                <div>
                  <div style="font-size:0.7rem;color:{TEXT_MUTED};">Humidity</div>
                  <div class="aw-mono" style="font-size:1.18rem;font-weight:700;margin-top:3px;">{f24['humidity_pct']:.0f}%</div>
                  <div class="aw-mono" style="font-size:0.69rem;color:{TEXT_MUTED};margin-top:2px;">Rain {f24['rain_probability_pct']:.1f}%</div>
                </div>
              </div>

              <div style="margin-top:10px;">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;font-size:0.7rem;color:{TEXT_MUTED};margin-bottom:4px;">
                  <span>24h AQI Trajectory</span>
                  <span class="aw-mono" style="color:{dd_clr};white-space:nowrap;">{dd_lbl} · +{fdata.get('mean_val_skill_pct', 0):.1f}%</span>
                </div>
                {spark}
              </div>
            </div>
            """
        )
    st.html(f"<div class='aw-station-strip'>{''.join(cards_html)}</div>")

    st.html("<div class='aw-h2' style='margin:4px 0 8px 0;'>Cross-City 24-Hour Trajectory Overlay</div>")
    overlay_metric = _stable_segmented(
        "Overlay Metric",
        options=["aqi", "temperature_c", "humidity_pct", "wind_speed_kmh", "uv_index", "precipitation_mm"],
        state_key="overview_overlay_metric",
        default_val="aqi",
        format_func=lambda k: METRIC_META[k][0],
    )

    with st.container(border=True):
        st.echarts_chart(
            build_multicity_overlay_option(forecasts, overlay_metric),
            width="stretch",
            height=335,
            theme=None,
            key=f"overview_overlay_{overlay_metric}",
        )

    st.html(
        """
        <div class="aw-arch-footer">
          <span>PIPELINE: Open-Meteo + OpenWeather + AQICN → Hopsworks (5 Feature Groups · 3 Registry Bundles)</span>
          <span>ORCHESTRATION: LangGraph 4-Agent Graph (Groq gpt-oss-120b + Deterministic Failover) · GitHub Actions Hourly/Daily</span>
        </div>
        """
    )


def render_forecast_and_broadcast(
    city_key: str,
    fdata: dict[str, Any],
    adata: dict[str, Any],
    report_city: dict[str, Any],
) -> None:
    obs = fdata["current_observation"]
    f24 = fdata["forecast_24h"]
    curves = fdata.get("hourly_curves", {})
    ts_list = fdata.get("hourly_timestamps_utc", [])
    models_used = fdata.get("models_used", {})
    sev = adata.get("max_severity", "NONE")
    sev_color, sev_lbl, sev_glow = SEV_META.get(sev, (ACCENT_CYAN, sev, "transparent"))
    geo = CITY_GEO.get(city_key, {})

    aqi_peak = max([float(f24["aqi"])] + [float(x) for x in curves.get("aqi", [])])
    aqi_delta = float(f24["aqi"]) - float(obs["aqi"])
    _, aqi_col = _aqi_category(float(f24["aqi"]))
    aqi_gauge = _svg_aqi_instrument(float(f24["aqi"]))
    wind_compass = _svg_wind_instrument(
        float(f24["wind_speed_kmh"]),
        float(f24.get("wind_direction_deg", 0.0)),
    )
    u_val = float(f24.get("wind_u", 0.0))
    v_val = float(f24.get("wind_v", 0.0))

    st.html(
        f"""
        <div class="aw-hero-bento">
          <div class="aw-panel" style="border-left:3px solid {sev_color};background:radial-gradient(circle at 90% 10%, {sev_glow}, {BG_PANEL} 64%);display:flex;flex-direction:column;justify-content:space-between;">
            <div>
              <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
                <span style="font-size:0.78rem;color:{TEXT_MUTED};">{geo.get('country', '')} · {geo.get('climate', '')}</span>
                {_pill_html(f"{sev_lbl} ({adata.get('active_alert_count', 0)})", sev_color)}
              </div>
              <div style="font-size:2.1rem;font-weight:700;letter-spacing:-0.03em;margin-top:8px;line-height:1.1;">{fdata['display_name']}</div>
              <div class="aw-mono" style="font-size:0.75rem;color:{TEXT_MUTED};margin-top:6px;">
                {_fmt_utc(fdata['origin_timestamp_utc'], short=True)} → {_fmt_utc(fdata['target_timestamp_utc'], short=True)}
              </div>
            </div>
            <div style="border-top:1px solid {BORDER_HAIRLINE};padding-top:12px;margin-top:14px;">
              <div style="display:flex;align-items:baseline;justify-content:space-between;gap:10px;">
                <div class="aw-mono" style="font-size:2.2rem;font-weight:700;line-height:1;">{f24['temperature_c']:.1f}°C</div>
                <div class="aw-mono" style="font-size:0.78rem;color:{ACCENT_GREEN};font-weight:600;white-space:nowrap;">Skill +{fdata.get('mean_val_skill_pct', 0):.2f}%</div>
              </div>
              <div class="aw-mono" style="font-size:0.75rem;color:{TEXT_MUTED};margin-top:6px;">
                Current {obs['temperature_c']:.1f}°C ({f24['temperature_c']-obs['temperature_c']:+.1f}°C in 24h)
              </div>
            </div>
          </div>

          <div class="aw-panel" style="display:flex;flex-direction:column;justify-content:space-between;">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <span style="font-size:0.8rem;font-weight:600;color:{TEXT_SECONDARY};">24h Projected US AQI</span>
              <span class="aw-chip" style="margin:0;">{html.escape(models_used.get('aqi', 'champion'))}</span>
            </div>
            <div style="margin:6px 0;">{aqi_gauge}</div>
            <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px;border-top:1px solid {BORDER_HAIRLINE};padding-top:10px;">
              <div>
                <div style="font-size:0.69rem;color:{TEXT_MUTED};">Current</div>
                <div class="aw-mono" style="font-size:0.95rem;font-weight:600;margin-top:2px;">{obs['aqi']:.0f}</div>
              </div>
              <div style="text-align:center;">
                <div style="font-size:0.69rem;color:{TEXT_MUTED};">24h Delta</div>
                <div class="aw-mono" style="font-size:0.95rem;font-weight:600;color:{ACCENT_GREEN if aqi_delta <= 0 else ACCENT_TERRA};margin-top:2px;">{aqi_delta:+.0f}</div>
              </div>
              <div style="text-align:right;">
                <div style="font-size:0.69rem;color:{TEXT_MUTED};">24h Peak</div>
                <div class="aw-mono" style="font-size:0.95rem;font-weight:600;color:{aqi_col};margin-top:2px;">{aqi_peak:.0f}</div>
              </div>
            </div>
          </div>

          <div class="aw-panel" style="display:flex;flex-direction:column;justify-content:space-between;">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <span style="font-size:0.8rem;font-weight:600;color:{TEXT_SECONDARY};">24h Wind Vector</span>
              <span class="aw-chip" style="margin:0;">{html.escape(models_used.get('wind_speed_kmh', 'champion'))}</span>
            </div>
            <div style="margin:6px 0;">{wind_compass}</div>
            <div style="display:grid;grid-template-columns:repeat(2,1fr);gap:8px;border-top:1px solid {BORDER_HAIRLINE};padding-top:10px;">
              <div>
                <div style="font-size:0.69rem;color:{TEXT_MUTED};">East-West (U)</div>
                <div class="aw-mono" style="font-size:0.95rem;font-weight:600;margin-top:2px;">{u_val:+.2f} km/h</div>
              </div>
              <div style="text-align:right;">
                <div style="font-size:0.69rem;color:{TEXT_MUTED};">North-South (V)</div>
                <div class="aw-mono" style="font-size:0.95rem;font-weight:600;margin-top:2px;">{v_val:+.2f} km/h</div>
              </div>
            </div>
          </div>
        </div>
        """
    )

    uv_peak = max(curves.get("uv_index", [0.0])) if curves.get("uv_index") else 0.0
    st.html(
        f"""
        <div class="aw-grid-6">
          <div class="aw-grid-6-cell">
            <div class="aw-ribbon-label">US AQI (24h)</div>
            <div class="aw-ribbon-val" style="color:{aqi_col};">{f24['aqi']:.0f}</div>
            <div class="aw-ribbon-sub">Now {obs['aqi']:.0f} ({f24['aqi']-obs['aqi']:+.0f})</div>
          </div>
          <div class="aw-grid-6-cell">
            <div class="aw-ribbon-label">Temperature</div>
            <div class="aw-ribbon-val">{f24['temperature_c']:.1f}°C</div>
            <div class="aw-ribbon-sub">Now {obs['temperature_c']:.1f}°C</div>
          </div>
          <div class="aw-grid-6-cell">
            <div class="aw-ribbon-label">Humidity</div>
            <div class="aw-ribbon-val">{f24['humidity_pct']:.0f}%</div>
            <div class="aw-ribbon-sub">Now {obs['humidity_pct']:.0f}% ({f24['humidity_pct']-obs['humidity_pct']:+.0f}%)</div>
          </div>
          <div class="aw-grid-6-cell">
            <div class="aw-ribbon-label">Rain Chance</div>
            <div class="aw-ribbon-val">{f24['rain_probability_pct']:.1f}%</div>
            <div class="aw-ribbon-sub">{f24['precipitation_mm']:.2f} mm/h rate</div>
          </div>
          <div class="aw-grid-6-cell">
            <div class="aw-ribbon-label">UV Index</div>
            <div class="aw-ribbon-val">{f24['uv_index']:.2f}</div>
            <div class="aw-ribbon-sub">24h Peak {uv_peak:.1f} UV</div>
          </div>
          <div class="aw-grid-6-cell">
            <div class="aw-ribbon-label">Wind Speed</div>
            <div class="aw-ribbon-val">{f24['wind_speed_kmh']:.1f} <span style="font-size:0.78rem;color:{TEXT_MUTED};">km/h</span></div>
            <div class="aw-ribbon-sub">{f24.get('wind_direction_deg', 0.0):.0f}° ({_compass_label(float(f24.get('wind_direction_deg', 0.0)))})</div>
          </div>
        </div>
        """
    )

    t_curve = curves.get("temperature_c", [])
    p_curve = curves.get("precipitation_mm", [])
    t_hi = max(t_curve) if t_curve else f24["temperature_c"]
    t_lo = min(t_curve) if t_curve else f24["temperature_c"]
    rain_24h = sum(p_curve) if p_curve else f24["precipitation_mm"]

    col_news, col_alert = st.columns([1.15, 1.0], gap="medium")
    with col_news:
        with st.container(border=True):
            trig = report_city.get("report_trigger", "daily_schedule").replace("_", " ").title()
            st.html(
                f"""
                <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:10px;">
                  <div class="aw-h2">News-Style Weather Broadcast</div>
                  {_pill_html(trig, ACCENT_CYAN)}
                </div>
                """
            )
            st.markdown(report_city.get("briefing_markdown", "No broadcast report available."))
            aqi_d = [_human_driver_chip(d) for d in report_city.get("aqi_top_drivers", [])]
            tmp_d = [_human_driver_chip(d) for d in report_city.get("temp_top_drivers", [])]
            chips_aqi = "".join(f"<span class='aw-chip'>{html.escape(d)}</span>" for d in aqi_d)
            chips_tmp = "".join(f"<span class='aw-chip'>{html.escape(d)}</span>" for d in tmp_d)
            st.html(
                f"""
                <div class="aw-extremes-strip">
                  <div>
                    <div style="font-size:0.69rem;color:{TEXT_MUTED};">24h Temp Range</div>
                    <div class="aw-mono" style="font-size:0.80rem;font-weight:600;margin-top:2px;white-space:nowrap;">{t_lo:.0f}–{t_hi:.0f}°C</div>
                  </div>
                  <div>
                    <div style="font-size:0.69rem;color:{TEXT_MUTED};">Peak AQI</div>
                    <div class="aw-mono" style="font-size:0.80rem;font-weight:600;color:{aqi_col};margin-top:2px;white-space:nowrap;">{aqi_peak:.0f} AQI</div>
                  </div>
                  <div>
                    <div style="font-size:0.69rem;color:{TEXT_MUTED};">Peak UV</div>
                    <div class="aw-mono" style="font-size:0.80rem;font-weight:600;margin-top:2px;white-space:nowrap;">{uv_peak:.1f} UV</div>
                  </div>
                  <div>
                    <div style="font-size:0.69rem;color:{TEXT_MUTED};">24h Rain Sum</div>
                    <div class="aw-mono" style="font-size:0.80rem;font-weight:600;margin-top:2px;white-space:nowrap;">{rain_24h:.2f} mm</div>
                  </div>
                </div>
                <div style="border-top:1px solid {BORDER_HAIRLINE};margin-top:12px;padding-top:10px;">
                  <div style="font-size:0.74rem;color:{TEXT_MUTED};margin-bottom:6px;">SHAP Model Attribution Cited</div>
                  <div style="font-size:0.75rem;color:{TEXT_MUTED};margin-bottom:4px;">AQI: {chips_aqi or 'N/A'}</div>
                  <div style="font-size:0.75rem;color:{TEXT_MUTED};">Temp: {chips_tmp or 'N/A'}</div>
                </div>
                """
            )

    with col_alert:
        with st.container(border=True):
            st.html(
                f"""
                <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:10px;">
                  <div class="aw-h2">Multi-Audience Safety Alert</div>
                  {_pill_html(sev_lbl, sev_color)}
                </div>
                """
            )
            adv_msg = adata.get("advisory_message", "No active hazards.")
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
                              <div style="font-size:0.77rem;font-weight:600;color:{c};margin-bottom:4px;">{grp}</div>
                              <div style="font-size:0.83rem;color:{TEXT_SECONDARY};line-height:1.5;">{html.escape(aud_sections[grp])}</div>
                            </div>
                            """
                        )
            else:
                st.markdown(adv_msg)

    st.html("<div class='aw-h2' style='margin:16px 0 10px 0;'>24-Hour Trajectory Suite (+1h to +24h UTC)</div>")
    if curves and ts_list:
        aqi_lines = [
            {"yAxis": 101, "name": "Advisory 101", "lineStyle": {"color": ACCENT_AMBER}},
            {"yAxis": 151, "name": "Warning 151", "lineStyle": {"color": ACCENT_TERRA}},
            {"yAxis": 201, "name": "Emergency 201", "lineStyle": {"color": ACCENT_RED}},
        ]
        for row_idx, row_keys in enumerate(
            [["aqi", "temperature_c", "humidity_pct"], ["precipitation_mm", "uv_index", "wind_speed_kmh"]]
        ):
            cols = st.columns(3, gap="small")
            for ui_col, m_key in zip(cols, row_keys):
                lbl, unit, clr = METRIC_META[m_key]
                with ui_col:
                    with st.container(border=True):
                        st.echarts_chart(
                            build_curve_option(
                                ts_list,
                                curves[m_key],
                                obs[m_key],
                                fdata["origin_timestamp_utc"],
                                lbl,
                                unit,
                                clr,
                                mark_lines=aqi_lines if m_key == "aqi" else None,
                            ),
                            width="stretch",
                            height=245,
                            theme=None,
                            key=f"fc_{city_key}_{row_idx}_{m_key}",
                        )

    with st.expander("Champion Model Provenance for This 24h Forecast"):
        used_rows = [
            {
                "Metric": METRIC_META.get(m, (m, "", ""))[0],
                "Champion Model": mdl,
                "24h Forecast": f24.get(m),
                "Unit": METRIC_META.get(m, (m, "", ""))[1],
            }
            for m, mdl in models_used.items()
        ]
        st.dataframe(pd.DataFrame(used_rows), width="stretch", hide_index=True)


def render_agent_ops(latest: dict[str, Any], alerts: dict[str, Any]) -> None:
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
            <h1 class="aw-h1">LangGraph Agent Activity & Failure Audit</h1>
            <div class="aw-sub">Four-node StateGraph telemetry, active multi-city alerts, Groq latency breakdown, and failure/fallback logging persisted to Hopsworks v2.</div>
          </div>
          {_pill_html("0 Live Failures" if not failed_calls else f"{len(failed_calls)} Failure(s)", fail_color)}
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
            <div class="aw-ribbon-sub">504 timeout fallback tested in CI</div>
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

    st.html("<div class='aw-h2' style='margin:6px 0 10px 0;'>Active Hazard Alerts</div>")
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
                "title": {
                    "text": "Groq Call Latency by Node (ms)",
                    "left": 14,
                    "top": 12,
                    "textStyle": {"color": TEXT_PRIMARY, "fontSize": 13, "fontWeight": 600, "fontFamily": "IBM Plex Sans"},
                },
                "tooltip": {
                    "trigger": "axis",
                    "axisPointer": {"type": "shadow"},
                    "backgroundColor": BG_ELEVATED,
                    "borderColor": BORDER_STRONG,
                    "textStyle": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 11},
                },
                "grid": {"left": 124, "right": 26, "top": 48, "bottom": 28},
                "xAxis": {
                    "type": "value",
                    "axisLabel": {"color": TEXT_MUTED, "fontFamily": "IBM Plex Mono", "fontSize": 10},
                    "splitLine": {"lineStyle": {"color": "rgba(255,255,255,0.06)"}},
                },
                "yAxis": {
                    "type": "category",
                    "data": labels[::-1],
                    "axisLabel": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 10.5},
                    "axisTick": {"show": False},
                },
                "series": [
                    {
                        "type": "bar",
                        "barWidth": 15,
                        "data": [
                            {
                                "value": round(float(c["latency_ms"]), 1),
                                "itemStyle": {
                                    "color": ACCENT_CYAN if "alert" in c["agent_name"] else ACCENT_TERRA,
                                    "borderRadius": [0, 4, 4, 0],
                                },
                            }
                            for c in call_logs[::-1]
                        ],
                    }
                ],
            }
            with st.container(border=True):
                st.echarts_chart(lat_opt, width="stretch", height=245, theme=None, key="agent_lat_chart")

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
                    "multi-audience safety & broadcast templates. Continuously tested via simulated HTTP 504 "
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
                    "Timestamp (UTC)": _fmt_utc(c["timestamp"], short=True),
                }
                for c in call_logs
            ]
        )
        st.dataframe(
            log_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Latency (ms)": st.column_config.ProgressColumn(
                    "Latency (ms)", format="%.0f ms", min_value=0, max_value=2000
                ),
                "Tokens": st.column_config.NumberColumn("Tokens", format="%d"),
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


def render_model_tournament(city_key: str, display_name: str, tournament: dict[str, Any]) -> None:
    city_tour = tournament.get("cities", {}).get(city_key, {})
    if not city_tour:
        st.info("No tournament benchmark summary found for this city.")
        return

    splits = city_tour["split_sizes"]
    st.html(
        f"""
        <div class="aw-section-head">
          <div>
            <h1 class="aw-h1">{display_name} Model Tournament</h1>
            <div class="aw-sub">Chronological 70 / 15 / 15 benchmark across SARIMAX, Ridge, Random Forest, LightGBM, and PyTorch LSTM vs. 24h persistence.</div>
          </div>
          <div class="aw-mono" style="font-size:0.78rem;color:{TEXT_MUTED};white-space:nowrap;">{city_tour.get('total_rows', 0):,} rows · {city_tour.get('feature_count', 0)} features</div>
        </div>
        <div class="aw-ribbon">
          <div class="aw-ribbon-cell">
            <div class="aw-ribbon-label">Mean Validation Skill</div>
            <div class="aw-ribbon-val" style="color:{ACCENT_GREEN};">+{city_tour.get('mean_val_skill_pct', 0):.2f}%</div>
            <div class="aw-ribbon-sub">vs. 24h persistence baseline</div>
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
                "Metric": METRIC_META.get(m_name, (m_name, "", ""))[0],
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
            "title": {
                "text": "Test RMSE Skill Over 24h Persistence (%)",
                "left": 14,
                "top": 12,
                "textStyle": {"color": TEXT_PRIMARY, "fontSize": 13, "fontWeight": 600, "fontFamily": "IBM Plex Sans"},
            },
            "tooltip": {
                "trigger": "axis",
                "axisPointer": {"type": "shadow"},
                "backgroundColor": BG_ELEVATED,
                "borderColor": BORDER_STRONG,
                "textStyle": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 11},
            },
            "grid": {"left": 120, "right": 26, "top": 48, "bottom": 28},
            "xAxis": {
                "type": "value",
                "axisLabel": {"color": TEXT_MUTED, "fontSize": 10, "fontFamily": "IBM Plex Mono", "formatter": "{value}%"},
                "splitLine": {"lineStyle": {"color": "rgba(255,255,255,0.06)"}},
            },
            "yAxis": {
                "type": "category",
                "data": sorted_skill["Metric"].tolist(),
                "axisLabel": {"color": TEXT_PRIMARY, "fontSize": 11, "fontFamily": "IBM Plex Sans"},
                "axisLine": {"show": False},
                "axisTick": {"show": False},
            },
            "series": [
                {
                    "type": "bar",
                    "barWidth": 15,
                    "data": [
                        {
                            "value": round(float(v), 2),
                            "itemStyle": {
                                "color": ACCENT_GREEN if v >= 0 else ACCENT_RED,
                                "borderRadius": [0, 4, 4, 0] if v >= 0 else [4, 0, 0, 4],
                            },
                        }
                        for v in sorted_skill["Skill (%)"].tolist()
                    ],
                }
            ],
        }
        with st.container(border=True):
            st.echarts_chart(skill_opt, width="stretch", height=320, theme=None, key=f"skill_{city_key}")

    with col_donut:
        fam_palette = [ACCENT_CYAN, ACCENT_TERRA, ACCENT_GREEN, ACCENT_AMBER, ACCENT_BLUE]
        total_targets = sum(fam_counts.values())
        donut_opt = {
            "backgroundColor": BG_PANEL,
            "title": [
                {
                    "text": "Champion Wins by Model Family",
                    "left": 14,
                    "top": 12,
                    "textStyle": {"color": TEXT_PRIMARY, "fontSize": 13, "fontWeight": 600, "fontFamily": "IBM Plex Sans"},
                },
                {
                    "text": str(total_targets),
                    "subtext": "Targets",
                    "left": "center",
                    "top": "38%",
                    "itemGap": 2,
                    "textStyle": {"color": TEXT_PRIMARY, "fontSize": 24, "fontWeight": 700, "fontFamily": "IBM Plex Mono"},
                    "subtextStyle": {"color": TEXT_MUTED, "fontSize": 11, "fontFamily": "IBM Plex Sans"},
                },
            ],
            "tooltip": {
                "trigger": "item",
                "formatter": "{b}: <b>{c}</b> ({d}%)",
                "backgroundColor": BG_ELEVATED,
                "borderColor": BORDER_STRONG,
                "textStyle": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 11},
            },
            "legend": {
                "bottom": 8,
                "left": "center",
                "itemWidth": 12,
                "itemHeight": 8,
                "textStyle": {"color": TEXT_SECONDARY, "fontSize": 10.5, "fontFamily": "IBM Plex Sans"},
            },
            "color": fam_palette,
            "series": [
                {
                    "name": "Champions",
                    "type": "pie",
                    "radius": ["45%", "70%"],
                    "center": ["50%", "45%"],
                    "itemStyle": {"borderRadius": 5, "borderColor": BG_PANEL, "borderWidth": 2.5},
                    "label": {
                        "show": True,
                        "position": "inside",
                        "formatter": "{c}",
                        "color": "#070A0F",
                        "fontWeight": 700,
                        "fontSize": 12,
                        "fontFamily": "IBM Plex Mono",
                    },
                    "labelLine": {"show": False},
                    "data": [{"name": k, "value": v} for k, v in fam_counts.items()],
                }
            ],
        }
        with st.container(border=True):
            st.echarts_chart(donut_opt, width="stretch", height=320, theme=None, key=f"donut_{city_key}")

    st.html("<div class='aw-h2' style='margin:10px 0 8px 0;'>Promoted Champion Models (All 9 Forecast Targets)</div>")
    st.dataframe(
        champ_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Test RMSE": st.column_config.NumberColumn("Test RMSE", format="%.3f"),
            "Baseline RMSE": st.column_config.NumberColumn("Baseline RMSE", format="%.3f"),
            "Skill (%)": st.column_config.NumberColumn("Skill (%)", format="%+.2f%%"),
            "Test MAE": st.column_config.NumberColumn("Test MAE", format="%.3f"),
            "Test R²": st.column_config.NumberColumn("Test R²", format="%.3f"),
        },
    )

    st.html("<div class='aw-h2' style='margin:14px 0 8px 0;'>Head-to-Head Family Comparison</div>")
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
            {
                "Model": k,
                "Family": FAMILY_LABELS.get(v["family"], v["family"]),
                "Val RMSE": float(v["val"]["rmse"]),
                "Test RMSE": float(v["test"]["rmse"]),
                "Test MAE": float(v["test"]["mae"]),
                "Test R²": float(v["test"]["r2"]),
            }
            for k, v in cands.items()
        ]
    ).sort_values("Val RMSE")

    unit_lbl = city_tour["metrics"][sel_metric]["unit"]
    cmp_opt = {
        "backgroundColor": BG_PANEL,
        "title": {
            "text": f"{METRIC_META.get(sel_metric, (sel_metric, '', ''))[0]} RMSE ({unit_lbl})",
            "left": 14,
            "top": 12,
            "textStyle": {"color": TEXT_PRIMARY, "fontSize": 13, "fontWeight": 600, "fontFamily": "IBM Plex Sans"},
        },
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"},
            "backgroundColor": BG_ELEVATED,
            "borderColor": BORDER_STRONG,
            "textStyle": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 12},
        },
        "legend": {
            "top": 12,
            "right": 18,
            "textStyle": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Sans"},
        },
        "grid": {"left": 56, "right": 22, "top": 56, "bottom": 34},
        "xAxis": {
            "type": "category",
            "data": cand_df["Model"].tolist(),
            "axisLabel": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 11, "interval": 0},
            "axisLine": {"lineStyle": {"color": "rgba(255,255,255,0.12)"}},
        },
        "yAxis": {
            "type": "value",
            "axisLabel": {"color": TEXT_MUTED, "fontFamily": "IBM Plex Mono", "fontSize": 11},
            "splitLine": {"lineStyle": {"color": "rgba(255,255,255,0.06)"}},
        },
        "series": [
            {
                "name": "Validation RMSE",
                "type": "bar",
                "barMaxWidth": 34,
                "itemStyle": {"color": ACCENT_CYAN, "borderRadius": [4, 4, 0, 0]},
                "data": cand_df["Val RMSE"].tolist(),
            },
            {
                "name": "Test RMSE",
                "type": "bar",
                "barMaxWidth": 34,
                "itemStyle": {"color": ACCENT_TERRA, "borderRadius": [4, 4, 0, 0]},
                "data": cand_df["Test RMSE"].tolist(),
            },
        ],
    }
    with st.container(border=True):
        st.echarts_chart(cmp_opt, width="stretch", height=310, theme=None, key=f"cmp_{city_key}_{sel_metric}")
    st.dataframe(
        cand_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Val RMSE": st.column_config.NumberColumn("Val RMSE", format="%.4f"),
            "Test RMSE": st.column_config.NumberColumn("Test RMSE", format="%.4f"),
            "Test MAE": st.column_config.NumberColumn("Test MAE", format="%.4f"),
            "Test R²": st.column_config.NumberColumn("Test R²", format="%.4f"),
        },
    )


def render_explainability(
    city_key: str,
    display_name: str,
    explains: list[dict[str, Any]],
    tournament: dict[str, Any],
) -> None:
    city_explains = [r for r in explains if r.get("city") == city_key]
    if not city_explains:
        st.info("No SHAP/LIME explainability records available for this city.")
        return

    st.html(
        f"""
        <div class="aw-section-head">
          <div>
            <h1 class="aw-h1">{display_name} Model Explainability</h1>
            <div class="aw-sub">Interactive SHAP feature attribution paired with local LIME surrogate decision rules for every promoted champion.</div>
          </div>
        </div>
        """
    )

    metric_opts = [r["metric"] for r in city_explains]
    exp_metric = _stable_segmented(
        "Target Metric",
        options=metric_opts,
        state_key=f"explain_metric_{city_key}",
        default_val=metric_opts[0],
        format_func=lambda m: METRIC_META.get(m, (m, "", ""))[0],
    )

    rec = next(r for r in city_explains if r["metric"] == exp_metric)
    tour_champ = (
        tournament.get("cities", {})
        .get(city_key, {})
        .get("metrics", {})
        .get(exp_metric, {})
        .get("champion_model", "")
    )
    model_lbl = rec.get("champion_model") or rec.get("champion") or rec.get("model_name") or tour_champ or "champion"
    shap_drivers = rec.get("shap_latest_drivers", [])
    lime_rules = rec.get("lime_latest_rules", [])

    col_shap, col_lime = st.columns(2, gap="medium")
    with col_shap:
        if shap_drivers:
            sdf = pd.DataFrame(shap_drivers).iloc[::-1]
            shap_labels = [_human_feature(f) for f in sdf["feature"].tolist()]
            shap_opt = {
                "backgroundColor": BG_PANEL,
                "title": {
                    "text": f"Local SHAP Attribution ({model_lbl})",
                    "subtext": "Terracotta raises forecast · Cyan lowers forecast",
                    "left": 14,
                    "top": 10,
                    "textStyle": {"color": TEXT_PRIMARY, "fontSize": 13, "fontWeight": 600, "fontFamily": "IBM Plex Sans"},
                    "subtextStyle": {"color": TEXT_MUTED, "fontSize": 11},
                },
                "tooltip": {
                    "trigger": "axis",
                    "axisPointer": {"type": "shadow"},
                    "backgroundColor": BG_ELEVATED,
                    "borderColor": BORDER_STRONG,
                    "textStyle": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 11},
                },
                "grid": {"left": 148, "right": 24, "top": 62, "bottom": 28},
                "xAxis": {
                    "type": "value",
                    "axisLabel": {"color": TEXT_MUTED, "fontFamily": "IBM Plex Mono", "fontSize": 10},
                    "splitLine": {"lineStyle": {"color": "rgba(255,255,255,0.06)"}},
                },
                "yAxis": {
                    "type": "category",
                    "data": shap_labels,
                    "axisLabel": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Sans", "fontSize": 11},
                    "axisTick": {"show": False},
                },
                "series": [
                    {
                        "type": "bar",
                        "barWidth": 15,
                        "data": [
                            {
                                "value": round(float(v), 4),
                                "itemStyle": {
                                    "color": ACCENT_TERRA if v >= 0 else ACCENT_CYAN,
                                    "borderRadius": [0, 4, 4, 0] if v >= 0 else [4, 0, 0, 4],
                                },
                            }
                            for v in sdf["shap_value"].tolist()
                        ],
                    }
                ],
            }
            with st.container(border=True):
                st.echarts_chart(shap_opt, width="stretch", height=340, theme=None, key=f"shap_{city_key}_{exp_metric}")

    with col_lime:
        if lime_rules:
            ldf = pd.DataFrame(lime_rules).iloc[::-1]
            pretty_rules = [_human_rule(r) for r in ldf["rule"].tolist()]
            short_rules = [r if len(r) <= 26 else (r[:25] + "…") for r in pretty_rules]
            lime_opt = {
                "backgroundColor": BG_PANEL,
                "title": {
                    "text": "Local LIME Surrogate Rules",
                    "subtext": "Perturbation-fitted local linear feature weights",
                    "left": 14,
                    "top": 10,
                    "textStyle": {"color": TEXT_PRIMARY, "fontSize": 13, "fontWeight": 600, "fontFamily": "IBM Plex Sans"},
                    "subtextStyle": {"color": TEXT_MUTED, "fontSize": 11},
                },
                "tooltip": {
                    "trigger": "axis",
                    "axisPointer": {"type": "shadow"},
                    "backgroundColor": BG_ELEVATED,
                    "borderColor": BORDER_STRONG,
                    "textStyle": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 11},
                },
                "grid": {"left": 182, "right": 24, "top": 62, "bottom": 28},
                "xAxis": {
                    "type": "value",
                    "axisLabel": {"color": TEXT_MUTED, "fontFamily": "IBM Plex Mono", "fontSize": 10},
                    "splitLine": {"lineStyle": {"color": "rgba(255,255,255,0.06)"}},
                },
                "yAxis": {
                    "type": "category",
                    "data": short_rules,
                    "axisLabel": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 10.5},
                    "axisTick": {"show": False},
                },
                "series": [
                    {
                        "type": "bar",
                        "barWidth": 15,
                        "data": [
                            {
                                "value": round(float(v), 4),
                                "itemStyle": {
                                    "color": ACCENT_AMBER if v >= 0 else ACCENT_GREEN,
                                    "borderRadius": [0, 4, 4, 0] if v >= 0 else [4, 0, 0, 4],
                                },
                            }
                            for v in ldf["weight"].tolist()
                        ],
                    }
                ],
            }
            with st.container(border=True):
                st.echarts_chart(lime_opt, width="stretch", height=340, theme=None, key=f"lime_{city_key}_{exp_metric}")

    t1, t2 = st.columns(2, gap="medium")
    with t1:
        st.html("<div class='aw-h2' style='margin:8px 0 6px 0;'>SHAP Feature Contributions</div>")
        if shap_drivers:
            sdf_tbl = pd.DataFrame(
                [
                    {
                        "Feature": _human_feature(d["feature"]),
                        "SHAP": float(d["shap_value"]),
                        "Value": float(d["feature_value"]),
                        "Dir": "↑" if float(d["shap_value"]) >= 0 else "↓",
                    }
                    for d in shap_drivers
                ]
            )
            st.dataframe(
                sdf_tbl,
                width="stretch",
                hide_index=True,
                column_config={
                    "Feature": st.column_config.TextColumn("Feature"),
                    "SHAP": st.column_config.NumberColumn("SHAP", format="%+.3f", width="small"),
                    "Value": st.column_config.NumberColumn("Value", format="%.2f", width="small"),
                    "Dir": st.column_config.TextColumn("Dir", width="small"),
                },
            )
    with t2:
        st.html("<div class='aw-h2' style='margin:8px 0 6px 0;'>Full LIME Decision Rules</div>")
        if lime_rules:
            ldf_tbl = pd.DataFrame(
                [{"Decision Rule": _human_rule(r["rule"]), "Weight": float(r["weight"])} for r in lime_rules]
            )
            st.dataframe(
                ldf_tbl,
                width="stretch",
                hide_index=True,
                column_config={
                    "Decision Rule": st.column_config.TextColumn("Decision Rule", width="large"),
                    "Weight": st.column_config.NumberColumn("Weight", format="%+.4f", width="small"),
                },
            )

    chart_file = EXPLAIN_DIR / rec["chart_file"] if rec.get("chart_file") else None
    if chart_file and chart_file.exists():
        with st.expander("Global Mean |SHAP| + Local Attribution Report Plate (High-DPI PNG)"):
            st.image(str(chart_file), width="stretch")


def render_drift_and_eda(
    city_key: str,
    display_name: str,
    ddata: dict[str, Any],
    all_drift_events: list[dict[str, Any]],
    eda_summary: dict[str, Any],
) -> None:
    dd = ddata.get("data_drift", {})
    md = ddata.get("model_drift", {})
    dd_col, dd_lbl = DRIFT_META.get(dd.get("status", ""), (TEXT_MUTED, dd.get("status", "Unknown")))
    md_col, md_lbl = DRIFT_META.get(md.get("status", ""), (TEXT_MUTED, md.get("status", "Unknown")))
    retrain = bool(ddata.get("retrain_recommended", False))

    st.html(
        f"""
        <div class="aw-section-head">
          <div>
            <h1 class="aw-h1">{display_name} Drift Monitor & EDA Archive</h1>
            <div class="aw-sub">Seasonally matched DOY ±30d reference ({dd.get('reference_rows', 0):,} historical hours) with Laplace-smoothed PSI, KS tests, and 2-year pre-modeling EDA.</div>
          </div>
          {_pill_html("Retrain Gate: Dispatch" if retrain else "Retrain Gate: Hold", ACCENT_AMBER if retrain else ACCENT_GREEN)}
        </div>
        <div class="aw-ribbon">
          <div class="aw-ribbon-cell">
            <div class="aw-ribbon-label">Data Drift Status</div>
            <div class="aw-ribbon-val" style="color:{dd_col};">{dd_lbl}</div>
            <div class="aw-ribbon-sub">Laplace-smoothed PSI + KS</div>
          </div>
          <div class="aw-ribbon-cell">
            <div class="aw-ribbon-label">Peak Seasonal PSI</div>
            <div class="aw-ribbon-val">{dd.get('max_psi', 0.0):.4f}</div>
            <div class="aw-ribbon-sub">Warn ≥ 0.20 · Crit ≥ 0.35</div>
          </div>
          <div class="aw-ribbon-cell">
            <div class="aw-ribbon-label">Model Drift Status</div>
            <div class="aw-ribbon-val" style="color:{md_col};">{md_lbl}</div>
            <div class="aw-ribbon-sub">{md.get('realized_pairs', 0)} mature 24h pairs</div>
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
        sorted_items = sorted(checks.items(), key=lambda kv: float(kv[1]["psi"]))
        labels = [_human_feature(k) for k, _ in sorted_items]
        vals = [round(float(v["psi"]), 4) for _, v in sorted_items]
        psi_opt = {
            "backgroundColor": BG_PANEL,
            "title": {
                "text": f"Seasonal PSI by Feature ({display_name})",
                "subtext": "Dashed lines: 0.20 Warning · 0.35 Critical",
                "left": 14,
                "top": 10,
                "textStyle": {"color": TEXT_PRIMARY, "fontSize": 13, "fontWeight": 600, "fontFamily": "IBM Plex Sans"},
                "subtextStyle": {"color": TEXT_MUTED, "fontSize": 11},
            },
            "tooltip": {
                "trigger": "axis",
                "axisPointer": {"type": "shadow"},
                "backgroundColor": BG_ELEVATED,
                "borderColor": BORDER_STRONG,
                "textStyle": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Mono", "fontSize": 11},
            },
            "grid": {"left": 118, "right": 26, "top": 78, "bottom": 28},
            "xAxis": {
                "type": "value",
                "splitNumber": 3,
                "axisLabel": {"color": TEXT_MUTED, "fontFamily": "IBM Plex Mono", "fontSize": 10.5},
                "splitLine": {"lineStyle": {"color": "rgba(255,255,255,0.06)"}},
            },
            "yAxis": {
                "type": "category",
                "data": labels,
                "axisLabel": {"color": TEXT_PRIMARY, "fontFamily": "IBM Plex Sans", "fontSize": 11.5},
                "axisTick": {"show": False},
            },
            "series": [
                {
                    "name": "PSI",
                    "type": "bar",
                    "barWidth": 18,
                    "data": [
                        {
                            "value": v,
                            "itemStyle": {
                                "color": ACCENT_RED if v >= 0.35 else (ACCENT_AMBER if v >= 0.20 else ACCENT_GREEN),
                                "borderRadius": [0, 4, 4, 0],
                            },
                        }
                        for v in vals
                    ],
                    "markLine": {
                        "silent": True,
                        "symbol": "none",
                        "lineStyle": {"type": "dashed", "width": 1.3},
                        "data": [
                            {
                                "xAxis": 0.20,
                                "name": "Warn",
                                "lineStyle": {"color": ACCENT_AMBER},
                                "label": {
                                    "color": ACCENT_AMBER,
                                    "fontSize": 10,
                                    "fontFamily": "IBM Plex Mono",
                                    "align": "right",
                                    "padding": [0, 4, 0, 0],
                                    "distance": 6,
                                    "formatter": "0.20",
                                },
                            },
                            {
                                "xAxis": 0.35,
                                "name": "Crit",
                                "lineStyle": {"color": ACCENT_RED},
                                "label": {
                                    "color": ACCENT_RED,
                                    "fontSize": 10,
                                    "fontFamily": "IBM Plex Mono",
                                    "align": "left",
                                    "padding": [0, 0, 0, 4],
                                    "distance": 6,
                                    "formatter": "0.35",
                                },
                            },
                        ],
                    },
                }
            ],
        }
        col_g, col_t = st.columns([0.96, 1.34], gap="medium")
        with col_g:
            with st.container(border=True):
                st.echarts_chart(psi_opt, width="stretch", height=275, theme=None, key=f"psi_{city_key}")
        with col_t:
            chk_df = pd.DataFrame(
                [
                    {
                        "Feature": _human_feature(k),
                        "PSI": float(v["psi"]),
                        "KS Stat": float(v["ks_stat"]),
                        "Ref Mean": float(v["ref_mean"]),
                        "7d Mean": float(v["recent_mean"]),
                        "Status": "Drifted" if v["drifted"] else "Healthy",
                    }
                    for k, v in checks.items()
                ]
            )
            st.html("<div class='aw-h2' style='margin-bottom:8px;'>Covariate Shift Diagnostics</div>")
            st.dataframe(
                chk_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "PSI": st.column_config.ProgressColumn("PSI", format="%.3f", min_value=0.0, max_value=2.0),
                    "KS Stat": st.column_config.NumberColumn("KS Stat", format="%.3f"),
                    "Ref Mean": st.column_config.NumberColumn("Ref Mean", format="%.2f"),
                    "7d Mean": st.column_config.NumberColumn("7d Mean", format="%.2f"),
                },
            )

    if all_drift_events:
        st.html("<div class='aw-h2' style='margin:14px 0 8px 0;'>Granular Drift Event Log (Hopsworks drift_logs v2)</div>")
        scope = _stable_segmented(
            "Event Scope",
            options=["Selected City", "All Cities"],
            state_key="drift_event_scope",
            default_val="Selected City",
        )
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
                "Score": st.column_config.NumberColumn("Score", format="%.4f"),
                "Threshold": st.column_config.NumberColumn("Threshold", format="%.2f"),
            },
        )

    st.divider()
    st.html("<div class='aw-h2' style='margin-bottom:6px;'>Two-Year Exploratory Data Analysis & Imputation Peak Audit</div>")
    if eda_summary.get("hardest_metric_analysis"):
        acf_map = eda_summary["hardest_metric_analysis"].get("mean_acf_24h_by_metric", {})
        chips = "".join(f"<span class='aw-chip'>{_human_feature(k)}: {v:.3f}</span>" for k, v in acf_map.items())
        st.html(f"<div style='margin-bottom:10px;font-size:0.8rem;color:{TEXT_MUTED};'>24h Predictability Ranking (Mean ACF 24h): {chips}</div>")

    plate_titles = [p[0] for p in EDA_PLATES]
    chosen_plate = _stable_segmented(
        "EDA Plate",
        options=plate_titles,
        state_key="eda_plate_choice",
        default_val=plate_titles[0],
    )
    _, fname, desc = next(p for p in EDA_PLATES if p[0] == chosen_plate)
    fpath = EDA_DIR / fname
    with st.container(border=True):
        st.caption(desc)
        if fpath.exists():
            st.image(str(fpath), width="stretch")
        else:
            st.warning(f"EDA figure not found: `{fname}`")


def render_sidebar(
    city_keys: list[str],
    forecasts: dict[str, Any],
    alerts: dict[str, Any],
    latest: dict[str, Any],
    data_src: str,
) -> str:
    """Zero-scroll compact mission-control sidebar."""
    with st.sidebar:
        src_label = "Live Branch" if data_src == "live-data" else "Local Snapshot"
        src_color = ACCENT_GREEN if data_src == "live-data" else ACCENT_CYAN

        st.html(
            f"""
            <div class="aw-sb-head">
              <div style="display:flex;align-items:center;gap:9px;">
                {_svg_brand_mark()}
                <span style="font-size:1.22rem;font-weight:700;letter-spacing:-0.03em;color:{TEXT_PRIMARY};">AgentWeather</span>
              </div>
              <div class="aw-mono" style="display:flex;align-items:center;gap:6px;margin-top:6px;font-size:0.69rem;color:{TEXT_MUTED};">
                <span class="aw-dot" style="background:{src_color};"></span>
                <span style="color:{TEXT_SECONDARY};">{src_label}</span>
                <span>·</span>
                <span>{_fmt_utc(latest.get('run_started_utc'), short=True).replace(' UTC', 'Z')}</span>
              </div>
            </div>
            <div class="aw-sb-label">Station</div>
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

            bg = "rgba(56, 189, 248, 0.09)" if is_active else "transparent"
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
        target_short = _fmt_utc(forecasts[city_key].get("target_timestamp_utc"), short=True).replace(" UTC", "Z")

        st.html(
            f"""
            <div class="aw-sb-list">{''.join(rows_html)}</div>
            <div class="aw-sb-label">System</div>
            <div class="aw-sb-grid">
              <div class="aw-sb-cell">
                <div style="font-size:0.64rem;color:{TEXT_MUTED};">Forecast +24h</div>
                <div class="aw-mono" style="font-size:0.73rem;font-weight:600;color:{TEXT_PRIMARY};margin-top:2px;">{target_short}</div>
              </div>
              <div class="aw-sb-cell">
                <div style="font-size:0.64rem;color:{TEXT_MUTED};">LangGraph</div>
                <div class="aw-mono" style="font-size:0.73rem;font-weight:600;color:{agent_clr};margin-top:2px;">{len(call_logs)-len(failed_calls)}/{len(call_logs)} OK</div>
              </div>
              <div class="aw-sb-cell">
                <div style="font-size:0.64rem;color:{TEXT_MUTED};">Hopsworks</div>
                <div class="aw-mono" style="font-size:0.73rem;font-weight:600;color:{ACCENT_CYAN};margin-top:2px;">5 FGs · 3 Reg</div>
              </div>
              <div class="aw-sb-cell">
                <div style="font-size:0.64rem;color:{TEXT_MUTED};">Drift Gate</div>
                <div class="aw-mono" style="font-size:0.73rem;font-weight:600;color:{retrain_clr};margin-top:2px;">{'Dispatch' if retrain_on else 'Hold'}</div>
              </div>
            </div>
            """
        )

        if st.button("↻ Refresh Snapshot", width="stretch"):
            load_artifact_json.clear()
            st.rerun()

    return city_key


def main() -> None:
    inject_theme_css()

    latest, data_src = load_artifact_json("latest_run.json", AGENTS_SNAPSHOT)
    tournament, _ = load_artifact_json("tournament_summary.json", TOURNAMENT_PATH)
    explains, _ = load_artifact_json("explainability_summary.json", EXPLAIN_DIR / "explainability_summary.json")
    eda_summary, _ = load_artifact_json("eda_summary.json", EDA_DIR / "eda_summary.json")

    if not latest:
        st.error("Missing `latest_run.json`. Run `python scripts/run_agents.py` first.")
        return

    tournament = tournament or {}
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
    adata = alerts.get(city_key, {})
    ddata = drift.get(city_key, {})
    report_city = reports.get("cities", {}).get(city_key, {})

    if active_view == "Overview":
        render_overview(forecasts, alerts, drift, latest)
    elif active_view == "Forecast & Broadcast":
        render_forecast_and_broadcast(city_key, fdata, adata, report_city)
    elif active_view == "Agent Ops":
        render_agent_ops(latest, alerts)
    elif active_view == "Model Tournament":
        render_model_tournament(city_key, fdata["display_name"], tournament)
    elif active_view == "SHAP & LIME":
        render_explainability(city_key, fdata["display_name"], explains, tournament)
    elif active_view == "Drift & EDA":
        render_drift_and_eda(city_key, fdata["display_name"], ddata, all_drift_events, eda_summary)


if __name__ == "__main__":
    main()