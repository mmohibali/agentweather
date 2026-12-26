from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from agentweather.agents.llm import GroqLLMClient


def _fmt_utc(iso_str: str) -> str:
    try:
        return datetime.fromisoformat(iso_str).strftime("%d %b %Y, %H:%M UTC")
    except Exception:
        return iso_str


def _load_top_drivers(explain_path: Path) -> dict[tuple[str, str], list[str]]:
    """Index top-3 latest SHAP drivers per (city, metric) from saved explainability summary."""
    if not explain_path.exists():
        return {}
    try:
        records = json.loads(explain_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    out: dict[tuple[str, str], list[str]] = {}
    for rec in records:
        key = (rec.get("city", ""), rec.get("metric", ""))
        drivers = rec.get("shap_latest_drivers", [])[:3]
        out[key] = [
            f"{d['feature']} ({'+' if d['shap_value'] >= 0 else ''}{d['shap_value']:.2f})"
            for d in drivers
        ]
    return out


def _deterministic_city_report(
    fdata: dict[str, Any],
    adata: dict[str, Any],
    ddata: dict[str, Any],
    aqi_drivers: list[str],
    temp_drivers: list[str],
) -> str:
    obs = fdata["current_observation"]
    f24 = fdata["forecast_24h"]
    start_fmt = _fmt_utc(obs["timestamp_utc"])
    target_fmt = _fmt_utc(fdata["target_timestamp_utc"])
    aqi_txt = ", ".join(aqi_drivers) if aqi_drivers else "recent particulate persistence"
    temp_txt = ", ".join(temp_drivers) if temp_drivers else "diurnal temperature inertia"
    sev = adata.get("max_severity", "NONE")
    return (
        f"**{fdata['display_name'].upper()} WEATHER DESK — 24-Hour Broadcast ({start_fmt} to {target_fmt})**\n\n"
        f"{fdata['display_name']} heads into the next 24 hours under a **{sev}** safety status. "
        f"Air quality is projected to move from **{obs['aqi']:.0f}** to **{f24['aqi']:.0f} US AQI**, "
        f"while temperatures shift from **{obs['temperature_c']:.1f}°C** to **{f24['temperature_c']:.1f}°C** "
        f"with relative humidity near **{f24['humidity_pct']:.0f}%**. "
        f"Rain chances remain at **{f24['rain_probability_pct']:.1f}%** ({f24['precipitation_mm']:.2f} mm/h), "
        f"UV index holds near **{f24['uv_index']:.1f}**, and winds blow at **{f24['wind_speed_kmh']:.1f} km/h** "
        f"from **{f24['wind_direction_deg']:.0f}°**.\n\n"
        f"Behind the forecast, SHAP attribution points to {aqi_txt} as the primary air-quality drivers "
        f"and {temp_txt} steering temperature. Drift monitoring currently reads `{ddata['data_drift']['status']}` "
        f"(max PSI {ddata['data_drift']['max_psi']})."
    )


def run_report_agent(
    forecasts: dict[str, Any],
    alerts: dict[str, Any],
    drift: dict[str, Any],
    explain_summary_path: Path,
    llm_client: GroqLLMClient,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Generate news-style broadcast weather reports per city + cross-city executive bulletin with fallback."""
    driver_index = _load_top_drivers(explain_summary_path)
    city_reports: dict[str, Any] = {}
    call_logs: list[dict[str, Any]] = []

    system_prompt = (
        "You are a broadcast meteorologist writing a crisp, news-style 24-hour weather bulletin (110-150 words) "
        "in 2 short paragraphs with a bold dateline headline. Write in polished broadcast prose—not a bullet list. "
        "Cover all six metrics (AQI, temperature, precipitation/rain chance, humidity, UV index, wind speed & direction), "
        "mention active hazard alerts if any, and weave in the top SHAP model drivers naturally. "
        "Use ONLY the exact dates and numbers provided; NEVER alter timestamps or invent measurements."
    )

    for city_key, fdata in forecasts.items():
        adata = alerts.get(city_key, {"max_severity": "NONE", "active_alert_count": 0, "advisory_message": ""})
        ddata = drift.get(
            city_key,
            {"data_drift": {"status": "UNKNOWN", "max_psi": 0.0}, "retrain_recommended": False},
        )
        aqi_drivers = driver_index.get((city_key, "aqi"), [])
        temp_drivers = driver_index.get((city_key, "temperature_c"), [])

        fallback_md = _deterministic_city_report(fdata, adata, ddata, aqi_drivers, temp_drivers)
        report_trigger = "alert_triggered" if adata.get("active_alert_count", 0) > 0 else "daily_schedule"

        obs = fdata["current_observation"]
        f24 = fdata["forecast_24h"]
        start_fmt = _fmt_utc(obs["timestamp_utc"])
        end_fmt = _fmt_utc(fdata["target_timestamp_utc"])
        user_prompt = (
            f"City: {fdata['display_name']}\n"
            f"Forecast Window: {start_fmt} -> {end_fmt}\n"
            f"Current ({start_fmt}): AQI={obs['aqi']}, Temp={obs['temperature_c']}°C, "
            f"Humidity={obs['humidity_pct']}%, Wind={obs['wind_speed_kmh']} km/h @ {obs['wind_direction_deg']}°, UV={obs['uv_index']}\n"
            f"24h Forecast ({end_fmt}): AQI={f24['aqi']}, Temp={f24['temperature_c']}°C, "
            f"Humidity={f24['humidity_pct']}%, RainProb={f24['rain_probability_pct']}%, Precip={f24['precipitation_mm']} mm/h, "
            f"Wind={f24['wind_speed_kmh']} km/h @ {f24['wind_direction_deg']}°, UV={f24['uv_index']}\n"
            f"Top SHAP Drivers (AQI): {', '.join(aqi_drivers) or 'N/A'}\n"
            f"Top SHAP Drivers (Temp): {', '.join(temp_drivers) or 'N/A'}\n"
            f"Alert Severity: {adata['max_severity']} ({adata['active_alert_count']} triggers)\n"
            f"Drift Status: {ddata['data_drift']['status']} (max PSI={ddata['data_drift']['max_psi']}, retrain={ddata['retrain_recommended']})\n"
            "Write the news-style 2-paragraph weather bulletin now."
        )

        res = llm_client.invoke_with_fallback(
            agent_name="report_agent",
            city=city_key,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            fallback_text=fallback_md,
            temperature=0.25,
            max_tokens=360,
        )
        call_logs.append(res.to_log_dict())

        city_reports[city_key] = {
            "city": city_key,
            "report_trigger": report_trigger,
            "briefing_markdown": res.response_text,
            "fallback_used": res.fallback_used,
            "aqi_top_drivers": aqi_drivers,
            "temp_top_drivers": temp_drivers,
        }

    exec_lines = []
    for city_key, fdata in forecasts.items():
        f24 = fdata["forecast_24h"]
        sev = alerts.get(city_key, {}).get("max_severity", "NONE")
        exec_lines.append(
            f"- **{fdata['display_name']}:** AQI {f24['aqi']:.0f} | Temp {f24['temperature_c']:.1f}°C | "
            f"Rain {f24['rain_probability_pct']:.0f}% | Alert: **{sev}**"
        )

    return {
        "executive_summary_markdown": "\n".join(exec_lines),
        "cities": city_reports,
    }, call_logs