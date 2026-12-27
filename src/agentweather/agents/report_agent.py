from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from agentweather.agents.llm import GroqLLMClient


def _fmt_local_time(iso_str: str, tz_name: str = "UTC") -> str:
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        try:
            local_dt = dt.astimezone(ZoneInfo(tz_name))
            return local_dt.strftime("%d %b %Y, %I:%M %p %Z")
        except Exception:
            return dt.strftime("%d %b %Y, %H:%M UTC")
    except Exception:
        return iso_str


def _compass(deg: float) -> str:
    dirs = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"]
    return dirs[int(((deg % 360.0) + 22.5) // 45.0) % 8]


def _aqi_epa_tier(aqi: float) -> str:
    """Official US EPA AQI category so the LLM never mislabels health risk bands."""
    if aqi <= 50:
        return "Good"
    if aqi <= 100:
        return "Moderate"
    if aqi <= 150:
        return "Unhealthy for Sensitive Groups"
    if aqi <= 200:
        return "Unhealthy"
    if aqi <= 300:
        return "Very Unhealthy"
    return "Hazardous"


def _humanize_driver_phrase(raw_driver: str) -> str:
    """Translate raw SHAP feature chip like 'doy_cos (+13.61)' into plain meteorological English."""
    m = re.match(r"^([a-zA-Z0-9_]+)\s*\(([+-]?[0-9.]+)\)$", raw_driver.strip())
    feat = m.group(1) if m else raw_driver.strip()
    is_up = (float(m.group(2)) >= 0.0) if m else True

    if feat.startswith("pm2_5") or feat.startswith("pm10"):
        return "elevated fine particulate buildup" if is_up else "clearing particulate concentrations"
    if feat.startswith("aqi"):
        return "persistent urban haze" if is_up else "gradually improving air clarity"
    if feat in {"doy_cos", "doy_sin", "month_cos", "month_sin"}:
        return "seasonal atmospheric stability" if is_up else "seasonal cooling patterns"
    if feat.startswith("temperature_c") or feat.startswith("dew_point"):
        return "recent warming momentum" if is_up else "cool overnight air"
    if feat.startswith("humidity_pct"):
        return "high near-surface moisture" if is_up else "drier air moving in"
    if feat.startswith("precipitation_mm"):
        return "recent rainfall" if not is_up else "lingering damp conditions"
    if feat.startswith("wind_"):
        return "light, stagnant winds" if is_up else "freshening wind dispersion"
    if feat.startswith("surface_pressure"):
        return "a steady high-pressure ridge" if is_up else "a shifting low-pressure system"
    if feat.startswith("uv_index") or feat.startswith("shortwave"):
        return "daytime solar heating" if is_up else "muted winter sunlight"
    if feat.startswith("cloud_cover"):
        return "cloud cover trapping warmth" if is_up else "clear skies"
    if feat.startswith("hour_"):
        return "the daily heating and cooling cycle"
    if feat in {"so2", "no2", "o3", "co"}:
        return "local urban emissions"
    return "recent local weather patterns"


def _summarize_plain_drivers(raw_drivers: list[str], default_phrase: str) -> str:
    phrases: list[str] = []
    for d in raw_drivers:
        p = _humanize_driver_phrase(d)
        if p not in phrases:
            phrases.append(p)
    if not phrases:
        return default_phrase
    if len(phrases) == 1:
        return phrases[0]
    return ", ".join(phrases[:-1]) + f", and {phrases[-1]}"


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
    aqi_plain: str,
    temp_plain: str,
) -> str:
    obs = fdata["current_observation"]
    f24 = fdata["forecast_24h"]
    tz_name = fdata.get("timezone", "UTC")
    city = fdata["display_name"]
    target_fmt = _fmt_local_time(fdata["target_timestamp_utc"], tz_name)
    sev = adata.get("max_severity", "NONE")
    wind_dir_word = _compass(float(f24.get("wind_direction_deg", 0.0)))
    f24_tier = _aqi_epa_tier(float(f24["aqi"]))

    alert_clause = (
        f"A **{sev.title()}** weather and health advisory is active over the next 24 hours."
        if sev != "NONE"
        else "Conditions stay within normal safety limits with no active weather advisories."
    )
    rain_clause = (
        f"Rain chances stand at **{f24['rain_probability_pct']:.0f}%** ({f24['precipitation_mm']:.2f} mm/h)"
        if f24["rain_probability_pct"] >= 10.0 or f24["precipitation_mm"] >= 0.1
        else f"Skies remain mostly dry with a **{f24['rain_probability_pct']:.0f}%** chance of rain ({f24['precipitation_mm']:.2f} mm/h)"
    )

    return (
        f"**{city} 24-Hour Weather Outlook — Through {target_fmt}**\n\n"
        f"{alert_clause} Temperatures in {city} are set to move from **{obs['temperature_c']:.1f}°C** now "
        f"to **{f24['temperature_c']:.1f}°C** in 24 hours, with humidity near **{f24['humidity_pct']:.0f}%** "
        f"and {wind_dir_word} winds around **{f24['wind_speed_kmh']:.1f} km/h** ({f24['wind_direction_deg']:.0f}°). "
        f"{rain_clause}, while UV levels sit near **{f24['uv_index']:.1f}**.\n\n"
        f"Air quality is projected to shift from **{obs['aqi']:.0f}** to **{f24['aqi']:.0f} US AQI ({f24_tier})**, "
        f"shaped primarily by {aqi_plain}, while {temp_plain} guides the temperature trend over the coming day."
    )


def run_report_agent(
    forecasts: dict[str, Any],
    alerts: dict[str, Any],
    drift: dict[str, Any],
    explain_summary_path: Path,
    llm_client: GroqLLMClient,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Generate natural public weather outlooks per city + cross-city executive summary with fallback."""
    driver_index = _load_top_drivers(explain_summary_path)
    city_reports: dict[str, Any] = {}
    call_logs: list[dict[str, Any]] = []

    system_prompt = (
        "You are a broadcast meteorologist writing a clear, natural 24-hour public weather outlook (100-140 words) "
        "in 2 short paragraphs with a crisp bold headline (e.g., **Lahore 24-Hour Weather Outlook**). "
        "Write in polished broadcast prose for everyday residents—not a bullet list. "
        "Cover all six metrics (air quality, temperature, rain chance and rainfall rate, humidity, UV index, and wind speed/direction), "
        "mention any active weather or health advisory naturally, and weave in the plain-English atmospheric causes provided. "
        "NEVER mention internal AI, ML, or engineering terms—never write 'SHAP', 'model', 'drift', 'PSI', 'algorithm', "
        "'feature', 'cosine', or 'lag'. Use ONLY the exact dates, numbers, and EPA AQI categories provided; NEVER invent measurements."
    )

    for city_key, fdata in forecasts.items():
        adata = alerts.get(city_key, {"max_severity": "NONE", "active_alert_count": 0, "hazards": []})
        aqi_drivers = driver_index.get((city_key, "aqi"), [])
        temp_drivers = driver_index.get((city_key, "temperature_c"), [])

        aqi_plain = _summarize_plain_drivers(aqi_drivers, "recent particulate levels")
        temp_plain = _summarize_plain_drivers(temp_drivers, "the daily temperature cycle")

        fallback_md = _deterministic_city_report(fdata, adata, aqi_plain, temp_plain)
        report_trigger = "alert_triggered" if adata.get("active_alert_count", 0) > 0 else "daily_schedule"

        obs = fdata["current_observation"]
        f24 = fdata["forecast_24h"]
        tz_name = fdata.get("timezone", "UTC")
        start_fmt = _fmt_local_time(obs["timestamp_utc"], tz_name)
        end_fmt = _fmt_local_time(fdata["target_timestamp_utc"], tz_name)
        obs_tier = _aqi_epa_tier(float(obs["aqi"]))
        f24_tier = _aqi_epa_tier(float(f24["aqi"]))
        hazard_names = ", ".join(
            f"{h['severity']} {h['label']} (peak {h['peak_value']} {h['unit']})" for h in adata.get("hazards", [])
        )

        user_prompt = (
            f"City: {fdata['display_name']}\n"
            f"Forecast Window: {start_fmt} to {end_fmt}\n"
            f"Current Conditions: AQI={obs['aqi']:.0f} ({obs_tier}), Temp={obs['temperature_c']:.1f}°C, "
            f"Humidity={obs['humidity_pct']:.0f}%, Wind={obs['wind_speed_kmh']:.1f} km/h from {_compass(obs['wind_direction_deg'])} ({obs['wind_direction_deg']:.0f}°), "
            f"UV={obs['uv_index']:.1f}\n"
            f"24-Hour Forecast ({end_fmt}): AQI={f24['aqi']:.0f} ({f24_tier}), Temp={f24['temperature_c']:.1f}°C, "
            f"Humidity={f24['humidity_pct']:.0f}%, Rain Chance={f24['rain_probability_pct']:.0f}%, "
            f"Rainfall={f24['precipitation_mm']:.2f} mm/h, Wind={f24['wind_speed_kmh']:.1f} km/h from {_compass(f24['wind_direction_deg'])} ({f24['wind_direction_deg']:.0f}°), "
            f"UV={f24['uv_index']:.1f}\n"
            f"Active Advisories: {hazard_names or 'None'}\n"
            f"Key Atmospheric Causes (Air Quality): {aqi_plain}\n"
            f"Key Atmospheric Causes (Temperature): {temp_plain}\n"
            "Write the 2-paragraph public weather outlook now in plain meteorological prose."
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
            "aqi_plain_causes": aqi_plain,
            "temp_plain_causes": temp_plain,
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