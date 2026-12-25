from __future__ import annotations

from datetime import datetime
from typing import Any

from agentweather.agents.llm import GroqLLMClient

SEVERITY_RANK = {"NONE": 0, "ADVISORY": 1, "WARNING": 2, "EMERGENCY": 3}

SAFE_GUIDANCE: dict[str, str] = {
    "aqi": "Limit prolonged outdoor exertion; sensitive groups and commuters should wear N95/KN95 masks and keep indoor air filtered.",
    "temperature_c_high": "Avoid direct midday sun, hydrate frequently, and check on elderly or heat-vulnerable residents.",
    "temperature_c_low": "Dress in insulated layers and watch for early-morning frost or icy patches.",
    "precipitation_mm": "Carry waterproof gear, allow extra commute time, and avoid low-lying flood-prone underpasses.",
    "humidity_pct": "Expect elevated heat index or heavy fog/low visibility; ventilate indoor spaces and drive cautiously.",
    "uv_index": "Apply SPF 30+ sunscreen, wear sunglasses and protective clothing between 10:00 and 16:00 local time.",
    "wind_speed_kmh": "Secure loose outdoor objects and use caution on exposed roads and bridges.",
}


def _fmt_utc(iso_str: str) -> str:
    try:
        return datetime.fromisoformat(iso_str).strftime("%d %b %Y, %H:%M UTC")
    except Exception:
        return iso_str


def evaluate_metric_hazards(
    forecast_24h: dict[str, float],
    hourly_curves: dict[str, list[float]],
    thresholds: dict[str, Any],
) -> list[dict[str, Any]]:
    """Deterministically evaluate all 6 metrics (checking both 24h peak and 24h point forecast)."""
    hazards_cfg = thresholds.get("hazards", {})
    triggered: list[dict[str, Any]] = []

    def _peak(metric: str) -> float:
        vals = list(hourly_curves.get(metric, []))
        if metric in forecast_24h:
            vals.append(float(forecast_24h[metric]))
        return max(vals) if vals else 0.0

    def _trough(metric: str) -> float:
        vals = list(hourly_curves.get(metric, []))
        if metric in forecast_24h:
            vals.append(float(forecast_24h[metric]))
        return min(vals) if vals else 0.0

    # 1. US AQI
    aqi_cfg = hazards_cfg.get("aqi", {})
    aqi_peak = _peak("aqi")
    aqi_sev = _tier_high(aqi_peak, aqi_cfg.get("advisory", 101), aqi_cfg.get("warning", 151), aqi_cfg.get("emergency", 201))
    if aqi_sev != "NONE":
        triggered.append(
            {
                "metric": "aqi",
                "label": "Air Quality (US AQI)",
                "severity": aqi_sev,
                "peak_value": round(aqi_peak, 1),
                "unit": "US AQI",
                "guidance": SAFE_GUIDANCE["aqi"],
            }
        )

    # 2. Temperature (Heat + Cold)
    t_cfg = hazards_cfg.get("temperature_c", {})
    t_max = _peak("temperature_c")
    t_min = _trough("temperature_c")
    heat_sev = _tier_high(
        t_max,
        t_cfg.get("high_advisory", 35.0),
        t_cfg.get("high_warning", 40.0),
        t_cfg.get("high_emergency", 44.0),
    )
    if heat_sev != "NONE":
        triggered.append(
            {
                "metric": "temperature_c",
                "label": "Extreme Heat",
                "severity": heat_sev,
                "peak_value": round(t_max, 1),
                "unit": "°C",
                "guidance": SAFE_GUIDANCE["temperature_c_high"],
            }
        )
    cold_sev = _tier_low(
        t_min,
        t_cfg.get("low_advisory", 5.0),
        t_cfg.get("low_warning", 0.0),
        t_cfg.get("low_emergency", -5.0),
    )
    if cold_sev != "NONE":
        triggered.append(
            {
                "metric": "temperature_c",
                "label": "Cold / Frost",
                "severity": cold_sev,
                "peak_value": round(t_min, 1),
                "unit": "°C",
                "guidance": SAFE_GUIDANCE["temperature_c_low"],
            }
        )

    # 3. Precipitation
    p_cfg = hazards_cfg.get("precipitation_mm", {})
    p_peak = _peak("precipitation_mm")
    p_sev = _tier_high(p_peak, p_cfg.get("advisory", 2.5), p_cfg.get("warning", 7.5), p_cfg.get("emergency", 15.0))
    if p_sev != "NONE":
        triggered.append(
            {
                "metric": "precipitation_mm",
                "label": "Heavy Rain",
                "severity": p_sev,
                "peak_value": round(p_peak, 2),
                "unit": "mm/h",
                "guidance": SAFE_GUIDANCE["precipitation_mm"],
            }
        )

    # 4. Humidity
    h_cfg = hazards_cfg.get("humidity_pct", {})
    h_peak = _peak("humidity_pct")
    h_sev = _tier_high(
        h_peak,
        h_cfg.get("high_advisory", 80.0),
        h_cfg.get("high_warning", 90.0),
        h_cfg.get("high_emergency", 96.0),
    )
    if h_sev != "NONE":
        triggered.append(
            {
                "metric": "humidity_pct",
                "label": "High Humidity / Fog Risk",
                "severity": h_sev,
                "peak_value": round(h_peak, 1),
                "unit": "%",
                "guidance": SAFE_GUIDANCE["humidity_pct"],
            }
        )

    # 5. UV Index
    u_cfg = hazards_cfg.get("uv_index", {})
    u_peak = _peak("uv_index")
    u_sev = _tier_high(u_peak, u_cfg.get("advisory", 6.0), u_cfg.get("warning", 8.0), u_cfg.get("emergency", 11.0))
    if u_sev != "NONE":
        triggered.append(
            {
                "metric": "uv_index",
                "label": "High UV Exposure",
                "severity": u_sev,
                "peak_value": round(u_peak, 1),
                "unit": "UV",
                "guidance": SAFE_GUIDANCE["uv_index"],
            }
        )

    # 6. Wind Speed
    w_cfg = hazards_cfg.get("wind_speed_kmh", {})
    w_peak = _peak("wind_speed_kmh")
    w_sev = _tier_high(w_peak, w_cfg.get("advisory", 35.0), w_cfg.get("warning", 50.0), w_cfg.get("emergency", 70.0))
    if w_sev != "NONE":
        triggered.append(
            {
                "metric": "wind_speed_kmh",
                "label": "High Wind",
                "severity": w_sev,
                "peak_value": round(w_peak, 1),
                "unit": "km/h",
                "guidance": SAFE_GUIDANCE["wind_speed_kmh"],
            }
        )

    triggered.sort(key=lambda item: SEVERITY_RANK[item["severity"]], reverse=True)
    return triggered


def _tier_high(val: float, adv: float, warn: float, emerg: float) -> str:
    if val >= emerg:
        return "EMERGENCY"
    if val >= warn:
        return "WARNING"
    if val >= adv:
        return "ADVISORY"
    return "NONE"


def _tier_low(val: float, adv: float, warn: float, emerg: float) -> str:
    if val <= emerg:
        return "EMERGENCY"
    if val <= warn:
        return "WARNING"
    if val <= adv:
        return "ADVISORY"
    return "NONE"


def _deterministic_alert_text(city_name: str, max_severity: str, hazards: list[dict[str, Any]]) -> str:
    if not hazards:
        return f"[{city_name} — ALL CLEAR] No hazardous weather or air-quality thresholds are projected over the next 24 hours."
    lines = [f"[{city_name} — {max_severity} ALERT] {len(hazards)} hazard threshold(s) projected over the next 24h:"]
    for hz in hazards:
        lines.append(f"- {hz['severity']} | {hz['label']}: peak {hz['peak_value']} {hz['unit']}. {hz['guidance']}")
    return "\n".join(lines)


def run_alert_agent(
    forecasts: dict[str, Any],
    thresholds: dict[str, Any],
    llm_client: GroqLLMClient,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate deterministic hazard thresholds and generate LLM-refined safety advisories with fallback."""
    alerts_out: dict[str, Any] = {}
    call_logs: list[dict[str, Any]] = []

    system_prompt = (
        "You are an operational meteorological safety officer. Write a crisp, factual public safety alert "
        "(max 90 words) based ONLY on the provided dates and numeric hazard triggers. Cite exact peak numbers "
        "and units, keep the exact UTC window given, and NEVER invent extra numbers (such as visibility distances "
        "or unprovided metrics). Include clear protective actions."
    )

    for city_key, fdata in forecasts.items():
        hazards = evaluate_metric_hazards(
            forecast_24h=fdata["forecast_24h"],
            hourly_curves=fdata.get("hourly_curves", {}),
            thresholds=thresholds,
        )
        max_sev = hazards[0]["severity"] if hazards else "NONE"
        fallback_msg = _deterministic_alert_text(fdata["display_name"], max_sev, hazards)

        if not hazards:
            alerts_out[city_key] = {
                "city": city_key,
                "max_severity": "NONE",
                "active_alert_count": 0,
                "hazards": [],
                "advisory_message": fallback_msg,
                "fallback_used": False,
                "llm_invoked": False,
            }
            continue

        hazard_lines = "\n".join(
            f"- {h['severity']} {h['label']}: peak {h['peak_value']} {h['unit']}" for h in hazards
        )
        start_fmt = _fmt_utc(fdata["origin_timestamp_utc"])
        end_fmt = _fmt_utc(fdata["target_timestamp_utc"])
        user_prompt = (
            f"City: {fdata['display_name']}\n"
            f"Forecast window: {start_fmt} to {end_fmt}\n"
            f"Triggered hazards:\n{hazard_lines}\n"
            "Write the concise safety alert now."
        )

        res = llm_client.invoke_with_fallback(
            agent_name="alert_agent",
            city=city_key,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            fallback_text=fallback_msg,
            temperature=0.15,
            max_tokens=200,
        )
        call_logs.append(res.to_log_dict())

        alerts_out[city_key] = {
            "city": city_key,
            "max_severity": max_sev,
            "active_alert_count": len(hazards),
            "hazards": hazards,
            "advisory_message": res.response_text,
            "fallback_used": res.fallback_used,
            "llm_invoked": True,
        }

    return alerts_out, call_logs