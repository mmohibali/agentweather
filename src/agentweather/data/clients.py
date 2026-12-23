from __future__ import annotations

import logging
from datetime import date, datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from agentweather.config import CityConfig

logger = logging.getLogger(__name__)

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
OPENWEATHER_WEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"
OPENWEATHER_AQ_URL = "https://api.openweathermap.org/data/2.5/air_pollution"
AQICN_FEED_URL = "https://api.waqi.info/feed/{query}/"

WEATHER_HOURLY_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "surface_pressure",
    "cloud_cover",
    "dew_point_2m",
    "shortwave_radiation",
]

AQ_HOURLY_VARS = [
    "us_aqi",
    "pm2_5",
    "pm10",
    "nitrogen_dioxide",
    "ozone",
    "sulphur_dioxide",
    "carbon_monoxide",
    "uv_index",
]


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((requests.RequestException, TimeoutError)),
    reraise=True,
)
def _get_json(url: str, params: dict[str, Any], timeout: int = 30) -> dict[str, Any]:
    response = requests.get(url, params=params, timeout=timeout)
    response.raise_for_status()
    return response.json()


def _pm25_to_us_aqi(pm25: float | None) -> float:
    """Convert PM2.5 (ug/m3) to US EPA AQI (0-500) for OpenWeather fallback."""
    if pm25 is None or np.isnan(pm25):
        return np.nan
    c = max(0.0, float(pm25))
    breakpoints = [
        (0.0, 12.0, 0, 50),
        (12.1, 35.4, 51, 100),
        (35.5, 55.4, 101, 150),
        (55.5, 150.4, 151, 200),
        (150.5, 250.4, 201, 300),
        (250.5, 350.4, 301, 400),
        (350.5, 500.4, 401, 500),
    ]
    for c_low, c_high, i_low, i_high in breakpoints:
        if c <= c_high:
            return round(((i_high - i_low) / (c_high - c_low)) * (c - c_low) + i_low, 1)
    return 500.0


def fetch_open_meteo_weather(
    city: CityConfig,
    start_date: date | None = None,
    end_date: date | None = None,
    past_days: int = 3,
) -> pd.DataFrame:
    """Fetch hourly weather from Open-Meteo (Archive for backfill, Forecast for live)."""
    is_historical = start_date is not None and end_date is not None

    if is_historical:
        url = OPEN_METEO_ARCHIVE_URL
        params: dict[str, Any] = {
            "latitude": city.latitude,
            "longitude": city.longitude,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "hourly": ",".join(WEATHER_HOURLY_VARS),
            "timezone": "UTC",
            "wind_speed_unit": "kmh",
        }
    else:
        url = OPEN_METEO_FORECAST_URL
        params = {
            "latitude": city.latitude,
            "longitude": city.longitude,
            "hourly": ",".join(WEATHER_HOURLY_VARS + ["precipitation_probability"]),
            "past_days": past_days,
            "forecast_days": 1,
            "timezone": "UTC",
            "wind_speed_unit": "kmh",
        }

    payload = _get_json(url, params=params)
    hourly = payload.get("hourly", {})
    if not hourly or "time" not in hourly:
        raise ValueError(f"Open-Meteo weather returned empty hourly payload for {city.key}")

    df = pd.DataFrame(hourly)
    df = df.rename(
        columns={
            "time": "timestamp",
            "temperature_2m": "temperature_c",
            "relative_humidity_2m": "humidity_pct",
            "precipitation": "precipitation_mm",
            "precipitation_probability": "rain_probability_pct",
            "wind_speed_10m": "wind_speed_kmh",
            "wind_direction_10m": "wind_direction_deg",
            "surface_pressure": "surface_pressure_hpa",
            "cloud_cover": "cloud_cover_pct",
            "dew_point_2m": "dew_point_c",
            "shortwave_radiation": "shortwave_radiation_wm2",
        }
    )

    if "rain_probability_pct" not in df.columns:
        df["rain_probability_pct"] = np.nan

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.floor("h")
    now_utc = pd.Timestamp.now(tz="UTC").floor("h")
    df = df[df["timestamp"] <= now_utc].copy()
    df["city"] = city.key
    df["weather_source"] = "open_meteo"
    return df


def fetch_open_meteo_air_quality(
    city: CityConfig,
    start_date: date | None = None,
    end_date: date | None = None,
    past_days: int = 3,
) -> pd.DataFrame:
    """Fetch hourly AQI, pollutants, and UV Index from Open-Meteo Air Quality API."""
    params: dict[str, Any] = {
        "latitude": city.latitude,
        "longitude": city.longitude,
        "hourly": ",".join(AQ_HOURLY_VARS),
        "timezone": "UTC",
    }
    if start_date is not None and end_date is not None:
        params["start_date"] = start_date.isoformat()
        params["end_date"] = end_date.isoformat()
    else:
        params["past_days"] = past_days
        params["forecast_days"] = 1

    payload = _get_json(OPEN_METEO_AQ_URL, params=params)
    hourly = payload.get("hourly", {})
    if not hourly or "time" not in hourly:
        raise ValueError(f"Open-Meteo AQ returned empty hourly payload for {city.key}")

    df = pd.DataFrame(hourly)
    df = df.rename(
        columns={
            "time": "timestamp",
            "us_aqi": "aqi",
            "nitrogen_dioxide": "no2",
            "ozone": "o3",
            "sulphur_dioxide": "so2",
            "carbon_monoxide": "co",
        }
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.floor("h")
    now_utc = pd.Timestamp.now(tz="UTC").floor("h")
    df = df[df["timestamp"] <= now_utc].copy()
    df["city"] = city.key
    df["aqi_source"] = "open_meteo"
    return df


def fetch_openweather_current(city: CityConfig, api_key: str) -> dict[str, Any] | None:
    """Fetch live weather + air pollution from OpenWeather (fallback & cross-check)."""
    if not api_key:
        return None
    try:
        w = _get_json(
            OPENWEATHER_WEATHER_URL,
            params={
                "lat": city.latitude,
                "lon": city.longitude,
                "appid": api_key,
                "units": "metric",
            },
            timeout=15,
        )
        obs_ts = pd.to_datetime(w["dt"], unit="s", utc=True).floor("h")
        rain_1h = float(w.get("rain", {}).get("1h", 0.0))
        wind_ms = float(w.get("wind", {}).get("speed", np.nan))
        record: dict[str, Any] = {
            "city": city.key,
            "timestamp": obs_ts,
            "temperature_c": float(w["main"]["temp"]),
            "humidity_pct": float(w["main"]["humidity"]),
            "surface_pressure_hpa": float(w["main"]["pressure"]),
            "precipitation_mm": rain_1h,
            "wind_speed_kmh": round(wind_ms * 3.6, 2) if not np.isnan(wind_ms) else np.nan,
            "wind_direction_deg": float(w.get("wind", {}).get("deg", np.nan)),
            "cloud_cover_pct": float(w.get("clouds", {}).get("all", np.nan)),
            "weather_source": "openweather",
        }

        try:
            aq = _get_json(
                OPENWEATHER_AQ_URL,
                params={"lat": city.latitude, "lon": city.longitude, "appid": api_key},
                timeout=15,
            )
            comps = aq["list"][0]["components"]
            record["pm2_5"] = float(comps.get("pm2_5", np.nan))
            record["pm10"] = float(comps.get("pm10", np.nan))
            record["no2"] = float(comps.get("no2", np.nan))
            record["o3"] = float(comps.get("o3", np.nan))
            record["so2"] = float(comps.get("so2", np.nan))
            record["co"] = float(comps.get("co", np.nan))
            record["aqi"] = _pm25_to_us_aqi(record["pm2_5"])
            record["aqi_source"] = "openweather_pm25_epa"
        except Exception as aq_err:
            logger.warning("OpenWeather AQ cross-check failed for %s: %s", city.key, aq_err)

        return record
    except Exception as err:
        logger.warning("OpenWeather current fetch failed for %s: %s", city.key, err)
        return None


def fetch_aqicn_current(
    city: CityConfig,
    api_key: str,
    max_staleness_hours: float = 6.0,
) -> dict[str, Any] | None:
    """Fetch ground-station AQI from AQICN with automatic staleness validation."""
    if not api_key:
        return None
    try:
        url = AQICN_FEED_URL.format(query=city.aqicn_query)
        payload = _get_json(url, params={"token": api_key}, timeout=15)
        if payload.get("status") != "ok":
            logger.warning("AQICN returned non-ok status for %s: %s", city.key, payload.get("data"))
            return None

        data = payload["data"]
        raw_aqi = data.get("aqi")
        if raw_aqi in (None, "-", ""):
            return None

        time_info = data.get("time", {})
        station_ts_iso = time_info.get("iso")
        if station_ts_iso:
            station_ts = pd.to_datetime(station_ts_iso, utc=True)
        elif "v" in time_info:
            station_ts = pd.to_datetime(time_info["v"], unit="s", utc=True)
        else:
            station_ts = pd.Timestamp.now(tz="UTC")

        age_hours = (datetime.now(timezone.utc) - station_ts.to_pydatetime()).total_seconds() / 3600.0
        is_stale = age_hours > max_staleness_hours

        return {
            "city": city.key,
            "timestamp": station_ts.floor("h"),
            "aqicn_aqi": float(raw_aqi),
            "aqicn_station": data.get("city", {}).get("name", "unknown"),
            "aqicn_age_hours": round(age_hours, 2),
            "aqicn_is_stale": bool(is_stale),
        }
    except Exception as err:
        logger.warning("AQICN fetch failed for %s: %s", city.key, err)
        return None