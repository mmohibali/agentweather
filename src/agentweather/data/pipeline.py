from __future__ import annotations

import logging
from datetime import date, timedelta

import pandas as pd

from agentweather.config import CityConfig, Settings, load_thresholds
from agentweather.data.cleaner import fuse_sources, impute_timeseries
from agentweather.data.clients import (
    fetch_aqicn_current,
    fetch_open_meteo_air_quality,
    fetch_open_meteo_weather,
    fetch_openweather_current,
)

logger = logging.getLogger(__name__)


def collect_live_city_window(
    city: CityConfig,
    settings: Settings,
    past_days: int = 3,
) -> pd.DataFrame:
    """Collect, fuse, validate, and impute the recent hourly window for one city."""
    thresholds = load_thresholds()["pipeline"]["imputation"]

    weather_df = None
    try:
        weather_df = fetch_open_meteo_weather(city, past_days=past_days)
    except Exception as err:
        logger.error("Open-Meteo live weather failed for %s: %s", city.key, err)

    aq_df = None
    try:
        aq_df = fetch_open_meteo_air_quality(city, past_days=past_days)
    except Exception as err:
        logger.error("Open-Meteo live AQ failed for %s: %s", city.key, err)

    owm_rec = None
    try:
        owm_rec = fetch_openweather_current(city, settings.openweather_api_key)
    except Exception as err:
        logger.warning("OpenWeather secondary feed failed for %s (%s); continuing with Open-Meteo.", city.key, err)

    aqicn_rec = None
    try:
        aqicn_rec = fetch_aqicn_current(city, settings.aqicn_api_key)
    except Exception as err:
        logger.warning("AQICN secondary feed failed for %s (%s); continuing with Open-Meteo.", city.key, err)

    fused = fuse_sources(
        weather_df=weather_df,
        aq_df=aq_df,
        openweather_record=owm_rec,
        aqicn_record=aqicn_rec,
    )
    return impute_timeseries(
        fused,
        short_gap_max_hours=thresholds["short_gap_max_hours"],
        medium_gap_max_hours=thresholds["medium_gap_max_hours"],
    )


def collect_backfill_city(
    city: CityConfig,
    start_date: date,
    end_date: date,
    chunk_days: int = 180,
) -> pd.DataFrame:
    """Fetch multi-year historical data in safe chunks, fuse, and apply tiered imputation."""
    thresholds = load_thresholds()["pipeline"]["imputation"]
    weather_chunks: list[pd.DataFrame] = []
    aq_chunks: list[pd.DataFrame] = []

    cursor = start_date
    while cursor <= end_date:
        chunk_end = min(cursor + timedelta(days=chunk_days - 1), end_date)
        logger.info("Backfilling %s: %s -> %s", city.key, cursor, chunk_end)
        weather_chunks.append(
            fetch_open_meteo_weather(city, start_date=cursor, end_date=chunk_end)
        )
        aq_chunks.append(
            fetch_open_meteo_air_quality(city, start_date=cursor, end_date=chunk_end)
        )
        cursor = chunk_end + timedelta(days=1)

    weather_all = pd.concat(weather_chunks, ignore_index=True)
    aq_all = pd.concat(aq_chunks, ignore_index=True)

    fused = fuse_sources(weather_df=weather_all, aq_df=aq_all)
    return impute_timeseries(
        fused,
        short_gap_max_hours=thresholds["short_gap_max_hours"],
        medium_gap_max_hours=thresholds["medium_gap_max_hours"],
    )