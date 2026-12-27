from __future__ import annotations

import logging

import pandas as pd

from agentweather.config import get_settings, load_cities, load_thresholds
from agentweather.data.pipeline import collect_live_city_window
from agentweather.features.engineering import build_features_and_targets
from agentweather.features.hopsworks_store import HopsworksStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def run_hourly_ingestion(upsert_tail_hours: int = 48) -> pd.DataFrame:
    settings = get_settings()
    cities = load_cities()
    horizon = int(load_thresholds()["pipeline"]["forecast_horizon_hours"])

    raw_updates: list[pd.DataFrame] = []
    feat_updates: list[pd.DataFrame] = []

    for city_key, city in cities.items():
        # Fetch 8 past days (192h) so 168h lags are fully populated statelessly
        raw_df = collect_live_city_window(city, settings, past_days=8)
        feat_df = build_features_and_targets(
            raw_df,
            city_timezone=city.timezone,
            horizon_hours=horizon,
            include_targets=True,
        )
        # Upsert last 48h so rows from 24h ago get their newly realized targets updated
        raw_updates.append(raw_df.tail(upsert_tail_hours))
        feat_updates.append(feat_df.tail(upsert_tail_hours))

    all_raw = pd.concat(raw_updates, ignore_index=True)
    all_feat = pd.concat(feat_updates, ignore_index=True)

    store = HopsworksStore(settings).connect()
    # Upsert weather_features first so live forecasting & retraining always have fresh features
    store.upsert_features(all_feat, wait=True)
    store.upsert_raw_observations(all_raw, wait=True)
    logger.info("Hourly ingestion complete: %d feature rows upserted across %d cities.", len(all_feat), len(cities))
    return all_feat


if __name__ == "__main__":
    run_hourly_ingestion()