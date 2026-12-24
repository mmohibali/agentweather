from __future__ import annotations

import argparse
import logging
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from agentweather.config import PROJECT_ROOT, get_settings, load_cities, load_thresholds
from agentweather.data.pipeline import collect_backfill_city
from agentweather.features.engineering import build_features_and_targets
from agentweather.features.hopsworks_store import HopsworksStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill historical weather/AQI data into Hopsworks.")
    parser.add_argument("--days", type=int, default=None, help="Override backfill days (default from config: 730)")
    parser.add_argument("--skip-hopsworks", action="store_true", help="Only write local Parquet cache")
    args = parser.parse_args()

    settings = get_settings()
    cities = load_cities()
    cfg = load_thresholds()["pipeline"]
    backfill_days = args.days or int(cfg["backfill_days"])
    horizon = int(cfg["forecast_horizon_hours"])

    # Archive API lags by ~1-2 days for final ERA5 reanalysis; fetch up to yesterday
    end_dt = date.today() - timedelta(days=1)
    start_dt = end_dt - timedelta(days=backfill_days)

    raw_frames: list[pd.DataFrame] = []
    feat_frames: list[pd.DataFrame] = []

    for city_key, city in cities.items():
        logger.info("=== Backfilling %s (%s -> %s) ===", city.display_name, start_dt, end_dt)
        raw_df = collect_backfill_city(city, start_date=start_dt, end_date=end_dt, chunk_days=180)
        feat_df = build_features_and_targets(
            raw_df,
            city_timezone=city.timezone,
            horizon_hours=horizon,
            include_targets=True,
        )
        raw_frames.append(raw_df)
        feat_frames.append(feat_df)
        logger.info(
            "%s complete: %d raw rows | %d feature rows | imputed rows=%d",
            city.display_name,
            len(raw_df),
            len(feat_df),
            int(raw_df["is_imputed"].sum()),
        )
        time.sleep(1.0)

    all_raw = pd.concat(raw_frames, ignore_index=True)
    all_feat = pd.concat(feat_frames, ignore_index=True)

    # Save local Parquet cache (gitignored) for fast EDA & local experiments
    out_dir = PROJECT_ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_raw.to_parquet(out_dir / "raw_observations.parquet", index=False)
    all_feat.to_parquet(out_dir / "weather_features.parquet", index=False)
    logger.info("Saved local Parquet caches to %s", out_dir)

    if not args.skip_hopsworks:
        store = HopsworksStore(settings).connect()
        store.upsert_raw_observations(all_raw, wait=True)
        store.upsert_features(all_feat, wait=True)
        logger.info("Backfill successfully materialized in Hopsworks Feature Store!")


if __name__ == "__main__":
    main()