from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone

import pandas as pd

from agentweather.config import PROJECT_ROOT, get_settings, load_cities, load_thresholds
from agentweather.data.pipeline import collect_live_city_window
from agentweather.features.engineering import build_features_and_targets
from agentweather.features.hopsworks_store import HopsworksStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

FALLBACK_DIR = PROJECT_ROOT / "artifacts" / "fallback"
FALLBACK_FEATURES_PATH = FALLBACK_DIR / "latest_features.parquet"
FALLBACK_STATUS_PATH = FALLBACK_DIR / "ingest_status.json"


def run_hourly_ingestion(
    upsert_tail_hours: int = 72,
    strict_hopsworks: bool = False,
) -> pd.DataFrame:
    settings = get_settings()
    cities = load_cities()
    horizon = int(load_thresholds()["pipeline"]["forecast_horizon_hours"])

    raw_updates: list[pd.DataFrame] = []
    feat_updates: list[pd.DataFrame] = []
    feat_full_frames: list[pd.DataFrame] = []

    for city_key, city in cities.items():
        # Fetch 8 past days (192h) so 168h lags and 72h UI history are fully populated statelessly
        raw_df = collect_live_city_window(city, settings, past_days=8)
        feat_df = build_features_and_targets(
            raw_df,
            city_timezone=city.timezone,
            horizon_hours=horizon,
            include_targets=True,
        )
        feat_full_frames.append(feat_df)
        # Upsert last 72h so missed cron windows or brief Hopsworks outages auto-backfill on recovery
        raw_updates.append(raw_df.tail(upsert_tail_hours))
        feat_updates.append(feat_df.tail(upsert_tail_hours))

    all_raw = pd.concat(raw_updates, ignore_index=True)
    all_feat = pd.concat(feat_updates, ignore_index=True)
    all_feat_full = pd.concat(feat_full_frames, ignore_index=True)

    # Always write local fallback feature window first so 4-agent inference survives Hopsworks outages/quota caps
    FALLBACK_DIR.mkdir(parents=True, exist_ok=True)
    all_feat_full.to_parquet(FALLBACK_FEATURES_PATH, index=False)
    logger.info(
        "Saved %d fallback feature rows to %s.",
        len(all_feat_full),
        FALLBACK_FEATURES_PATH,
    )

    status: dict[str, object] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hopsworks_ok": True,
        "warnings": [],
    }
    warnings_list: list[str] = []

    try:
        store = HopsworksStore(settings).connect()
        store.upsert_features(all_feat, wait=True)
        try:
            store.upsert_raw_observations(all_raw, wait=True)
        except Exception as raw_err:
            msg = f"raw_observations upsert skipped ({raw_err}); weather_features succeeded."
            logger.warning(msg)
            warnings_list.append(msg)
        logger.info(
            "Hourly ingestion complete: %d feature rows upserted across %d cities.",
            len(all_feat),
            len(cities),
        )
    except Exception as err:
        if strict_hopsworks:
            raise
        msg = f"Hopsworks unavailable during hourly ingest ({err}); proceeding via local fallback parquet."
        logger.warning(msg)
        status["hopsworks_ok"] = False
        warnings_list.append(msg)

    status["warnings"] = warnings_list
    FALLBACK_STATUS_PATH.write_text(json.dumps(status, indent=2), encoding="utf-8")
    return all_feat


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run stateless hourly multi-source ingestion.")
    parser.add_argument("--tail-hours", type=int, default=72, help="Trailing hours to upsert for automatic catch-up.")
    parser.add_argument("--strict-hopsworks", action="store_true", help="Fail instead of falling back if Hopsworks errors.")
    cli_args = parser.parse_args()
    run_hourly_ingestion(upsert_tail_hours=cli_args.tail_hours, strict_hopsworks=cli_args.strict_hopsworks)