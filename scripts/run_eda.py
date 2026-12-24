from __future__ import annotations

import argparse
import logging

import pandas as pd

from agentweather.analysis.eda import run_full_eda
from agentweather.config import PROJECT_ROOT, get_settings, load_cities, load_thresholds
from agentweather.features.hopsworks_store import HopsworksStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full EDA and synthetic imputation audit.")
    parser.add_argument(
        "--from-hopsworks",
        action="store_true",
        help="Read features directly from Hopsworks instead of local Parquet cache.",
    )
    args = parser.parse_args()

    cities = load_cities()
    thresholds = load_thresholds()

    if args.from_hopsworks:
        store = HopsworksStore(get_settings()).connect()
        df = store.read_features()
    else:
        cache_path = PROJECT_ROOT / "data" / "processed" / "weather_features.parquet"
        if not cache_path.exists():
            raise FileNotFoundError(
                f"{cache_path} not found. Run backfill_history.py first or pass --from-hopsworks."
            )
        df = pd.read_parquet(cache_path)

    out_dir = PROJECT_ROOT / "artifacts" / "eda"
    summary, audit_df = run_full_eda(df, cities, thresholds, out_dir)

    print("\n=== EDA SUMMARY: 24h AUTOCORRELATION RANKING (LOWEST = HARDEST TO FORECAST) ===")
    for metric, acf_val in summary["hardest_metric_analysis"]["mean_acf_24h_by_metric"].items():
        print(f"  {metric:20s} -> mean ACF(24h) = {acf_val:.3f}")

    print("\n=== PER-CITY CLIMATE & HAZARD OVERVIEW ===")
    for city_key, cdata in summary["cities"].items():
        m = cdata["metrics"]
        print(
            f"\n{cdata['display_name']} ({cdata['rows']} rows | rain hours: {cdata['rain_hours_pct']}% | imputed: {cdata['imputed_rows']})"
        )
        for col, st in m.items():
            print(
                f"  {col:18s} | mean={st['mean']:6.2f} std={st['std']:5.2f} "
                f"p95={st['p95']:6.2f} max={st['max']:6.2f} | "
                f"ACF24={str(st['acf_24h']):>5s} | hazard>adv={st['hazard_advisory_pct']:5.2f}%"
            )

    print("\n=== SYNTHETIC IMPUTATION PEAK-PRESERVATION AUDIT (AQI & TEMP) ===")
    if not audit_df.empty:
        sub = audit_df[audit_df["metric"].isin(["aqi", "temperature_c", "humidity_pct"])]
        print(sub.to_string(index=False))


if __name__ == "__main__":
    main()