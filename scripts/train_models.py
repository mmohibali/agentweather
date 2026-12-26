from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone

import pandas as pd

from agentweather.config import PROJECT_ROOT, get_settings, load_cities
from agentweather.features.hopsworks_store import HopsworksStore
from agentweather.models.explainability import save_explainability_report
from agentweather.models.trainer import promote_bundle_to_hopsworks, train_city_suite

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train multi-family forecasting models and register champions.")
    parser.add_argument("--from-hopsworks", action="store_true", help="Read features directly from Hopsworks.")
    parser.add_argument("--upload-registry", action="store_true", help="Promote winning bundles to Hopsworks Model Registry.")
    parser.add_argument("--force-register", action="store_true", help="Bypass challenger gate and register.")
    parser.add_argument("--cities", nargs="+", default=None, help="Subset of cities to train.")
    parser.add_argument("--lstm-epochs", type=int, default=18, help="Max epochs for PyTorch LSTM.")
    args = parser.parse_args()

    settings = get_settings()
    cities = load_cities()
    selected = args.cities or list(cities.keys())

    store: HopsworksStore | None = None
    if args.from_hopsworks or args.upload_registry:
        store = HopsworksStore(settings).connect()

    if args.from_hopsworks:
        assert store is not None
        df = store.read_features()
    else:
        cache_path = PROJECT_ROOT / "data" / "processed" / "weather_features.parquet"
        if not cache_path.exists():
            raise FileNotFoundError(f"{cache_path} missing; run backfill_history.py or pass --from-hopsworks.")
        df = pd.read_parquet(cache_path)

    artifacts_dir = PROJECT_ROOT / "artifacts" / "models"
    explain_dir = PROJECT_ROOT / "artifacts" / "explainability"

    all_reports: dict[str, dict] = {}
    all_explains: list[dict] = []
    all_backtests: dict[str, dict] = {}
    registry_decisions: list[dict] = []

    for city_key in selected:
        if city_key not in cities:
            continue
        logger.info("=== Training Multi-Family Suite for %s ===", cities[city_key].display_name)
        cdf = df[df["city"] == city_key].copy()
        _, report, explains = train_city_suite(
            city_df=cdf,
            city_key=city_key,
            artifacts_dir=artifacts_dir,
            explain_dir=explain_dir,
            lstm_epochs=args.lstm_epochs,
        )
        all_reports[city_key] = report
        all_explains.extend(explains)

        bt_file = artifacts_dir / city_key / "backtest_7d.json"
        if bt_file.exists():
            all_backtests[city_key] = json.loads(bt_file.read_text(encoding="utf-8"))

        if args.upload_registry and store is not None:
            decision = promote_bundle_to_hopsworks(
                store=store,
                city_key=city_key,
                city_art_dir=artifacts_dir / city_key,
                city_report=report,
                force=args.force_register,
            )
            registry_decisions.append(decision)

    # Save combined tournament summary, 7-day backtest series & explainability JSONs
    summary_path = artifacts_dir / "tournament_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump({"cities": all_reports, "registry_decisions": registry_decisions}, f, indent=2)

    backtest_path = artifacts_dir / "backtest_series.json"
    with backtest_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "cities": all_backtests,
            },
            f,
            indent=2,
        )

    save_explainability_report(all_explains, explain_dir / "explainability_summary.json")

    print("\n=== CHAMPION SUMMARY BY CITY (TEST SET) ===")
    for city_key, rep in all_reports.items():
        print(
            f"\n{city_key.upper()} | Mean Val Skill over 24h Persistence: {rep['mean_val_skill_pct']:+.2f}% "
            f"| Wind Dir Circular MAE: {rep.get('wind_direction_circular_mae_deg')}°"
        )
        for m_name, m_data in rep["metrics"].items():
            c_key = m_data["champion_model"]
            t_scores = m_data["candidates"][c_key]["test"]
            b_scores = m_data["candidates"]["persistence_24h"]["test"]
            print(
                f"  {m_name:22s} | Champ={c_key:14s} | "
                f"Test RMSE={t_scores['rmse']:7.3f} (Base={b_scores['rmse']:7.3f}, Skill={m_data['test_rmse_skill_pct']:+6.1f}%) | "
                f"MAE={t_scores['mae']:6.3f} | R2={t_scores['r2']:6.3f}"
            )


if __name__ == "__main__":
    main()