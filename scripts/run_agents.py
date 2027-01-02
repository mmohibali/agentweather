from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from agentweather.agents.graph import build_agent_graph, persist_agent_outputs
from agentweather.agents.llm import GroqLLMClient
from agentweather.config import PROJECT_ROOT, get_settings, load_cities, load_thresholds
from agentweather.data.pipeline import collect_live_city_window
from agentweather.features.engineering import build_features_and_targets
from agentweather.features.hopsworks_store import HopsworksStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

FALLBACK_DIR = PROJECT_ROOT / "artifacts" / "fallback"
FALLBACK_FEATURES_PATH = FALLBACK_DIR / "latest_features.parquet"
FALLBACK_LEDGER_PATH = FALLBACK_DIR / "local_forecast_ledger.parquet"
FALLBACK_MODELS_DIR = FALLBACK_DIR / "models"


def _restore_fallback_bundles(cities: dict[str, Any], models_dir: Path) -> bool:
    """Copy cached fallback champion bundles into models_dir when Hopsworks Model Registry is unavailable."""
    restored_all = True
    for city_key in cities:
        dst = models_dir / city_key / "champion_bundle.joblib"
        if dst.exists():
            continue
        src = FALLBACK_MODELS_DIR / city_key / "champion_bundle.joblib"
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            logger.info("Restored cached fallback bundle for %s from %s", city_key, src)
        else:
            restored_all = False
    return restored_all


def _mirror_bundles_to_fallback(cities: dict[str, Any], models_dir: Path) -> None:
    """Mirror freshly downloaded champion bundles into artifacts/fallback/models/ for CI cache resilience."""
    for city_key in cities:
        src = models_dir / city_key / "champion_bundle.joblib"
        if src.exists():
            dst = FALLBACK_MODELS_DIR / city_key / "champion_bundle.joblib"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def _load_fallback_features(cities: dict[str, Any], settings: Any, thresholds: dict[str, Any]) -> pd.DataFrame:
    """Load recent features from local fallback parquet, historical cache, or an on-the-fly Open-Meteo fetch."""
    if FALLBACK_FEATURES_PATH.exists():
        logger.info("Loading fallback features from %s", FALLBACK_FEATURES_PATH)
        return pd.read_parquet(FALLBACK_FEATURES_PATH)

    local_cache = PROJECT_ROOT / "data" / "processed" / "weather_features.parquet"
    if local_cache.exists():
        logger.info("Loading fallback features from %s", local_cache)
        return pd.read_parquet(local_cache)

    logger.warning("No local feature parquet found; fetching live 8-day Open-Meteo window on the fly.")
    horizon = int(thresholds["pipeline"]["forecast_horizon_hours"])
    frames: list[pd.DataFrame] = []
    for city in cities.values():
        raw_df = collect_live_city_window(city, settings, past_days=8)
        frames.append(
            build_features_and_targets(
                raw_df,
                city_timezone=city.timezone,
                horizon_hours=horizon,
                include_targets=True,
            )
        )
    df = pd.concat(frames, ignore_index=True)
    FALLBACK_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(FALLBACK_FEATURES_PATH, index=False)
    return df


def _load_fallback_ledger() -> pd.DataFrame:
    if FALLBACK_LEDGER_PATH.exists():
        try:
            return pd.read_parquet(FALLBACK_LEDGER_PATH)
        except Exception as err:
            logger.warning("Could not read local fallback ledger (%s); continuing empty.", err)
    return pd.DataFrame()


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute the 4-agent LangGraph forecasting, alert, drift, and report pipeline.")
    parser.add_argument("--from-hopsworks", action="store_true", help="Read weather_features directly from Hopsworks.")
    parser.add_argument("--persist-hopsworks", action="store_true", help="Append forecast_ledger, agent_call_logs, and drift_logs to Hopsworks.")
    args = parser.parse_args()

    settings = get_settings()
    cities = load_cities()
    thresholds = load_thresholds()

    models_dir = PROJECT_ROOT / "artifacts" / "models"
    missing_local_bundle = any(not (models_dir / c / "champion_bundle.joblib").exists() for c in cities)
    need_store = args.from_hopsworks or args.persist_hopsworks or missing_local_bundle

    hopsworks_fallback_active = False
    hopsworks_fallback_reason: str | None = None
    store: HopsworksStore | None = None

    if need_store:
        try:
            store = HopsworksStore(settings).connect()
        except Exception as err:
            hopsworks_fallback_active = True
            hopsworks_fallback_reason = f"Hopsworks connection failed: {err}"
            logger.warning("%s — switching to local fallback mode.", hopsworks_fallback_reason)
            store = None

    if args.from_hopsworks:
        if store is not None:
            try:
                features_df = store.read_features()
            except Exception as err:
                hopsworks_fallback_active = True
                hopsworks_fallback_reason = f"Hopsworks feature read failed: {err}"
                logger.warning("%s — loading local fallback features.", hopsworks_fallback_reason)
                features_df = _load_fallback_features(cities, settings, thresholds)
        else:
            features_df = _load_fallback_features(cities, settings, thresholds)
    else:
        cache_path = PROJECT_ROOT / "data" / "processed" / "weather_features.parquet"
        if cache_path.exists():
            features_df = pd.read_parquet(cache_path)
        else:
            features_df = _load_fallback_features(cities, settings, thresholds)

    if store is None:
        _restore_fallback_bundles(cities, models_dir)

    historical_ledger = (
        store.read_table_safe(HopsworksStore.FORECAST_LEDGER_FG)
        if store is not None
        else pd.DataFrame()
    )
    if historical_ledger.empty:
        historical_ledger = _load_fallback_ledger()
    else:
        FALLBACK_DIR.mkdir(parents=True, exist_ok=True)
        try:
            historical_ledger.tail(2000).to_parquet(FALLBACK_LEDGER_PATH, index=False)
        except Exception:
            pass

    summary_path = models_dir / "tournament_summary.json"
    tournament_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    llm_client = GroqLLMClient(settings=settings)
    graph = build_agent_graph(
        features_df=features_df,
        cities=cities,
        thresholds=thresholds,
        models_dir=models_dir,
        explain_summary_path=PROJECT_ROOT / "artifacts" / "explainability" / "explainability_summary.json",
        llm_client=llm_client,
        store=store,
        historical_ledger_df=historical_ledger,
        tournament_summary=tournament_summary,
    )

    try:
        final_state = graph.invoke({})
    except Exception as err:
        if store is not None and _restore_fallback_bundles(cities, models_dir):
            hopsworks_fallback_active = True
            hopsworks_fallback_reason = f"Hopsworks runtime model download failed ({err}); retried with cached bundles."
            logger.warning(hopsworks_fallback_reason)
            store = None
            fallback_graph = build_agent_graph(
                features_df=features_df,
                cities=cities,
                thresholds=thresholds,
                models_dir=models_dir,
                explain_summary_path=PROJECT_ROOT / "artifacts" / "explainability" / "explainability_summary.json",
                llm_client=llm_client,
                store=None,
                historical_ledger_df=historical_ledger,
                tournament_summary=tournament_summary,
            )
            final_state = fallback_graph.invoke({})
        else:
            raise

    _mirror_bundles_to_fallback(cities, models_dir)

    persist_agent_outputs(
        final_state=final_state,
        out_path=PROJECT_ROOT / "artifacts" / "agents" / "latest_run.json",
        store=store if args.persist_hopsworks else None,
        hopsworks_fallback_active=hopsworks_fallback_active,
        hopsworks_fallback_reason=hopsworks_fallback_reason,
        local_ledger_path=FALLBACK_LEDGER_PATH,
    )

    print("\n=== AGENTWEATHER 4-AGENT RUN COMPLETE ===")
    if hopsworks_fallback_active:
        print(f"[FALLBACK MODE ACTIVE] {hopsworks_fallback_reason}")
    print(final_state["reports"]["executive_summary_markdown"])
    print("\n--- ALERTS & DRIFT ---")
    for city_key, adata in final_state["alerts"].items():
        ddata = final_state["drift"][city_key]
        print(
            f"{city_key.upper():8s} | Alert={adata['max_severity']:9s} (triggers={adata['active_alert_count']}, fallback={adata['fallback_used']}) "
            f"| DataDrift={ddata['data_drift']['status']} (maxPSI={ddata['data_drift']['max_psi']}) "
            f"| Retrain={ddata['retrain_recommended']}"
        )
    print(f"\nTotal LLM calls logged: {len(final_state['agent_call_logs'])}")
    for log in final_state["agent_call_logs"]:
        print(
            f"  {log['agent_name']:12s} | {log['city']:8s} | status={log['status']:8s} "
            f"| latency={log['latency_ms']:6.1f}ms | tokens={log['total_tokens']}"
        )


if __name__ == "__main__":
    main()