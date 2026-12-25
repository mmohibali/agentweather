from __future__ import annotations

import argparse
import json
import logging

import pandas as pd

from agentweather.agents.graph import build_agent_graph, persist_agent_outputs
from agentweather.agents.llm import GroqLLMClient
from agentweather.config import PROJECT_ROOT, get_settings, load_cities, load_thresholds
from agentweather.features.hopsworks_store import HopsworksStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute the 4-agent LangGraph forecasting, alert, drift, and report pipeline.")
    parser.add_argument("--from-hopsworks", action="store_true", help="Read weather_features directly from Hopsworks.")
    parser.add_argument("--persist-hopsworks", action="store_true", help="Append forecast_ledger, agent_call_logs, and drift_logs to Hopsworks.")
    args = parser.parse_args()

    settings = get_settings()
    cities = load_cities()
    thresholds = load_thresholds()

    # Connect to Hopsworks when reading features, persisting logs, or downloading missing local model bundles
    models_dir = PROJECT_ROOT / "artifacts" / "models"
    missing_local_bundle = any(not (models_dir / c / "champion_bundle.joblib").exists() for c in cities)
    need_store = args.from_hopsworks or args.persist_hopsworks or missing_local_bundle
    store = HopsworksStore(settings).connect() if need_store else None

    if args.from_hopsworks:
        assert store is not None
        features_df = store.read_features()
    else:
        cache_path = PROJECT_ROOT / "data" / "processed" / "weather_features.parquet"
        if not cache_path.exists():
            raise FileNotFoundError(f"{cache_path} missing; run backfill_history.py or pass --from-hopsworks.")
        features_df = pd.read_parquet(cache_path)

    historical_ledger = store.read_table_safe(HopsworksStore.FORECAST_LEDGER_FG) if store is not None else pd.DataFrame()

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

    final_state = graph.invoke({})
    persist_agent_outputs(
        final_state=final_state,
        out_path=PROJECT_ROOT / "artifacts" / "agents" / "latest_run.json",
        store=store if args.persist_hopsworks else None,
    )

    print("\n=== AGENTWEATHER 4-AGENT RUN COMPLETE ===")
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