from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

import pandas as pd
from langgraph.graph import END, StateGraph

from agentweather.agents.alert_agent import run_alert_agent
from agentweather.agents.drift_agent import run_drift_agent
from agentweather.agents.forecast_agent import run_forecast_agent
from agentweather.agents.llm import GroqLLMClient
from agentweather.agents.report_agent import run_report_agent
from agentweather.features.hopsworks_store import HopsworksStore

logger = logging.getLogger(__name__)


class AgentWeatherState(TypedDict, total=False):
    run_started_utc: str
    forecasts: dict[str, Any]
    forecast_ledger_rows: list[dict[str, Any]]
    alerts: dict[str, Any]
    drift: dict[str, Any]
    drift_log_rows: list[dict[str, Any]]
    reports: dict[str, Any]
    agent_call_logs: list[dict[str, Any]]
    any_retrain_recommended: bool


def build_agent_graph(
    features_df: pd.DataFrame,
    cities: dict[str, Any],
    thresholds: dict[str, Any],
    models_dir: Path,
    explain_summary_path: Path,
    llm_client: GroqLLMClient,
    store: HopsworksStore | None = None,
    historical_ledger_df: pd.DataFrame | None = None,
    tournament_summary: dict[str, Any] | None = None,
) -> Any:
    """Compile the 4-agent LangGraph StateGraph: Forecast -> Alert -> Drift -> Report."""
    horizon = int(thresholds.get("pipeline", {}).get("forecast_horizon_hours", 24))

    def forecast_node(state: AgentWeatherState) -> AgentWeatherState:
        forecasts, ledger_rows = run_forecast_agent(
            features_df=features_df,
            cities=cities,
            models_dir=models_dir,
            store=store,
            horizon_hours=horizon,
        )
        return {
            "run_started_utc": datetime.now(timezone.utc).isoformat(),
            "forecasts": forecasts,
            "forecast_ledger_rows": ledger_rows,
            "agent_call_logs": [],
        }

    def alert_node(state: AgentWeatherState) -> AgentWeatherState:
        alerts, call_logs = run_alert_agent(
            forecasts=state["forecasts"],
            thresholds=thresholds,
            llm_client=llm_client,
        )
        existing_logs = list(state.get("agent_call_logs", []))
        return {
            "alerts": alerts,
            "agent_call_logs": existing_logs + call_logs,
        }

    def drift_node(state: AgentWeatherState) -> AgentWeatherState:
        drift_out, drift_rows = run_drift_agent(
            features_df=features_df,
            cities=cities,
            thresholds=thresholds,
            ledger_df=historical_ledger_df,
            tournament_summary=tournament_summary,
        )
        any_retrain = any(d.get("retrain_recommended", False) for d in drift_out.values())
        return {
            "drift": drift_out,
            "drift_log_rows": drift_rows,
            "any_retrain_recommended": any_retrain,
        }

    def report_node(state: AgentWeatherState) -> AgentWeatherState:
        reports, call_logs = run_report_agent(
            forecasts=state["forecasts"],
            alerts=state["alerts"],
            drift=state["drift"],
            explain_summary_path=explain_summary_path,
            llm_client=llm_client,
        )
        existing_logs = list(state.get("agent_call_logs", []))
        return {
            "reports": reports,
            "agent_call_logs": existing_logs + call_logs,
        }

    graph = StateGraph(AgentWeatherState)
    graph.add_node("forecast_agent", forecast_node)
    graph.add_node("alert_agent", alert_node)
    graph.add_node("drift_agent", drift_node)
    graph.add_node("report_agent", report_node)

    graph.set_entry_point("forecast_agent")
    graph.add_edge("forecast_agent", "alert_agent")
    graph.add_edge("alert_agent", "drift_agent")
    graph.add_edge("drift_agent", "report_agent")
    graph.add_edge("report_agent", END)
    return graph.compile()


def _append_local_ledger_cache(ledger_rows: list[dict[str, Any]], local_ledger_path: Path) -> None:
    """Persist a rolling local forecast ledger parquet so verification survives Hopsworks outages."""
    if not ledger_rows:
        return
    local_ledger_path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(ledger_rows)
    if local_ledger_path.exists():
        try:
            old_df = pd.read_parquet(local_ledger_path)
            combined = pd.concat([old_df, new_df], ignore_index=True)
            if "forecast_id" in combined.columns:
                combined = combined.drop_duplicates(subset=["forecast_id"], keep="last")
            combined.tail(2000).to_parquet(local_ledger_path, index=False)
            return
        except Exception as err:
            logger.warning("Could not merge existing local ledger cache (%s); overwriting.", err)
    new_df.to_parquet(local_ledger_path, index=False)


def persist_agent_outputs(
    final_state: AgentWeatherState,
    out_path: Path,
    store: HopsworksStore | None = None,
    *,
    hopsworks_fallback_active: bool = False,
    hopsworks_fallback_reason: str | None = None,
    local_ledger_path: Path | None = None,
) -> None:
    """Save latest agentic snapshot JSON locally and append audit tables to Hopsworks with write isolation."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    call_logs = final_state.get("agent_call_logs", [])
    ledger_rows = final_state.get("forecast_ledger_rows", [])
    drift_rows = final_state.get("drift_log_rows", [])
    failed_calls = [c for c in call_logs if c.get("status") != "ok" or c.get("fallback_used")]
    write_warnings: list[str] = []

    if local_ledger_path is not None and ledger_rows:
        _append_local_ledger_cache(ledger_rows, local_ledger_path)

    if store is not None:
        if ledger_rows:
            try:
                store.append_forecast_ledger(pd.DataFrame(ledger_rows), wait=True)
            except Exception as err:
                msg = f"forecast_ledger write skipped ({err})"
                logger.warning(msg)
                write_warnings.append(msg)

        if call_logs:
            try:
                store.append_agent_call_logs(pd.DataFrame(call_logs), wait=True)
            except Exception as err:
                msg = f"agent_call_logs write skipped ({err})"
                logger.warning(msg)
                write_warnings.append(msg)

        if drift_rows:
            try:
                store.append_drift_logs(pd.DataFrame(drift_rows), wait=True)
            except Exception as err:
                msg = f"drift_logs write skipped ({err})"
                logger.warning(msg)
                write_warnings.append(msg)

    snapshot = {
        "run_started_utc": final_state.get("run_started_utc"),
        "forecasts": final_state.get("forecasts", {}),
        "alerts": final_state.get("alerts", {}),
        "drift": final_state.get("drift", {}),
        "drift_events": drift_rows,
        "reports": final_state.get("reports", {}),
        "agent_call_logs": call_logs,
        "failed_agent_calls": failed_calls,
        "any_retrain_recommended": bool(final_state.get("any_retrain_recommended", False)),
        "hopsworks_fallback_active": bool(hopsworks_fallback_active or len(write_warnings) == 3),
        "hopsworks_fallback_reason": hopsworks_fallback_reason,
        "hopsworks_write_warnings": write_warnings,
    }
    out_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    logger.info("Saved agentic snapshot to %s", out_path)