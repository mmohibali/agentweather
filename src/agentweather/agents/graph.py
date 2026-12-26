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


def persist_agent_outputs(
    final_state: AgentWeatherState,
    out_path: Path,
    store: HopsworksStore | None = None,
) -> None:
    """Save latest agentic snapshot JSON locally and append audit tables to Hopsworks."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    call_logs = final_state.get("agent_call_logs", [])
    failed_calls = [c for c in call_logs if c.get("status") != "ok" or c.get("fallback_used")]
    snapshot = {
        "run_started_utc": final_state.get("run_started_utc"),
        "forecasts": final_state.get("forecasts", {}),
        "alerts": final_state.get("alerts", {}),
        "drift": final_state.get("drift", {}),
        "drift_events": final_state.get("drift_log_rows", []),
        "reports": final_state.get("reports", {}),
        "agent_call_logs": call_logs,
        "failed_agent_calls": failed_calls,
        "any_retrain_recommended": bool(final_state.get("any_retrain_recommended", False)),
    }
    out_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    logger.info("Saved agentic snapshot to %s", out_path)

    if store is None:
        return

    ledger_rows = final_state.get("forecast_ledger_rows", [])
    if ledger_rows:
        store.append_forecast_ledger(pd.DataFrame(ledger_rows), wait=True)

    if call_logs:
        store.append_agent_call_logs(pd.DataFrame(call_logs), wait=True)

    drift_rows = final_state.get("drift_log_rows", [])
    if drift_rows:
        store.append_drift_logs(pd.DataFrame(drift_rows), wait=True)