from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_artifacts_exist_and_match_schema():
    latest_path = PROJECT_ROOT / "artifacts" / "agents" / "latest_run.json"
    tour_path = PROJECT_ROOT / "artifacts" / "models" / "tournament_summary.json"
    exp_path = PROJECT_ROOT / "artifacts" / "explainability" / "explainability_summary.json"
    eda_path = PROJECT_ROOT / "artifacts" / "eda" / "eda_summary.json"

    for p in (latest_path, tour_path, exp_path, eda_path):
        assert p.exists(), f"Required dashboard artifact missing: {p}"

    latest = json.loads(latest_path.read_text(encoding="utf-8"))
    assert set(latest["forecasts"].keys()) == {"karachi", "lahore", "london"}
    assert set(latest["alerts"].keys()) == {"karachi", "lahore", "london"}
    assert set(latest["drift"].keys()) == {"karachi", "lahore", "london"}
    assert len(latest["agent_call_logs"]) >= 3
    assert "failed_agent_calls" in latest
    assert len(latest.get("drift_events", [])) >= 15
    assert all("prompt_preview" in log for log in latest["agent_call_logs"])

    active_alert_cities = 0
    for ck in ("karachi", "lahore", "london"):
        alert = latest["alerts"][ck]
        msg = alert["advisory_message"]
        assert isinstance(msg, str) and len(msg.strip()) > 20
        if alert.get("active_alert_count", 0) > 0:
            active_alert_cities += 1
            assert "General Public" in msg and "Sensitive Groups" in msg and "Outdoor Workers" in msg
        assert latest["reports"]["cities"][ck]["report_trigger"] in {"alert_triggered", "daily_schedule"}
    assert active_alert_cities >= 1

    tour = json.loads(tour_path.read_text(encoding="utf-8"))
    assert set(tour["cities"].keys()) == {"karachi", "lahore", "london"}