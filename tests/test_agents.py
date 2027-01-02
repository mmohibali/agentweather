from __future__ import annotations

import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from agentweather.agents.alert_agent import evaluate_metric_hazards, run_alert_agent
from agentweather.agents.drift_agent import (
    compute_psi,
    evaluate_city_data_drift,
    evaluate_model_drift,
    run_drift_agent,
)
from agentweather.agents.graph import build_agent_graph
from agentweather.agents.llm import GroqLLMClient
from agentweather.agents.report_agent import run_report_agent
from agentweather.config import load_cities, load_thresholds


def test_deterministic_hazard_thresholds_catch_smog_and_heat():
    thresholds = load_thresholds()
    hazards = evaluate_metric_hazards(
        forecast_24h={
            "aqi": 265.0,
            "temperature_c": 41.5,
            "precipitation_mm": 0.0,
            "humidity_pct": 55.0,
            "uv_index": 9.2,
            "wind_speed_kmh": 12.0,
        },
        hourly_curves={},
        thresholds=thresholds,
    )
    by_metric = {h["metric"]: h["severity"] for h in hazards}
    assert by_metric["aqi"] == "EMERGENCY"
    assert by_metric["temperature_c"] == "WARNING"
    assert by_metric["uv_index"] == "WARNING"
    assert "wind_speed_kmh" not in by_metric


def test_psi_and_data_drift_detect_synthetic_shift():
    rng = np.random.default_rng(42)
    ref = rng.normal(50.0, 10.0, size=1000)
    clean_recent = rng.normal(50.5, 10.0, size=168)
    shifted_recent = rng.normal(95.0, 12.0, size=168)

    assert compute_psi(ref, clean_recent) < 0.20
    assert compute_psi(ref, shifted_recent) > 0.50

    ts = pd.date_range("2026-01-01", periods=600, freq="h", tz="UTC")
    df = pd.DataFrame(
        {
            "city": "lahore",
            "timestamp": ts,
            "aqi": np.concatenate([rng.normal(120, 15, 432), rng.normal(290, 20, 168)]),
            "temperature_c": np.concatenate([rng.normal(15, 2, 432), rng.normal(30, 2, 168)]),
            "humidity_pct": rng.normal(60, 8, 600),
            "wind_speed_kmh": rng.normal(6, 2, 600),
            "surface_pressure_hpa": rng.normal(1010, 3, 600),
        }
    )
    res = evaluate_city_data_drift(df, recent_hours=168)
    assert {"aqi", "temperature_c"}.issubset(set(res["drifted_features"]))
    assert res["status"] == "CRITICAL_DRIFT"
    overlay = res["feature_checks"]["aqi"]["distribution_overlay"]
    assert len(overlay["bin_labels"]) == 5
    assert len(overlay["ref_pct"]) == 5
    assert len(overlay["recent_pct"]) == 5


def test_seasonal_reference_avoids_summer_vs_winter_false_drift():
    rng = np.random.default_rng(99)
    # 13 months of sinusoidal seasonal temperature (summer=35C, winter=15C)
    hours = 24 * 395
    ts = pd.date_range("2025-11-25", periods=hours, freq="h", tz="UTC")
    doy = ts.dayofyear.to_numpy(dtype=float)
    seasonal_temp = 25.0 - 10.0 * np.cos(2 * np.pi * doy / 365.25) + rng.normal(0, 1.5, hours)

    df = pd.DataFrame(
        {
            "city": "karachi",
            "timestamp": ts,
            "aqi": rng.normal(90, 10, hours),
            "temperature_c": seasonal_temp,
            "humidity_pct": rng.normal(60, 8, hours),
            "wind_speed_kmh": rng.normal(10, 2, hours),
            "surface_pressure_hpa": rng.normal(1012, 2, hours),
        }
    )
    res = evaluate_city_data_drift(df, recent_hours=168, seasonal_window_days=30)
    assert res["reference_mode"] == "seasonal_doy_pm30d"
    assert res["feature_checks"]["temperature_c"]["psi"] < 0.25
    assert res["status"] == "HEALTHY"


def test_drift_agent_reads_nested_pipeline_config_and_surfaces_early_realized_pairs():
    thresholds = load_thresholds()
    cities = {"lahore": load_cities()["lahore"]}
    rng = np.random.default_rng(11)
    ts = pd.date_range("2026-12-01", periods=450, freq="h", tz="UTC")
    epochs = (ts.astype("int64") // 10**9).astype("int64")

    cdf = pd.DataFrame(
        {
            "city": "lahore",
            "timestamp": ts,
            "timestamp_epoch": epochs,
            "aqi": rng.normal(180, 12, 450),
            "temperature_c": rng.normal(14, 2, 450),
            "precipitation_mm": np.zeros(450),
            "humidity_pct": rng.normal(75, 5, 450),
            "uv_index": np.full(450, 2.0),
            "wind_speed_kmh": rng.normal(5, 1, 450),
            "surface_pressure_hpa": rng.normal(1012, 2, 450),
        }
    )

    # 3 mature forecast pairs (with 1 duplicate target epoch to test deduplication)
    ledger = pd.DataFrame(
        [
            {
                "city": "lahore",
                "forecast_made_at": "2026-12-18T00:00:00+00:00",
                "target_timestamp_epoch": int(epochs[440]),
                "pred_aqi": 190.0,
                "pred_temperature_c": 14.5,
                "pred_precipitation_mm": 0.0,
                "pred_humidity_pct": 74.0,
                "pred_uv_index": 2.1,
                "pred_wind_speed_kmh": 5.2,
            },
            {
                "city": "lahore",
                "forecast_made_at": "2026-12-18T00:30:00+00:00",
                "target_timestamp_epoch": int(epochs[440]),  # newer duplicate
                "pred_aqi": 182.0,
                "pred_temperature_c": 14.2,
                "pred_precipitation_mm": 0.0,
                "pred_humidity_pct": 75.0,
                "pred_uv_index": 2.0,
                "pred_wind_speed_kmh": 5.0,
            },
            {
                "city": "lahore",
                "forecast_made_at": "2026-12-18T01:00:00+00:00",
                "target_timestamp_epoch": int(epochs[441]),
                "pred_aqi": 179.0,
                "pred_temperature_c": 13.8,
                "pred_precipitation_mm": 0.0,
                "pred_humidity_pct": 76.0,
                "pred_uv_index": 2.0,
                "pred_wind_speed_kmh": 4.9,
            },
            {
                "city": "lahore",
                "forecast_made_at": "2026-12-18T02:00:00+00:00",
                "target_timestamp_epoch": int(epochs[442]),
                "pred_aqi": 184.0,
                "pred_temperature_c": 14.1,
                "pred_precipitation_mm": 0.0,
                "pred_humidity_pct": 73.0,
                "pred_uv_index": 1.9,
                "pred_wind_speed_kmh": 5.1,
            },
        ]
    )

    tour_summary = {
        "cities": {
            "lahore": {
                "metrics": {
                    "aqi": {"champion_model": "lightgbm", "candidates": {"lightgbm": {"val": {"rmse": 25.0, "mae": 18.0}}}},
                    "temperature_c": {"champion_model": "ridge", "candidates": {"ridge": {"val": {"rmse": 1.3, "mae": 0.9}}}},
                }
            }
        }
    }

    drift_res, _ = run_drift_agent(cdf, cities, thresholds, ledger_df=ledger, tournament_summary=tour_summary)
    dd = drift_res["lahore"]["data_drift"]
    md = drift_res["lahore"]["model_drift"]

    assert dd["psi_warning_threshold"] == thresholds["pipeline"]["drift"]["psi_warning"]
    assert dd["psi_critical_threshold"] == thresholds["pipeline"]["drift"]["psi_critical"]
    assert md["realized_pairs"] == 3
    assert md["status"] == "COLLECTING_BASELINE"
    assert md["degraded_metrics"] == []
    assert "aqi" in md["metrics"] and "temperature_c" in md["metrics"] and "wind_speed_kmh" in md["metrics"]
    assert len(md["realized_history"]) == 3
    assert len(md["rolling_error"]) == 3

    # Verify degradation triggers once >= min_realized_pairs is satisfied
    full_eval = evaluate_model_drift(
        city_key="lahore",
        city_df=cdf,
        ledger_df=ledger.assign(pred_aqi=999.0),
        tournament_city_report=tour_summary["cities"]["lahore"],
        rmse_degradation_ratio=1.35,
        min_realized_pairs=3,
    )
    assert full_eval["status"] == "DEGRADED"
    assert "aqi" in full_eval["degraded_metrics"]


def test_llm_failure_injection_triggers_safe_deterministic_fallback(monkeypatch):
    thresholds = load_thresholds()
    client = GroqLLMClient(api_key="fake-key", model="openai/gpt-oss-120b")

    def _boom(*args, **kwargs):
        raise TimeoutError("Simulated Groq 504 timeout")

    monkeypatch.setattr(client, "_post_completion", _boom)

    forecasts = {
        "lahore": {
            "display_name": "Lahore",
            "origin_timestamp_utc": "2026-12-24T19:00:00+00:00",
            "target_timestamp_utc": "2026-12-25T19:00:00+00:00",
            "forecast_24h": {
                "aqi": 280.0,
                "temperature_c": 14.0,
                "precipitation_mm": 0.0,
                "humidity_pct": 85.0,
                "uv_index": 2.0,
                "wind_speed_kmh": 4.0,
            },
            "hourly_curves": {},
        }
    }
    alerts, logs = run_alert_agent(forecasts, thresholds, client)
    msg = alerts["lahore"]["advisory_message"]
    assert alerts["lahore"]["max_severity"] == "EMERGENCY"
    assert alerts["lahore"]["fallback_used"] is True
    assert "280.0" in msg
    assert "General Public" in msg
    assert "Sensitive Groups" in msg
    assert "Outdoor Workers" in msg
    assert len(logs) == 1
    assert logs[0]["status"] == "fallback"
    assert "Simulated Groq 504 timeout" in logs[0]["error_message"]
    assert "Lahore" in logs[0]["prompt_preview"]


def test_end_to_end_langgraph_orchestration_with_mocked_llm(tmp_path: Path, monkeypatch):
    cities = {"karachi": load_cities()["karachi"]}
    thresholds = load_thresholds()

    bundle = {
        "city": "karachi",
        "trained_at_utc": "2026-12-24T00:00:00+00:00",
        "feature_cols": ["aqi", "temperature_c"],
        "feature_medians": np.array([90.0, 25.0]),
        "champions": {
            "aqi": {"model_name": "persistence_24h", "task": "regression", "clip_min": 0.0, "clip_max": 500.0, "model": {"type": "persistence_24h", "source_col": "aqi", "scale": 1.0}},
            "temperature_c": {"model_name": "persistence_24h", "task": "regression", "clip_min": -40.0, "clip_max": 60.0, "model": {"type": "persistence_24h", "source_col": "temperature_c", "scale": 1.0}},
            "precipitation_mm": {"model_name": "persistence_24h", "task": "regression", "clip_min": 0.0, "clip_max": 250.0, "model": {"type": "persistence_24h", "source_col": "precipitation_mm", "scale": 1.0}},
            "rain_probability_pct": {"model_name": "persistence_24h", "task": "classification", "clip_min": 0.0, "clip_max": 100.0, "model": {"type": "persistence_24h", "source_col": "is_raining", "scale": 100.0}},
            "humidity_pct": {"model_name": "persistence_24h", "task": "regression", "clip_min": 0.0, "clip_max": 100.0, "model": {"type": "persistence_24h", "source_col": "humidity_pct", "scale": 1.0}},
            "uv_index": {"model_name": "persistence_24h", "task": "regression", "clip_min": 0.0, "clip_max": 20.0, "model": {"type": "persistence_24h", "source_col": "uv_index", "scale": 1.0}},
            "wind_speed_kmh": {"model_name": "persistence_24h", "task": "regression", "clip_min": 0.0, "clip_max": 250.0, "model": {"type": "persistence_24h", "source_col": "wind_speed_kmh", "scale": 1.0}},
            "wind_u": {"model_name": "persistence_24h", "task": "regression", "clip_min": -250.0, "clip_max": 250.0, "model": {"type": "persistence_24h", "source_col": "wind_u", "scale": 1.0}},
            "wind_v": {"model_name": "persistence_24h", "task": "regression", "clip_min": -250.0, "clip_max": 250.0, "model": {"type": "persistence_24h", "source_col": "wind_v", "scale": 1.0}},
        },
        "curve_models": {},
        "summary": {"mean_val_skill_pct": 12.9},
    }
    city_dir = tmp_path / "models" / "karachi"
    city_dir.mkdir(parents=True)
    joblib.dump(bundle, city_dir / "champion_bundle.joblib")

    ts = pd.date_range("2026-10-01", periods=450, freq="h", tz="UTC")
    features_df = pd.DataFrame(
        {
            "city": "karachi",
            "timestamp": ts,
            "timestamp_epoch": (ts.astype("int64") // 10**9).astype("int64"),
            "aqi": np.full(450, 125.0),
            "temperature_c": np.full(450, 26.0),
            "precipitation_mm": np.zeros(450),
            "is_raining": np.zeros(450),
            "humidity_pct": np.full(450, 65.0),
            "uv_index": np.full(450, 3.0),
            "wind_speed_kmh": np.full(450, 10.0),
            "wind_direction_deg": np.full(450, 270.0),
            "wind_u": np.full(450, 10.0),
            "wind_v": np.zeros(450),
            "surface_pressure_hpa": np.full(450, 1012.0),
        }
    )

    client = GroqLLMClient(api_key="test-key")
    monkeypatch.setattr(client, "_post_completion", lambda *a, **k: ("Mocked LLM response.", 42))

    graph = build_agent_graph(
        features_df=features_df,
        cities=cities,
        thresholds=thresholds,
        models_dir=tmp_path / "models",
        explain_summary_path=tmp_path / "missing.json",
        llm_client=client,
    )
    state = graph.invoke({})
    assert "karachi" in state["forecasts"]
    assert len(state["forecasts"]["karachi"]["observed_history_timestamps_utc"]) == 72
    assert len(state["forecasts"]["karachi"]["observed_history_curves"]["aqi"]) == 72
    assert state["alerts"]["karachi"]["max_severity"] == "ADVISORY"
    assert state["drift"]["karachi"]["data_drift"]["status"] == "HEALTHY"
    assert state["reports"]["cities"]["karachi"]["briefing_markdown"] == "Mocked LLM response."
    assert state["reports"]["cities"]["karachi"]["report_trigger"] == "alert_triggered"
    assert len(state["agent_call_logs"]) == 2
    assert any(
        ev["drift_type"] == "data_drift_psi" and "threshold" in ev and "action_taken" in ev
        for ev in state["drift_log_rows"]
    )
    assert any(ev["drift_type"] == "model_drift_rmse_ratio" for ev in state["drift_log_rows"])


def test_report_agent_output_and_prompt_contain_no_ml_jargon(monkeypatch, tmp_path: Path):
    client = GroqLLMClient(api_key="fake-key")
    captured: dict[str, str] = {}

    def _capture_boom(sys_p, usr_p, *args, **kwargs):
        captured["system"] = sys_p
        captured["user"] = usr_p
        raise TimeoutError("Force fallback inspection")

    monkeypatch.setattr(client, "_post_completion", _capture_boom)

    explain_path = tmp_path / "explain.json"
    explain_path.write_text(
        '[{"city":"lahore","metric":"aqi","shap_latest_drivers":[{"feature":"pm2_5","shap_value":19.75},{"feature":"doy_cos","shap_value":13.61}]}]',
        encoding="utf-8",
    )

    forecasts = {
        "lahore": {
            "display_name": "Lahore",
            "timezone": "Asia/Karachi",
            "origin_timestamp_utc": "2026-12-26T17:00:00+00:00",
            "target_timestamp_utc": "2026-12-27T17:00:00+00:00",
            "current_observation": {
                "timestamp_utc": "2026-12-26T17:00:00+00:00",
                "aqi": 164.0,
                "temperature_c": 12.4,
                "humidity_pct": 91.0,
                "wind_speed_kmh": 1.6,
                "wind_direction_deg": 70.0,
                "uv_index": 0.0,
            },
            "forecast_24h": {
                "aqi": 185.0,
                "temperature_c": 12.5,
                "humidity_pct": 88.0,
                "rain_probability_pct": 4.0,
                "precipitation_mm": 0.12,
                "wind_speed_kmh": 3.8,
                "wind_direction_deg": 297.0,
                "uv_index": 0.0,
            },
        }
    }
    alerts = {"lahore": {"max_severity": "WARNING", "active_alert_count": 1, "hazards": []}}
    drift = {"lahore": {"data_drift": {"status": "CRITICAL_DRIFT", "max_psi": 0.8}, "retrain_recommended": True}}

    reports, _ = run_report_agent(forecasts, alerts, drift, explain_path, client)
    outlook = reports["cities"]["lahore"]["briefing_markdown"]

    for forbidden in ("SHAP", "PSI", "drift", "drifted", "doy_cos", "pm2_5"):
        pattern = rf"\b{re.escape(forbidden)}\b"
        assert not re.search(pattern, outlook, re.IGNORECASE), f"Jargon '{forbidden}' leaked into public weather outlook"
        assert not re.search(pattern, captured["user"], re.IGNORECASE), f"Jargon '{forbidden}' leaked into user prompt"
    assert "elevated fine particulate buildup" in outlook.lower()


def test_hopsworks_write_failure_is_isolated_and_snapshot_persists(tmp_path) -> None:
    """Simulated Hopsworks quota/job outage must not block snapshot JSON or local ledger fallback."""
    import json
    from agentweather.agents.graph import persist_agent_outputs

    class FailingStore:
        def append_forecast_ledger(self, df, wait: bool = True) -> None:
            raise RuntimeError("Simulated Hopsworks free-tier compute quota exceeded")

        def append_agent_call_logs(self, df, wait: bool = True) -> None:
            raise RuntimeError("Simulated Hopsworks JobExecutionException")

        def append_drift_logs(self, df, wait: bool = True) -> None:
            raise RuntimeError("Simulated Hopsworks RemoteDisconnected")

    out_json = tmp_path / "latest_run.json"
    local_ledger = tmp_path / "local_forecast_ledger.parquet"
    fake_state = {
        "run_started_utc": "2027-01-02T12:00:00+00:00",
        "forecasts": {"lahore": {"display_name": "Lahore"}},
        "forecast_ledger_rows": [
            {"forecast_id": "lahore_2027010212", "city": "lahore", "pred_aqi": 210.0}
        ],
        "alerts": {},
        "drift": {},
        "drift_log_rows": [{"event_id": "ev_1", "city": "lahore", "score": 0.4}],
        "reports": {"executive_summary_markdown": "ok", "cities": {}},
        "agent_call_logs": [
            {"call_id": "c1", "agent_name": "report_agent", "city": "lahore", "status": "ok", "fallback_used": False}
        ],
        "any_retrain_recommended": False,
    }

    persist_agent_outputs(
        final_state=fake_state,
        out_path=out_json,
        store=FailingStore(),  # type: ignore[arg-type]
        local_ledger_path=local_ledger,
    )

    assert out_json.exists()
    assert local_ledger.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["hopsworks_fallback_active"] is True
    assert len(payload["hopsworks_write_warnings"]) == 3