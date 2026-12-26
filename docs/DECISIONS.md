# AgentWeather — Architecture Decision Records (ADRs)

This living document logs every major engineering decision, the alternatives considered, and the rationale behind each choice.

---

## ADR-001: Multi-City Roster (Karachi, Lahore, London)
- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Forecast three config-driven cities (`karachi`, `lahore`, `london`) inside one Hopsworks project using a composite primary key `(city, timestamp)`.
- **Rationale:**
  - **Karachi** (coastal arid) tests sea-breeze wind shifts, humidity cycles, and dust-driven AQI.
  - **Lahore** (inland continental) naturally triggers real high-AQI smog and extreme heat alerts, stress-testing the Alert and Drift agents on real events rather than synthetic fixtures alone.
  - **London** (temperate maritime) has frequent rainfall, forcing our Precipitation and Rain Probability models to learn real signal instead of trivially predicting `0 mm` on dry days.
  - Config-driven YAML (`config/cities.yaml`) allows adding new cities without code edits.

## ADR-002: Zero-Skew Multi-Source Data Strategy
- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Use **Open-Meteo** (Weather + Air Quality APIs) as the canonical primary source for both 2-year historical backfill and live hourly ingestion; use **OpenWeather** as an automatic weather failover and cross-check; use **AQICN** as a staleness-checked ground-station AQI cross-check.
- **Rationale:** Free tiers of OpenWeather and AQICN do not offer multi-year hourly history. Training purely on Open-Meteo while serving a fused average of three sources introduces training/serving offset skew that triggers false data drift. Keeping Open-Meteo canonical while logging cross-source deltas preserves zero skew and full source redundancy.

## ADR-003: Vector Decomposition of Wind Direction + Full 24h Curve
- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Decompose wind speed $s$ and direction $\theta$ into meteorological vector components $(u, v) = (-s\sin\theta, -s\cos\theta)$ for modeling, reconstructing degrees via `atan2` at inference. Forecast both the exact $t+24\text{h}$ benchmark target and the full $t+1\text{h}\dots t+24\text{h}$ curve.
- **Rationale:** Raw degrees treat $359^\circ$ and $1^\circ$ as $358^\circ$ apart instead of $2^\circ$, destroying RMSE/MAE on circular wrap-around. Predicting the hourly curve in addition to the required 24h-ahead point gives operational value on the dashboard without compromising the strict 24h evaluation benchmark.

## ADR-004: Deterministic Safety Rules + Strict Structured LLM Outputs
- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Evaluate all hazard alerts deterministically against `config/thresholds.yaml` before invoking Groq (`llama-3.3-70b-versatile` primary, `llama-3.1-8b-instant` failover, deterministic template fallback).
- **Rationale:** LLMs can hallucinate thresholds or fail due to API rate limits. Separating safety decisions (code) from natural-language phrasing (LLM + fallback) guarantees 100% alert recall and zero silent failures.

## ADR-005: Calibrated Rain Probability via Binary Classifier + Tiered Imputation
- **Date:** 2026-12-24
- **Status:** Accepted
- **Decision:** Derive `is_raining = (precipitation_mm >= 0.1)` from historical observations to train a calibrated probability classifier for `rain_probability_pct` (0–100%), rather than relying on Open-Meteo's archive endpoint (which omits forecast probability). Use tiered imputation: 1–3h linear/log-scale/circular interpolation, 4–24h same-hour-yesterday, >24h left as NaN and dropped in training.
- **Rationale:** Log-scale interpolation on `aqi` and `pm2_5` prevents linear smoothing of acute smog spikes; circular `(sin, cos)` interpolation prevents 358°–2° wind gaps from interpolating through 180° (South); tracking per-target `*_was_imputed` flags guarantees we never train models on synthetic targets.

## ADR-006: AQICN Staleness Gate (6-Hour Window)
- **Date:** 2026-12-24
- **Status:** Accepted
- **Decision:** Validate every AQICN ground-station reading against a 6-hour staleness threshold before allowing it as an AQI fallback.
- **Rationale:** Real-world Karachi AQICN station feeds intermittently lag by 12–48 hours. Recording stale readings as diagnostic telemetry without fusing them into the target column prevents silent drift and corrupted labels.

## ADR-007: Live Smoke-Test Validation of Multi-Source Staleness Gate
- **Date:** 2026-12-24
- **Status:** Verified
- **Observation:** Live smoke test on 2026-12-23 20:00 UTC captured:
  - **Lahore:** Open-Meteo AQI 283.0 (severe winter smog, 91% humidity, 0.5 km/h wind) vs. AQICN AQI 34.0 (`stale=True`).
  - **Karachi:** Open-Meteo AQI 123.0 and wind 356.0° vs. AQICN AQI 161.0 (`stale=True`), OWM delta `-1.24°C`.
  - **London:** Open-Meteo AQI 42.0 vs. AQICN AQI 61.0 (`stale=False`), OWM delta `+0.04°C`.
- **Impact:** Confirmed that our staleness gate prevented a catastrophic ~250-point AQI under-report in Lahore and validated circular $(u, v)$ wind handling near North ($356^\circ$).

## ADR-008: Stateless 8-Day Live Ingestion & Offline Feature Groups
- **Date:** 2026-12-24
- **Status:** Accepted
- **Decision:** Store all five Hopsworks Feature Groups (`raw_observations`, `weather_features`, `forecast_ledger`, `agent_call_logs`, `drift_logs`) with `online_enabled=False` and composite primary key `(city, timestamp_epoch)`. Fetch `past_days=8` during hourly live runs and upsert the trailing 48 hours.
- **Rationale:** Offline Parquet/Iceberg Feature Groups avoid RonDB free-tier row-size limits on 70+ feature columns and long LLM prompt/report strings. Fetching an 8-day sliding window keeps the hourly runner 100% stateless while populating 168-hour lags cleanly, and upserting the trailing 48 hours automatically back-fills realized 24h targets as time advances.

## ADR-009: Hopsworks 5.2.5 Client Pinning & HUDI Offline Table Format
- **Date:** 2026-12-25
- **Status:** Accepted
- **Issue Encountered:** Initial Hopsworks 5.3.1 client failed against the EU-West Serverless backend (5.2.5) with `FeatureStoreException: Cannot use time_travel_format='DELTA': delta library is not installed`.
- **Fix & Rationale:** Pinned `hopsworks[python]>=5.2.0,<5.3.0` in `requirements.txt` for backend parity and explicitly configured `time_travel_format="HUDI"` on all Feature Groups. Both the 52,620-row historical backfill and 144-row hourly upsert materialized cleanly (`SUCCEEDED`).

## ADR-010: Multi-Family Tournament, Champion/Challenger Gate & Dual Explainability
- **Date:** 2026-12-25
- **Status:** Accepted & Verified
- **Decision:** Benchmark five distinct model families (`SARIMAX(1,0,0)x(1,0,0,24)`, `RidgeCV`/`LogisticRegression`, `RandomForest`, `LightGBM` with validation early stopping, and a 2-layer `PyTorch LSTM`) against a 24h persistence baseline on a strict chronological 70/15/15 split, excluding imputed targets (`target_*_was_imputed == True`). Promote a city bundle to Hopsworks Model Registry only when mean validation skill improves over the incumbent version (`keep_original_files=True`). Generate both SHAP and LIME explanations per city-metric pair.
- **Empirical Rationale:**
  - No single family dominated across all climates and physical regimes: LightGBM, Ridge/Logistic, Random Forest, and PyTorch LSTM each won championships across the 27 city-metric targets, beating 24h persistence on 27/27 validation targets and 26/27 test targets.
  - Upweighted `BCEWithLogitsLoss(pos_weight)` gave PyTorch LSTM top test ROC-AUC on rain occurrence (Karachi 0.8864, London 0.5907) at the cost of probability calibration (higher Brier/RMSE), validating our selection of calibrated Random Forest/Logistic champions for `rain_probability_pct`.
  - Linear models on London (`Europe/London`) split opposing weights across nearly collinear `hour_utc_sin` and `hour_local_sin` in winter, whereas tree SHAP explanations remained sparse and directly interpretable.

  ## ADR-011: LangGraph 4-Agent Orchestration, Groq Model Migration & Seasonal Laplace PSI
- **Date:** 2026-12-25
- **Status:** Accepted & Verified
- **Decisions:**
  1. **LangGraph Orchestration:** Wired `Forecast -> Alert -> Drift -> Report` inside a typed `StateGraph` persisting `forecast_ledger`, `agent_call_logs`, and `drift_logs` to Hopsworks and `artifacts/agents/latest_run.json` locally.
  2. **Groq Model Migration & Failover:** Migrated `GROQ_PRIMARY_MODEL` / `GROQ_FALLBACK_MODEL` from deprecated `llama-3.3-70b-versatile` / `llama-3.1-8b-instant` (which returned HTTP 404 on developer tier) to `openai/gpt-oss-120b` -> `openai/gpt-oss-20b` (`reasoning_effort="low"`), backed by deterministic rule-based alert and briefing templates.
  3. **Seasonally Matched, Laplace-Smoothed PSI:** Initial full-history drift checks flagged false-positive `CRITICAL_DRIFT` (PSI 3.7–6.1) by comparing late-December weather to annual summer+winter distributions. Matching against circular day-of-year ±30d history (~2,732 winter hours) with Laplace bin smoothing eliminated seasonal false positives while retaining sensitivity to real synoptic anomalies (such as London's 1000.1 hPa Atlantic storm system).
  4. **Explicit UTC Date Formatting:** Replaced raw ISO timestamps in LLM prompts with `'DD Mon YYYY, HH:MM UTC'` after QA caught the LLM misreading `T19:00:00` as calendar day `19 Dec`.

## ADR-012: Dashboard Stack, Free Hosting Evaluation & Orphan `live-data` Serving Layer (A1 + B1)
- **Date:** 2026-12-26
- **Status:** Accepted
- **Decision A — Frontend Stack & Free Hosting (`A1`):**
  - **Chosen:** Overhauled single-codebase **Streamlit** console (`app.py`) deployed on **Streamlit Community Cloud**, utilizing Streamlit's native `st.echarts_chart` (Apache ECharts 6.1), custom `st.html()` meteorological cards with sanitizer-safe base64 SVG instruments, and `st.pydeck_chart` with Carto dark tiles. Root `requirements.txt` is scoped to 4 UI-only packages (`streamlit`, `pandas`, `pydeck`, `requests`) for fast Streamlit Community Cloud builds, while `requirements-pipeline.txt` isolates heavy ML, Hopsworks, and LangGraph dependencies for GitHub Actions and local training.
  - **Options Evaluated & Rejected:**
    1. *React + TypeScript SPA on Vercel only (A3):* Offers instant `<300ms` CDN loads and zero hibernation, but rejected because the project specification explicitly lists `Streamlit or Gradio` as a required stack technology.
    2. *Hybrid Streamlit + React/Vercel (A2):* Compliant and zero-sleep, but rejected to avoid splitting engineering focus across two synchronized frontends when a single, thoroughly redesigned Streamlit app provides one unambiguous submission URL.
    3. *Hugging Face Spaces (Free):* Rejected because Hugging Face deprecated its native Streamlit SDK (April 2025) and gates Docker/CPU Spaces behind a paid PRO ($9/mo) tier.
    4. *Render (Free):* Rejected due to aggressive 15-minute idle spin-down (~60s cold boot) compared to Streamlit Community Cloud's 12-hour idle window with a one-click visitor wake screen directly at the app URL.
- **Decision B — Live Data Serving Path (`B1`):**
  - **Chosen:** Single-commit orphan **`live-data`** Git branch force-pushed by GitHub Actions after each hourly agent run (preserving daily model artifacts) and after daily/drift retraining (preserving hourly forecasts). `app.py` fetches live JSON over HTTPS from `raw.githubusercontent.com/mmohibali/agentweather/live-data/` with local `artifacts/` fallback.
  - **Options Evaluated & Rejected:**
    1. *Direct live Hopsworks queries from Streamlit (`B2`):* Rejected because Hopsworks Serverless Free Tier runs on capped shared compute (5–15s ArrowFlight/Hudi read latency and concurrency timeouts during hourly materialization) and bundling `hopsworks` inside Streamlit Cloud bloats build time and RAM (690 MB–2.7 GB cap). Storage quota (`<150 MB` used vs. multi-GB capacity) was not the bottleneck—compute latency and runtime memory were.
    2. *Hourly bot commits directly to `main` (`B3`):* Rejected because ~720 bot commits/month drown out engineering history, cause recurring local `git pull` conflicts, and bloat `.git` with daily binary PNG diffs.

## ADR-013: Rubric-Complete Agent Contracts, Schema v2 & Cooldown-Guarded Drift Retraining
- **Date:** 2026-12-26
- **Status:** Accepted
- **Decisions:**
  1. **Multi-Audience Alerts:** Alert Agent prompts and deterministic fallbacks emit explicit guidance for **General Public**, **Sensitive Groups**, and **Outdoor Workers**.
  2. **News-Style Broadcast Reports:** Report Agent switched from terse technical bullets to 2-paragraph broadcast prose with explicit datelines and `report_trigger` provenance (`alert_triggered` vs. `daily_schedule`).
  3. **Granular Audit Schemas (Hopsworks v2):** Bumped `agent_call_logs` (adding `prompt_preview`) and `drift_logs` (per-metric event rows with `time, metric, drift_type, score, threshold, status, action_taken`) to Feature Group `version=2` to prevent Hudi schema conflicts with v1 tables.
  4. **Automated Drift Retraining with Cooldown & Zero-PAT Auth:** Wired `hourly_pipeline.yml` to dispatch `daily_retrain.yml` using GitHub's built-in ephemeral `${{ github.token }}` scoped to `permissions: actions: write`, gated by a 20-hour cooldown check against the most recent workflow run to prevent runaway hourly retraining during persistent synoptic weather systems. *Rejected alternative:* storing a long-lived Personal Access Token (`PAT`) in `.env` or GitHub Secrets (GitHub disallows custom `GITHUB_*` secret names, and same-repo `workflow_dispatch` is natively permitted via the built-in short-lived `GITHUB_TOKEN`, eliminating secret rotation risk and unnecessary env clutter).