# AgentWeather — End-to-End Technical Report

**Author:** Muhammad Mohib Ali  
**System:** Serverless Multi-City Weather & Air-Quality Forecasting Pipeline with 4-Agent LangGraph Orchestration  
**Monitored Climates:** Karachi (Arid Coastal) · Lahore (Semi-Arid Indo-Gangetic Basin) · London (Temperate Maritime)  
**Evaluation Cutoff:** December 2026 (2-Year Hourly Archive, 52,548 Total Observations)

---

## 1. Executive Summary

AgentWeather is an automated, serverless machine learning and agentic forecasting system that predicts six atmospheric and air-quality metrics **24 hours ahead** across three contrasting climatic regimes: **US AQI**, **Temperature (°C)**, **Precipitation (mm/h & Rain Probability %)**, **Relative Humidity (%)**, **UV Index**, and **Wind (Speed km/h & Circular Direction °)**.

The system runs end-to-end across **Hopsworks Feature Store & Model Registry**, a **5-family ML tournament** (SARIMAX, Ridge/Logistic, Random Forest, LightGBM, PyTorch LSTM) benchmarked against a 24-hour persistence baseline, a **4-node LangGraph StateGraph** (`Forecast -> Alert -> Drift -> Report`) backed by Groq LLMs with deterministic failover, **GitHub Actions** hourly/daily automation, and a dark-mode **Streamlit** operational console reading from a single-commit orphan `live-data` branch.

### Headline Quantitative Results
- **Forecasting Skill:** Promoted Champions beat the 24-hour naive persistence baseline on **27 / 27 validation targets** and **26 / 27 held-out test targets**, achieving mean validation RMSE skill improvements of **+12.90% (Karachi)**, **+18.09% (Lahore)**, and **+16.98% (London)** (overall mean **+15.99%**).
- **Circular Wind Accuracy:** Vector decomposition (`wind_u`, `wind_v`) with `atan2` reconstruction achieved held-out circular directional MAE of **31.7° (Karachi)**, **57.9° (Lahore)**, and **56.4° (London)**.
- **Agent Reliability:** Live Groq (`openai/gpt-oss-120b`) runs logged **6 / 6 `status=ok` calls** (mean latency **1,193 ms**, **3,580 tokens/run**, **0 live failures**), while simulated HTTP 504 timeout injection in CI verified 100% deterministic fallback continuity.
- **Verification Coverage:** **22 / 22** automated `pytest` unit, leakage, imputation, model, agent, and dashboard-contract tests passing with **0 warnings**.

---

## 2. Data Sources, Multi-Source Fusion & Time Alignment

To balance 2-year historical depth (required for seasonal training and DOY-matched drift baselines) with live multi-provider resilience, AgentWeather fuses three external APIs onto a strict **1-hour UTC grid**:

| Provider | Role | Variables Fused | Alignment & Priority Rule |
| :--- | :--- | :--- | :--- |
| **Open-Meteo** (Archive + Live Weather & Air Quality) | Primary 2-year backfill backbone & live hourly baseline | Temperature, Humidity, Precipitation, UV Index, Wind Speed/Direction, Surface Pressure, Cloud Cover, PM2.5, PM10, NO2, SO2, O3, CO, US AQI | Canonical hourly UTC timestamps (`floor("h")`); guaranteed full 2-year continuity across all 3 cities. |
| **OpenWeather API** | Live hourly meteorological cross-check & sensor fusion | Live Temperature, Humidity, Pressure, Wind Speed/Direction, Cloud Cover, Precipitation | Fused into the live hourly observation record when timestamp skew is within tolerance; Open-Meteo acts as fallback on timeout/rate limit. |
| **AQICN (WAQI) API** | Live ground-station air-quality validation | Real-time ground-station US AQI and particulate readings | **Freshness-gated fusion:** AQICN readings are only fused if station timestamps are fresh; stale station timestamps are rejected so stale AQI never overwrites current observations (`test_stale_aqicn_does_not_overwrite_missing_aqi`). |

### Physical Bounds & Quality Filtering
Before imputation, every raw record passes deterministic physical-bounds validation (`0 <= aqi <= 500`, `0 <= humidity_pct <= 100`, `precipitation_mm >= 0`, `-40 <= temperature_c <= 60`, `0 <= uv_index <= 20`, `0 <= wind_direction_deg <= 360`). Impossible sensor spikes are nullified prior to gap-filling so corrupted API telemetry never propagates into lag features or alerts.

---

## 3. Imputation Strategy & Synthetic Peak-Preservation Audit

Standard mean or linear imputation over long gaps smooths away extreme smog and heat spikes, directly degrading public safety alert recall. AgentWeather implements a **tiered, physically aware imputation pipeline**:

1. **Short Gaps (1–3 hours):**
   - **Right-skewed / bounded hazard metrics (AQI, PM2.5, PM10):** Log-space interpolation (`log1p -> interpolate -> expm1`) to preserve sharp exponential buildup curves.
   - **Continuous meteorological metrics (Temperature, Humidity, Pressure, Wind Speed):** Time-aware linear interpolation.
   - **Circular Wind Direction (0°–360°):** Interpolated via Cartesian unit vectors (`sin(θ)`, `cos(θ)`) and reconstructed with `atan2`, avoiding false 180° southerly artifacts when wind crosses North (`355° -> 5°`).
2. **Medium Gaps (4–24 hours):**
   - **Same-Hour-Yesterday / Diurnal Copy-Forward (`t - 24h`)** so solar-driven variables (UV Index, Temperature, Humidity) retain their local diurnal shape instead of flat-lining across midday peaks.
3. **Long Gaps (>24 hours):**
   - **City-and-Hour Seasonal Median Fallback**, preventing cross-city or cross-season contamination.

### Empirical Validation (Synthetic Gap-Masking Audit)
We benchmarked the imputer by artificially masking diurnal-balanced 2-hour (`short_2h`) and 8-hour (`medium_8h`) blocks across the 2-year dataset and measuring **Top-15% Peak Preservation Ratio** (where `1.0` = zero peak smoothing and `>= 0.85` is the alert safety threshold):
- **Short 2h gaps:** Near-exact peak preservation (`~0.98–1.00`) across US AQI, Temperature, Humidity, and Wind Speed, with sub-1.0 US AQI MAE across all three cities.
- **Medium 8h gaps:** Same-hour-yesterday imputation preserved top-15% peaks above the `0.85` safety line for US AQI, Temperature, Humidity, and UV Index.
- Visual audit plate saved in `artifacts/eda/imputation_peak_audit.png`.

---

## 4. Exploratory Data Analysis & Leak-Free Feature Engineering

### Pre-Modeling EDA Key Findings
Pre-modeling EDA across 52,548 hourly observations (`artifacts/eda/`) revealed stark regime contrasts:
- **Contrasting Regimes:** Lahore exhibits extreme winter thermal-inversion smog (US AQI frequently exceeding `200–400+` during Nov–Jan with calm `<5 km/h` winds), Karachi shows coastal Arabian Sea moderation (`15–38°C`, consistent `10–15 km/h` sea breeze, moderate-to-USG particulate loading), and London exhibits low AQI (`<60` median) paired with high maritime humidity and frequent stochastic rain.
- **24-Hour Predictability Ranking (Mean 24h Autocorrelation `ACF_24h`):**
  1. **Temperature:** `0.953` (strongest diurnal periodicity)
  2. **UV Index:** `0.951` (solar-angle deterministic)
  3. **Humidity:** `0.848`
  4. **US AQI:** `0.729` (multi-day synoptic/inversion persistence)
  5. **Wind Speed:** `0.464` (higher synoptic volatility)
  6. **Precipitation:** `0.056` (hardest metric; sparse, zero-inflated convective/frontal bursts)

### Leak-Free Feature Matrix (113 Features)
All features are strictly backward-looking at observation time `t`, targeting `y(t + 24h)`:
- **Cyclical Time Encoding:** `sin/cos` of local solar hour, UTC hour, day of year (`doy_sin`, `doy_cos`), and month.
- **Lags & Rates of Change:** Multi-scale lags (`1h, 3h, 6h, 12h, 24h, 48h, 168h`) and short-horizon momentum deltas (`diff_3h`, `diff_6h`, `diff_24h`).
- **Rolling Statistics:** Trailing `6h`, `24h`, and `168h` rolling means, standard deviations, maxima, and precipitation sums.
- **Cross-Metric & Vector Physics:** Cartesian wind components (`wind_u`, `wind_v`), dewpoint/pressure couplings, and pollutant ratios (`pm2_5`, `pm10`, `so2`, `no2`, `o3`).
- **Inference-Only Tail & Zero-Leakage Proof:** The newest 24 hours (where `t + 24h` has not yet occurred) have `NaN` targets and are quarantined strictly for live inference. `test_counterfactual_zero_data_leakage` mutates future rows (`> t`) and asserts feature vectors at `t` remain bit-identical.

---

## 5. Multi-Family Model Choices & Tournament Results

Every city was split strictly chronologically (**70% Train = 12,261 rows | 15% Validation = 2,627 rows | 15% Test = 2,628 rows**) across **9 forecast targets** (splitting precipitation into `precipitation_mm` + `rain_probability_pct` and wind direction into `wind_u` + `wind_v`). Five model families competed against a **24-hour naive persistence baseline**:

| Model | Family | Strengths Observed | Limitations Observed |
| :--- | :--- | :--- | :--- |
| **`lightgbm`** | Classical Gradient Boosting | Captures non-linear particulate/humidity interactions (Lahore/Karachi AQI, Humidity, UV); early stopping prevents overfitting. | Can slightly overfit regime extremes when test season shifts beyond validation distribution. |
| **`ridge` / Logistic** | Classical Linear (L2 Regularized) | Dominant across linear/periodic atmospheric targets (London AQI +33.99% skill, Lahore Temp/Wind/UV) due to strong L2 shrinkage across 113 correlated lags. | Cannot model sharp non-linear thresholds (e.g., smog inversion tipping points). |
| **`random_forest`** | Classical Bagged Trees | Robust variance reduction on noisy binary/bounded targets (Karachi & Lahore Rain Probability, Karachi Temp, London Humidity). | Larger serialized footprint; slower inference than Ridge/LightGBM. |
| **`pytorch_lstm`** | Deep Learning (Sequence) | Won sparse/volatile targets (**Karachi & London Precipitation**, **Karachi Wind Vector U**) by modeling sequential 24-step dynamics directly. | Higher training cost and sensitivity to short-horizon regime shifts on tabular AQI. |
| **`sarimax`** | Classical Statistical | Interpretable exogenous seasonal baseline (`vectorized 24h rollout` verified exact against `statsmodels`). | Outperformed by multivariate ML families across all 27 targets because low-exog AR structure misses 113 cross-metric couplings. |

### Champion Selection & Promotion Gate
Champions are selected strictly by lowest **Validation RMSE** (never peeking at Test) and uploaded to the **Hopsworks Model Registry** only when a challenger's mean validation RMSE improves upon the currently registered production version.

### Full Held-Out Test Benchmarks by City

#### Karachi (Mean Val Skill: +12.90% · Wind Dir Circular MAE: 31.7°)
| Metric | Champion | Family | Test RMSE | Baseline RMSE | Test Skill (%) | Test MAE | Test R² |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| US AQI | `lightgbm` | Gradient Boosting | 13.881 | 18.088 | **+23.26%** | 10.373 | 0.622 |
| Temperature | `random_forest` | Random Forest | 1.168 | 1.200 | **+2.65%** | 0.854 | 0.922 |
| Precipitation | `pytorch_lstm` | Deep Learning | 0.053 | 0.070 | **+24.39%** | 0.010 | -0.059 |
| Rain Probability | `random_forest` | Random Forest | 15.333 | 20.644 | **+25.73%** | 5.642 | 0.129 |
| Humidity | `lightgbm` | Gradient Boosting | 13.040 | 14.312 | **+8.89%** | 9.452 | 0.668 |
| UV Index | `lightgbm` | Gradient Boosting | 0.336 | 0.348 | **+3.48%** | 0.134 | 0.977 |
| Wind Speed | `ridge` | Linear / Ridge | 2.762 | 3.073 | **+10.10%** | 2.111 | 0.395 |
| Wind Vector U | `pytorch_lstm` | Deep Learning | 4.838 | 4.816 | -0.45% | 3.789 | 0.417 |
| Wind Vector V | `lightgbm` | Gradient Boosting | 3.197 | 3.487 | **+8.32%** | 2.494 | 0.643 |

#### Lahore (Mean Val Skill: +18.09% · Wind Dir Circular MAE: 57.9°)
| Metric | Champion | Family | Test RMSE | Baseline RMSE | Test Skill (%) | Test MAE | Test R² |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| US AQI | `lightgbm` | Gradient Boosting | 31.013 | 31.581 | **+1.80%** | 21.186 | 0.536 |
| Temperature | `ridge` | Linear / Ridge | 1.249 | 1.340 | **+6.81%** | 0.931 | 0.963 |
| Precipitation | `ridge` | Linear / Ridge | 0.301 | 0.422 | **+28.52%** | 0.096 | -0.047 |
| Rain Probability | `random_forest` | Random Forest | 21.194 | 29.065 | **+27.08%** | 8.219 | 0.023 |
| Humidity | `lightgbm` | Gradient Boosting | 6.524 | 7.249 | **+9.99%** | 4.806 | 0.822 |
| UV Index | `ridge` | Linear / Ridge | 0.319 | 0.354 | **+9.80%** | 0.153 | 0.961 |
| Wind Speed | `ridge` | Linear / Ridge | 2.360 | 3.087 | **+23.54%** | 1.774 | 0.060 |
| Wind Vector U | `ridge` | Linear / Ridge | 3.656 | 4.402 | **+16.94%** | 2.855 | 0.171 |
| Wind Vector V | `ridge` | Linear / Ridge | 2.684 | 3.517 | **+23.69%** | 1.980 | 0.170 |

#### London (Mean Val Skill: +16.98% · Wind Dir Circular MAE: 56.4°)
| Metric | Champion | Family | Test RMSE | Baseline RMSE | Test Skill (%) | Test MAE | Test R² |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| US AQI | `ridge` | Linear / Ridge | 9.324 | 14.125 | **+33.99%** | 7.463 | 0.732 |
| Temperature | `ridge` | Linear / Ridge | 2.613 | 3.025 | **+13.60%** | 2.121 | 0.745 |
| Precipitation | `pytorch_lstm` | Deep Learning | 0.440 | 0.602 | **+26.86%** | 0.158 | -0.080 |
| Rain Probability | `ridge` | Linear / Ridge | 37.990 | 50.942 | **+25.42%** | 26.130 | -0.071 |
| Humidity | `random_forest` | Random Forest | 8.702 | 10.813 | **+19.52%** | 6.609 | 0.575 |
| UV Index | `ridge` | Linear / Ridge | 0.287 | 0.313 | **+8.27%** | 0.125 | 0.802 |
| Wind Speed | `lightgbm` | Gradient Boosting | 4.704 | 5.847 | **+19.54%** | 3.798 | 0.184 |
| Wind Vector U | `ridge` | Linear / Ridge | 7.003 | 8.308 | **+15.70%** | 5.595 | 0.292 |
| Wind Vector V | `lightgbm` | Gradient Boosting | 7.373 | 8.963 | **+17.75%** | 5.740 | 0.067 |

*(Note: Slightly negative R² on sparse hourly `precipitation_mm` is mathematically expected for zero-inflated rain distributions when RMSE is minimized conservatively toward the conditional mean; every city's champion still cuts RMSE by **+24.4% to +28.5%** over 24h persistence.)*

---

## 6. Explainability (SHAP & LIME Grounding)

Both global and local explainability are computed for every city's core champions (`21` dual-panel SHAP charts + structured JSON drivers):
- **TreeSHAP / LinearSHAP:** Extracts global Mean `|SHAP|` rankings and exact signed contributions for the latest live 24h forecast. During Lahore's winter smog emergency (`229` projected AQI), SHAP confirms `US AQI (+35.91)`, `PM2.5 (+19.75)`, and `Season DOY cos (+13.61)` as the dominant upward drivers, while Karachi's `116` AQI forecast is steered by `PM2.5 (+9.20)` and `Season DOY cos (+5.32)`.
- **LIME Local Surrogates:** Fits perturbation-based human-readable decision rules (e.g., `US AQI > 175.75 (+28.93)`, `PM2.5 > 83.25 (+27.57)`), independently corroborating SHAP attribution.
- **LLM Grounding:** Top-3 SHAP drivers for AQI and Temperature are injected directly into the **Weather Report Agent** prompt so every news-style broadcast explains why the model made its call without fabricating meteorology.

---

## 7. Agentic Layer Performance Audit (LangGraph + Groq)

AgentWeather orchestrates four specialized nodes inside a single compiled **LangGraph `StateGraph`**:
`Forecast Agent -> Alert Agent -> Drift Agent -> Report Agent`

All shared state and operational telemetry persist to **Hopsworks Feature Groups**: `forecast_ledger` (v1), `agent_call_logs` (v2), and `drift_logs` (v2).

### 7.1 Alert Quality & Multi-Audience Coverage
- **Zero-Hallucination Trigger Architecture:** Hazard severity (`NONE`, `ADVISORY`, `WARNING`, `EMERGENCY`) is evaluated **deterministically** across all 6 metrics (checking both 24h peaks and 24h point forecasts against configured thresholds in `config/thresholds.yaml`). The LLM never decides whether an emergency exists; it translates verified numeric triggers into crisp guidance.
- **Explicit Three-Audience Structure:** Every active alert delivers targeted actions for **General Public**, **Sensitive Groups**, and **Outdoor Workers**.
- **Live Verification Snapshot (25 Dec 2026, 22:51 UTC):**
  - **Lahore (`EMERGENCY`, 2 triggers):** Peak `350.6 US AQI` + `97.5%` humidity/fog risk; advises indoor sealing/N95 respirators for general public & sensitive groups and suspending outdoor work/high-visibility gear for outdoor workers.
  - **Karachi (`ADVISORY`, 1 trigger):** Peak `124.7 US AQI` (Unhealthy for Sensitive Groups); cites exact `124.7` ceiling without inventing values.
  - **London (`ADVISORY`, 1 trigger):** Peak `89.7%` humidity/fog risk; issues low-beam driving and low-visibility work precautions.

### 7.2 News-Style Weather Broadcast Quality
- The **Weather Report Agent** produces a 2-paragraph broadcast-style weather bulletin with a bold dateline headline, covering all six metrics, exact UTC forecast windows, active hazard severity, drift status, and natural-language SHAP attribution.
- Each city report records `report_trigger` (`alert_triggered` vs. `daily_schedule`) to support alert-driven bulletin updates alongside scheduled daily runs.

### 7.3 Drift Detection Performance (Data Drift & Model Drift)
- **Data Drift (Seasonally Matched DOY ±30d):** Compares the trailing 7 days (`168h`) against the **same calendar season** (`2,732` winter hours within `±30` circular days of year) using **Laplace-smoothed PSI** (`warn >= 0.20`, `critical >= 0.35`) and two-sample **Kolmogorov-Smirnov (KS)** tests (`p < 0.01`).
  - **Live Readings:** Karachi `max PSI = 1.1909` (`aqi`, `wind_speed_kmh`, `surface_pressure_hpa` drifted), Lahore `max PSI = 0.7717` (`aqi`, `temperature_c`, `humidity_pct`, `surface_pressure_hpa` drifted), London `max PSI = 1.7120` (all 5 monitored features drifted during an anomalous December low-pressure North Atlantic system where mean pressure dropped from `1014.5 hPa` to `1000.1 hPa`).
  - **Granular Logging (`drift_logs` v2):** Logs **18 individual per-metric event rows per run** (`event_id, city, timestamp, metric, drift_type, score, threshold, status, retrain_recommended, action_taken`).
- **Model Drift (Realized Error vs. Validation RMSE):** Automatically joins mature `forecast_ledger` predictions (once 24h ground truth arrives) against actual observations and flags `DEGRADED` if `live_rmse / val_rmse >= 1.35`. At initial launch (`0` mature 24h pairs), the agent cleanly reports `AWAITING_MATURE_FORECASTS`.
- **Automated Retraining with 20h Cooldown:** When `any_retrain_recommended=true`, `hourly_pipeline.yml` invokes `daily_retrain.yml` via GitHub Actions `workflow_dispatch`, gated by a **20-hour cooldown check** against the most recent retrain run.

### 7.4 LLM Call Telemetry & Failure/Fallback Resilience
| Agent Node | City | Model Served | Status | Fallback Used | Latency (ms) | Total Tokens |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `alert_agent` | Karachi | `openai/gpt-oss-120b` | `ok` | `False` | 1,205.3 | 458 |
| `alert_agent` | Lahore | `openai/gpt-oss-120b` | `ok` | `False` | 1,167.2 | 445 |
| `alert_agent` | London | `openai/gpt-oss-120b` | `ok` | `False` | 1,063.1 | 452 |
| `report_agent` | Karachi | `openai/gpt-oss-120b` | `ok` | `False` | 1,201.6 | 743 |
| `report_agent` | Lahore | `openai/gpt-oss-120b` | `ok` | `False` | 1,201.0 | 737 |
| `report_agent` | London | `openai/gpt-oss-120b` | `ok` | `False` | 1,319.5 | 745 |

- **3-Tier Failover Chain:** `openai/gpt-oss-120b` (primary, `reasoning_effort="low"`) -> `openai/gpt-oss-20b` (secondary model failover) -> **deterministic multi-audience & broadcast templates**.
- **Failure Logging & Injection Test:** Every call logs `prompt_chars`, `prompt_preview`, `response_preview`, `latency_ms`, `status`, `fallback_used`, and `error_message` to `agent_call_logs` v2. `test_llm_failure_injection_triggers_safe_deterministic_fallback` injects a simulated `TimeoutError("Simulated Groq 504 timeout")` and asserts the fallback emits exact peak numbers, addresses all 3 audiences, sets `status="fallback"`, and records the error trace.

---

## 8. Issues Encountered & Engineering Fixes

| # | Issue Encountered | Root Cause | Concrete Fix & Verification |
| :-: | :--- | :--- | :--- |
| 1 | **Seasonal False-Positive Drift** | Comparing trailing December weather against a full 2-year reference flagged normal winter vs. summer temperature shifts as `CRITICAL_DRIFT`. | Implemented circular **Day-of-Year (`DOY ±30d`) seasonal matching** + Laplace bin smoothing (`compute_psi`). Verified via `test_seasonal_reference_avoids_summer_vs_winter_false_drift`. |
| 2 | **Circular Wind Discontinuity Across North** | Standard linear interpolation and scalar MAE treat `359°` and `1°` as `358°` apart, creating false `180°` southerly wind predictions. | Encoded wind into Cartesian `(wind_u, wind_v)` vectors for both imputation and ML targets, reconstructing bearings via `atan2` and scoring with circular angular MAE. Verified via unit tests. |
| 3 | **Stale Ground-Station AQI Corruption** | AQICN stations occasionally freeze for hours/days; naive fusion overwrote fresh Open-Meteo hourly AQI with stale readings. | Added explicit station timestamp freshness gate before merging AQICN payloads (`test_stale_aqicn_does_not_overwrite_missing_aqi`). |
| 4 | **Groq Reasoning-Token Truncation & Model Availability** | `openai/gpt-oss-120b` consumes completion budget on internal reasoning tokens when `max_completion_tokens` is tight, causing empty message content. | Configured `reasoning_effort="low"`, enforced `max_completion_tokens >= 750`, and wired automatic failover to `openai/gpt-oss-20b` plus deterministic templates. |
| 5 | **Hopsworks Feature Group Schema Evolution** | Adding `prompt_preview` to `agent_call_logs` and refactoring `drift_logs` into per-metric event rows conflicted with existing Hudi v1 schemas. | Version-bumped both Feature Groups cleanly to **`version=2`** (`agent_call_logs` v2, `drift_logs` v2) and verified full Hudi materialization live. |
| 6 | **Streamlit SVG Sanitization & Widget Double-Click Bug** | Streamlit's `st.html()` sanitizer stripped inline `<svg>` weather gauges; passing a dynamic `default=` to `st.segmented_control` caused first-click resets; tight top padding hid navigation behind Streamlit's header. | Encoded all vector instruments (AQI Arc Gauge, Wind Compass, Sparklines, LangGraph Flow) as base64 `data:image/svg+xml` `<img>` elements; wrapped `st.segmented_control` with stable `st.session_state` keys (`_stable_segmented`); migrated all charts to Streamlit 1.69 native `st.echarts_chart` (Apache ECharts 6.1) + PyDeck. |
| 7 | **GitHub Bot Commit Pollution & Hopsworks Live-Read Latency** | Hourly commits to `main` would create ~720 bot commits/month and `.git` binary bloat; live Hopsworks reads from Streamlit would suffer 5–15s ArrowFlight latency and RAM pressure. | Adopted **Option B1**: GitHub Actions publishes snapshots to a single-commit force-pushed orphan **`live-data`** branch while keeping `main` spotless and dashboard loads `<200 ms`; split `requirements.txt` (UI-only) from `requirements-pipeline.txt` (ML/CI). |

---

## 9. Architectural Decision Log (Options Considered, Chosen & Rejected)

A full decision record is maintained in `docs/DECISIONS.md` (`ADR-001` through `ADR-013`). Key architectural trade-offs:

| Decision Area | Chosen Option | Rejected Alternatives & Rationale |
| :--- | :--- | :--- |
| **Dashboard Stack & Hosting (`ADR-012`)** | **A1 — Redesigned Streamlit (`app.py`) on Streamlit Community Cloud** (using native `st.echarts_chart`, `st.pydeck_chart`, and base64 SVG instruments) | • *React/Vercel Only (A3):* Rejected despite zero hibernation because the project specification explicitly lists `Streamlit or Gradio` as a required technology.<br>• *Hybrid Streamlit + React/Vercel (A2):* Rejected to avoid splitting effort across two synchronized frontends and to keep one unambiguous submission URL.<br>• *Hugging Face Spaces (Free):* Rejected because native Streamlit SDK was deprecated (Apr 2025) and Docker/CPU Spaces require PRO ($9/mo).<br>• *Render (Free):* Rejected due to aggressive 15-minute idle spin-down vs. Streamlit Cloud's 12-hour idle window with 1-click visitor wake-up directly on the URL. |
| **Live Data Serving Path (`ADR-012`)** | **B1 — Single-Commit Orphan `live-data` Branch** read over HTTPS (`raw.githubusercontent.com`) with local `artifacts/` fallback | • *Direct Live Hopsworks Queries in Streamlit (B2):* Rejected not due to storage limits (usage is `<150 MB` vs. multi-GB capacity), but due to capped serverless compute latency (5–15s Hudi/ArrowFlight reads) and `hopsworks` SDK RAM overhead inside Streamlit Cloud.<br>• *Hourly Commits to `main` (B3):* Rejected to prevent ~720 bot commits/month, local `git pull` conflicts, and binary PNG history bloat. |
| **Drift Retrain Trigger (`ADR-013`)** | **Cooldown-Guarded `workflow_dispatch` (20h gate) via ephemeral `${{ github.token }}` (`actions: write`)** | • *Uncapped Hourly Retrain on Drift:* Rejected because multi-day winter smog or North Atlantic low-pressure events keep PSI elevated for days, wasting compute retraining 24 times/day.<br>• *Long-Lived GitHub PAT in `.env` / Secrets:* Rejected because GitHub natively authorizes same-repo `workflow_dispatch` via the short-lived built-in `GITHUB_TOKEN` (least-privilege security, zero token rotation, and cleaner `.env.example`). |
| **LLM Inference Stack** | **Groq API (`openai/gpt-oss-120b` -> `openai/gpt-oss-20b` -> Deterministic Templates)** | • *Unstructured LLM-Only Alerting:* Rejected because hazard detection must be 100% deterministic and zero-hallucination; LLMs are strictly scoped to narrative synthesis grounded in verified thresholds and SHAP drivers. |

---

## 10. Automated Test Suite Summary

All 22 tests pass cleanly (`pytest -v` — 0 warnings):
- `tests/test_config.py` (3 tests): 3 contrasting climates, all 6 metric hazards, settings defaults.
- `tests/test_data_cleaner.py` (5 tests): tiered imputation (short/medium/long), circular wind interpolation across North, physical bounds nullification, stale AQICN rejection, synthetic peak-preservation benchmark.
- `tests/test_eda.py` (1 test): end-to-end EDA JSON + all 5 dark-theme audit charts.
- `tests/test_features.py` (3 tests): wind vector decomposition/reconstruction roundtrip, counterfactual zero-data-leakage proof, 24h target shift + inference-only tail isolation.
- `tests/test_models.py` (4 tests): chronological split integrity, vectorized 24h SARIMAX rollout parity, circular wind direction MAE across North, mini 5-family tournament + SHAP/LIME integration.
- `tests/test_agents.py` (5 tests): deterministic smog/heat hazard thresholds, synthetic PSI/KS drift detection, seasonal DOY reference avoiding winter-vs-summer false drift, HTTP 504 failure injection verifying 3-audience deterministic fallback + `prompt_preview` logging, full end-to-end LangGraph orchestration.
- `tests/test_dashboard_data.py` (1 test): validates all JSON artifacts, 3-audience alerts, `report_trigger`, `failed_agent_calls`, `prompt_preview`, and granular `drift_events` schemas.