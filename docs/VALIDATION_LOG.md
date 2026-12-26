# AgentWeather — Verification & Experiment Log

Timestamped record of unit tests, live API audits, backfill statistics, model benchmarks, and agent failure tests. Used as the primary evidence source for `REPORT.md`.

---

## 1. Multi-Source Live API Smoke Test & Ingestion Audit
- **Timestamp (UTC):** 2026-12-23 20:00:00 UTC
- **Branch:** `feat/multi-source-ingestion`
- **Unit Test Suite:** `pytest -v` — **8 / 8 passed** (7.80s)
  - Config & hazard schema validation (3 tests)
  - Tiered imputation: short 2h linear/log, medium 6h same-hour-yesterday, long 30h preserved as NaN (1 test)
  - Circular wind direction interpolation across North wrap-around 358° -> 2° (1 test)
  - Physical bounds enforcement (1 test)
  - AQICN 6-hour staleness gate preventing stale overwrite (1 test)
  - Synthetic peak-preservation imputation benchmark (>0.85 peak ratio) (1 test)

### Live 3-City Observation Snapshot (`scripts/smoke_test_apis.py`)

| City | Rows Fetched | Temp (°C) | Humidity (%) | US AQI (Open-Meteo) | UV | Wind | OWM Temp Delta | AQICN Reading | AQICN Stale (>6h) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Karachi** | 93 | 16.3 | 44.0 | 123.0 | 0.0 | 8.3 km/h @ 356.0° | -1.24°C | 161.0 | **True** |
| **Lahore** | 93 | 12.5 | 91.0 | 283.0 | 0.0 | 0.5 km/h @ 315.0° | +0.49°C | 34.0 | **True** |
| **London** | 93 | 11.9 | 80.0 | 42.0 | 0.0 | 16.6 km/h @ 248.0° | +0.04°C | 61.0 | **False** |

### Key Empirical Findings
1. **Staleness Gate Prevented Severe Smog Under-Reporting (Lahore):** Open-Meteo recorded **AQI 283.0** (Very Unhealthy winter smog under 91% humidity and near-calm 0.5 km/h wind), whereas the local AQICN station returned a stale reading of **34.0** (`stale=True`). Naive source averaging would have masked an active emergency alert by ~125 AQI points.
2. **Circular Wind Wrap-Around Confirmed in Production (Karachi):** Live wind direction read **356.0°** (4° from North wrap-around), directly validating our $(u, v)$ vector decomposition design.
3. **Cross-Source Calibration Confirmed (London):** OpenWeather agreed with Open-Meteo within **0.04°C**, and AQICN returned a fresh station reading (`stale=False`).

---

## 2. Leak-Free Feature Engineering & Hopsworks Backfill Audit
- **Timestamp (UTC):** 2026-12-24 19:15 UTC (2026-12-25 00:15 PKT)
- **Branch:** `feat/feature-store-backfill`
- **Unit Test Suite:** `pytest -v` — **11 / 11 passed, 0 warnings** (1.84s)
  - Counterfactual future-perturbation test verified bit-for-bit zero data leakage across 40+ engineered features.
  - Circular wind vector $(u, v)$ decomposition/reconstruction roundtrip verified to $10^{-6}$ tolerance.

### Hopsworks Materialization Summary (`agentweather_mmohibali`)

| City | Date Range (UTC) | Raw Rows | Feature Rows | Imputed Rows | Anomaly Flagged |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Karachi** | 2024-12-24 -> 2026-12-24 | 17,540 | 17,540 | 0 | None |
| **Lahore** | 2024-12-24 -> 2026-12-24 | 17,540 | 17,540 | 9 | `aqi > 500` nullified & imputed (9 hrs) |
| **London** | 2024-12-24 -> 2026-12-24 | 17,540 | 17,540 | 0 | None |
| **Total** | **2 Full Years** | **52,620** | **52,620** | **9 (0.017%)** | **Both FGs `SUCCEEDED`** |

- **Hourly Ingestion Dry Run (`scripts/hourly_ingest.py`):** Upserted **144 rows** (trailing 48h × 3 cities) into `raw_observations` and `weather_features`; total wall-clock runtime ~6 minutes (comfortably within GitHub Actions hourly schedule).

---

## 3. Exploratory Data Analysis & Synthetic Imputation Audit
- **Timestamp (PKT):** 2026-12-25 04:02 PKT
- **Branch:** `analysis/eda-imputation-audit`
- **Unit Test Suite:** `pytest -v` — **12 / 12 passed, 0 warnings** (12.65s)
- **Artifacts Generated:** `artifacts/eda/eda_summary.json`, `imputation_audit.json`, and 5 dark-theme charts.

### 24h Predictability Ranking (Mean 24h Autocorrelation Across 3 Cities)
1. **Precipitation (`precipitation_mm`):** `ACF(24h) = 0.056` *(Hardest — episodic, 85.9–92.8% zero hours)*
2. **Wind Speed (`wind_speed_kmh`):** `ACF(24h) = 0.464` *(Karachi sea breeze `0.693` vs. Lahore `0.358`, London `0.341`)*
3. **US AQI (`aqi`):** `ACF(24h) = 0.729` *(Lahore exceeds advisory 87.53% of hours; max 500.0)*
4. **Humidity (`humidity_pct`):** `ACF(24h) = 0.848`
5. **UV Index (`uv_index`):** `ACF(24h) = 0.951`
6. **Temperature (`temperature_c`):** `ACF(24h) = 0.953` *(Strongest diurnal persistence)*

### Diurnal-Balanced Synthetic Imputation Audit (Stride-35 Gap Masking, 48 Short / 192 Medium Points)

| City | AQI 2h MAE | AQI 2h Peak Ratio | AQI 8h MAE | AQI 8h Peak Ratio | UV 2h MAE | UV 8h MAE | Wind 8h Peak Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Karachi** | 0.625 | **1.000** | 12.052 | 0.783 | 0.315 | 0.133 | **0.982** |
| **Lahore** | 0.831 | **1.000** | 20.161 | 1.105 | 0.177 | 0.118 | 0.704 |
| **London** | 0.309 | **0.997** | 11.026 | 1.002 | 0.073 | 0.059 | 0.648 |

- **Empirical Takeaway:** Log-scale 2h interpolation preserves AQI peaks with virtually zero attenuation (`0.997–1.000`). Same-hour-yesterday outperforms linear chord interpolation on midday UV arcs due to solar concavity, while lower 8h peak ratios on London/Lahore wind (`0.648–0.704`) confirm the necessity of excluding imputed targets during training.

---

## 4. Multi-Family Model Training Suite, Registry Promotion & SHAP/LIME Audit
- **Timestamp (PKT):** 2026-12-25 04:32–05:15 PKT
- **Branch:** `feat/model-training-suite`
- **Unit Test Suite:** `pytest -v` — **16 / 16 passed, 0 warnings** (66.21s)
- **Split (Per City, 17,516 Usable Rows, 113 Features):**
  - Train (70%): 12,261 rows (`2024-12-24` -> `2026-05-18`)
  - Validation (15%): 2,627 rows (`2026-05-18` -> `2026-09-05`, Summer/Monsoon)
  - Test (15%): 2,628 rows (`2026-09-05` -> `2026-12-23`, Autumn/Winter)
- **Hopsworks Model Registry Promotions (v1):**
  - `agentweather_karachi_bundle/1` — Mean Val Skill: **+12.90%** | Wind Dir Circular MAE: **31.70°**
  - `agentweather_lahore_bundle/1` — Mean Val Skill: **+18.09%** | Wind Dir Circular MAE: **57.86°**
  - `agentweather_london_bundle/1` — Mean Val Skill: **+16.98%** | Wind Dir Circular MAE: **56.39°**

### Out-of-Sample Test Set Champion Benchmarks (vs. 24h Persistence Baseline)

| City | Metric | Champion | Test RMSE | Base RMSE | Test Skill | Test MAE | Test $R^2$ | Extra |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Karachi** | US AQI | `lightgbm` | 13.881 | 18.088 | **+23.3%** | 10.373 | 0.622 | — |
| **Karachi** | Temperature (°C) | `random_forest` | 1.168 | 1.200 | +2.7% | 0.854 | 0.922 | — |
| **Karachi** | Precipitation (mm/h) | `pytorch_lstm` | 0.053 | 0.070 | **+24.4%** | 0.010 | -0.059 | — |
| **Karachi** | Rain Prob (%) | `random_forest` | 15.333 | 20.644 | **+25.7%** | 5.642 | 0.129 | AUC `0.858`, Brier `0.024` |
| **Karachi** | Humidity (%) | `lightgbm` | 13.040 | 14.312 | +8.9% | 9.452 | 0.668 | — |
| **Karachi** | UV Index | `lightgbm` | 0.336 | 0.348 | +3.5% | 0.134 | 0.977 | — |
| **Karachi** | Wind Speed (km/h) | `ridge` | 2.762 | 3.073 | +10.1% | 2.111 | 0.395 | Dir MAE `31.7°` |
| **Lahore** | US AQI | `lightgbm` | 31.013 | 31.581 | +1.8% | 21.186 | 0.536 | Ridge Test $R^2$ `0.689` |
| **Lahore** | Temperature (°C) | `ridge` | 1.249 | 1.340 | +6.8% | 0.931 | 0.963 | — |
| **Lahore** | Precipitation (mm/h) | `ridge` | 0.301 | 0.422 | **+28.5%** | 0.096 | -0.047 | — |
| **Lahore** | Rain Prob (%) | `random_forest` | 21.194 | 29.065 | **+27.1%** | 8.219 | 0.023 | AUC `0.714`, Brier `0.045` |
| **Lahore** | Humidity (%) | `lightgbm` | 6.524 | 7.249 | +10.0% | 4.806 | 0.822 | — |
| **Lahore** | UV Index | `ridge` | 0.319 | 0.354 | +9.8% | 0.153 | 0.961 | — |
| **Lahore** | Wind Speed (km/h) | `ridge` | 2.360 | 3.087 | **+23.5%** | 1.774 | 0.060 | Dir MAE `57.9°` |
| **London** | US AQI | `ridge` | 9.324 | 14.125 | **+34.0%** | 7.463 | 0.732 | — |
| **London** | Temperature (°C) | `ridge` | 2.613 | 3.025 | +13.6% | 2.121 | 0.745 | — |
| **London** | Precipitation (mm/h) | `pytorch_lstm` | 0.440 | 0.602 | **+26.9%** | 0.158 | -0.080 | — |
| **London** | Rain Prob (%) | `ridge` | 37.990 | 50.942 | **+25.4%** | 26.130 | -0.071 | Brier `0.144` vs `0.260` |
| **London** | Humidity (%) | `random_forest` | 8.702 | 10.813 | **+19.5%** | 6.609 | 0.575 | — |
| **London** | UV Index | `ridge` | 0.287 | 0.313 | +8.3% | 0.125 | 0.802 | — |
| **London** | Wind Speed (km/h) | `lightgbm` | 4.704 | 5.847 | **+19.5%** | 3.798 | 0.183 | Dir MAE `56.4°` |

- **Explainability Artifacts:** 21 dual-panel SHAP charts (`artifacts/explainability/shap_<city>_<metric>.png`) + `explainability_summary.json` (SHAP global/local + LIME local rules for all 21 headline pairs).

---

## 5. 4-Agent LangGraph Orchestration, Failure Injection & Hopsworks Audit Persistence
- **Timestamp (PKT):** 2026-12-25 20:00–20:49 PKT
- **Branch:** `feat/langgraph-agent-layer`
- **Unit Test Suite:** `pytest -v` — **21 / 21 passed, 0 warnings** (54.81s)
  - Verified deterministic 6-metric hazard thresholds, synthetic covariate shift detection, seasonal DOY±30d reference guard (preventing summer-vs-winter false drift), Groq timeout failure injection -> deterministic fallback, and end-to-end LangGraph execution.
- **Hopsworks Audit Persistence (`--persist-hopsworks`):** All 5 Feature Groups materialized cleanly (`raw_observations`, `weather_features`, `forecast_ledger`, `agent_call_logs`, `drift_logs`).
- **Live Groq Telemetry (`openai/gpt-oss-120b`, 6/6 `status=ok`, `fallback_used=False`):**
  - Alert Agent latency: **1.05s** avg (366–401 tokens/call) across Karachi (`ADVISORY`, peak AQI 124.7), Lahore (`EMERGENCY`, peak AQI 350.6 & humidity 97.5%), and London (`ADVISORY`, peak humidity 89.7%).
  - Report Agent latency: **1.34s** avg (859–898 tokens/call), citing real SHAP drivers and exact UTC forecast windows (`24 Dec 2026, 19:00 UTC -> 25 Dec 2026, 19:00 UTC`).
- **Seasonally Matched Laplace-Smoothed Drift Monitor (`seasonal_doy_pm30d`, 2,732 ref hours):**
  - **Karachi:** `max_psi = 1.1909` (down from 6.1466 raw; Temp `0.0830` & Humidity `0.1348` healthy; shifted on AQI/wind/pressure).
  - **Lahore:** `max_psi = 0.7717` (down from 5.6850 raw; Wind `0.0282` healthy; shifted on AQI/temp/humidity/pressure).
  - **London:** `max_psi = 1.7120` (down from 3.6732 raw; captures active Atlantic low-pressure anomaly at `1000.06 hPa` vs `1014.53 hPa` baseline).
  
  ---

## 6. Streamlit Operational Console & GitHub Actions CI/CD
- **Timestamp (PKT):** 2026-12-26 00:30 PKT
- **Branch:** `feat/dashboard-and-cicd`
- **Unit & Artifact Contract Tests:** `pytest -v` — **22 / 22 passed, 0 warnings**
- **Dashboard Visual QA (`http://localhost:8501`):**
  - Audited all 5 tabs across Karachi, Lahore, and London (`24h Forecast & Alerts`, `Agent Briefings & Logs`, `Model Tournament`, `SHAP & LIME Explainability`, `EDA & Drift Monitor`).
  - Resolved metric value truncation (`8.5 k...`, `CRITICAL...`, `AWAITING...`), vertical Plotly x-axis ticks, duplicate Tab 2 subheading, and CORS startup notice.
- **GitHub Actions Workflows Configured:** `ci_tests.yml` (push/PR pytest), `hourly_pipeline.yml` (stateless hourly ingest + 4-agent LangGraph refresh), and `daily_retrain.yml` (daily 5-family Champion/Challenger retrain).

---

## 7. Console Redesign, v2 Rubric Hardening & Dependency Split
- **Timestamp (PKT):** 2026-12-26 05:30 PKT
- **Branch:** `feat/dashboard-and-cicd`
- **Automated Verification:** `pytest -v` — **22 / 22 passed, 0 warnings** (`Streamlit 1.69.0`)
- **Hopsworks v2 Persistence:** `forecast_ledger` (3 rows), `agent_call_logs` v2 (6 rows with `prompt_preview`, 0 live failures), and `drift_logs` v2 (18 granular per-metric event rows) materialized cleanly.
- **Dashboard Visual QA (`http://localhost:8501`):**
  - Audited all 6 redesigned views (`Overview`, `Forecast & Broadcast`, `Agent Ops`, `Model Tournament`, `SHAP & LIME`, `Drift & EDA`) across Karachi, Lahore, and London.
  - Resolved SVG sanitization (base64 data URIs), single-click segmented navigation (`_stable_segmented`), zero-scroll compact sidebar, 3-city PyDeck framing (`zoom=1.35` with arcs), full-bleed AQI/Wind hero cards, inner-labeled donut counts, and Karachi PSI threshold separation.
- **Packaging & Documentation:** Split `requirements.txt` (UI-only) from `requirements-pipeline.txt` (ML/CI); added `docs/architecture.svg`, `REPORT.md`, and final `README.md`.