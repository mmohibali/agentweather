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

