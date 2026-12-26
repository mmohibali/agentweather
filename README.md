# AgentWeather

Serverless multi-city weather and air-quality forecasting platform predicting **six atmospheric metrics 24 hours ahead** across **Karachi**, **Lahore**, and **London**—combining **Hopsworks Feature Store & Model Registry**, a **5-family ML tournament** (SARIMAX, Ridge, Random Forest, LightGBM, PyTorch LSTM), **SHAP & LIME explainability**, a **4-agent LangGraph layer** on Groq, **GitHub Actions CI/CD**, and an operational **Streamlit** console.

> **Live Dashboard:** `https://<your-app-name>.streamlit.app` *(updated immediately upon Streamlit Community Cloud deployment)*  
> **Full Technical Report:** [`REPORT.md`](REPORT.md) · **Architectural Decisions:** [`docs/DECISIONS.md`](docs/DECISIONS.md) · **Validation Log:** [`docs/VALIDATION_LOG.md`](docs/VALIDATION_LOG.md)

---

## System Architecture

![AgentWeather System Architecture](docs/architecture.svg)

---

## Benchmark Highlights (2-Year Hourly Archive, 113 Features)

Evaluated on strict chronological **70 / 15 / 15** splits (`12,261` train / `2,627` val / `2,628` test rows per city) against a **24-hour naive persistence baseline**:

| Station | Climate Regime | Mean Val Skill vs. 24h Persistence | Held-Out Targets Beating Baseline | Wind Dir Circular MAE |
| :--- | :--- | :---: | :---: | :---: |
| **Karachi** | Arid Coastal (Arabian Sea) | **+12.90%** | 8 / 9 | 31.7° |
| **Lahore** | Semi-Arid Indo-Gangetic Basin | **+18.09%** | 9 / 9 | 57.9° |
| **London** | Temperate Maritime (Atlantic) | **+16.98%** | 9 / 9 | 56.4° |
| **Network Mean** | 3 Contrasting Climates | **+15.99%** | **26 / 27 test (27 / 27 val)** | **48.7°** |

---

## Operational Console Views (`app.py`)

1. **Overview:** Interactive 3-city PyDeck geospatial network map with telemetry arcs, priority hazard spotlight, 3-city station strip with 24h AQI sparklines, and multi-city ECharts trajectory overlay.
2. **Forecast & Broadcast:** Full-bleed vector SVG **EPA AQI Arc Gauge** and **360° Wind Vector Compass**, 6-metric telemetry dock, Groq **News-Style Weather Broadcast** grounded in SHAP drivers, **3-Audience Safety Alert** cards (`General Public`, `Sensitive Groups`, `Outdoor Workers`), and 2×3 hourly ECharts curves.
3. **Agent Ops:** Live 4-node LangGraph execution flow SVG, Groq latency breakdown, explicit **Failed Agent Calls & Failover Log**, Hopsworks `agent_call_logs` v2 table, and interactive Prompt/Response inspector.
4. **Model Tournament:** Test skill horizontal bars, Champion wins donut chart, full 9-target benchmark table, and head-to-head Validation vs. Test RMSE family comparator.
5. **SHAP & LIME:** Interactive diverging SHAP attribution and LIME surrogate rule charts paired with high-DPI Global Mean `|SHAP|` plates.
6. **Drift & EDA:** Horizontal seasonal PSI chart with `0.20` / `0.35` dashed thresholds, Covariate Shift Diagnostics, filterable `drift_logs` v2 event table, and tabbed 2-year EDA & Imputation Peak Audit gallery.

---

## Repository Layout

```text
agentweather/
├── app.py                        # Redesigned Streamlit operational console
├── requirements.txt              # Lightweight UI-only deps for Streamlit Cloud
├── requirements-pipeline.txt     # Full ML, Hopsworks, LangGraph & test deps for CI/local
├── .streamlit/config.toml        # Dark atmospheric theme configuration
├── config/
│   ├── cities.yaml               # Karachi, Lahore, London coordinates & regimes
│   └── thresholds.yaml           # 6-metric hazard tiers & drift thresholds
├── src/agentweather/
│   ├── ingestion/                # Open-Meteo, OpenWeather, AQICN clients & cleaner
│   ├── eda/                      # 2-year multi-city EDA & imputation peak audit
│   ├── features/                 # 113 leak-free features + Hopsworks v2 store
│   ├── models/                   # 5-family tournament, registry gate, SHAP & LIME
│   └── agents/                   # LangGraph StateGraph (Forecast/Alert/Drift/Report + Groq failover)
├── scripts/                      # backfill_history.py, hourly_ingest.py, train_models.py, run_agents.py
├── .github/workflows/            # ci_tests.yml, hourly_pipeline.yml, daily_retrain.yml
├── tests/                        # 22 unit, leakage, failure-injection & contract tests
├── docs/                         # DECISIONS.md (ADR-001..013), VALIDATION_LOG.md
└── REPORT.md                     # Complete technical & evaluation report
```

---

## Local Setup & Execution

```bash
git clone [https://github.com/mmohibali/agentweather.git](https://github.com/mmohibali/agentweather.git)
cd agentweather
python -m venv .venv
.venv\Scripts\activate                   # Windows (or: source .venv/bin/activate)
pip install -r requirements-pipeline.txt
pip install -e .
cp .env.example .env                     # Fill HOPSWORKS_*, GROQ_API_KEY, OPENWEATHER_API_KEY, AQICN_API_KEY
```

### Run Verification & Launch Locally
```bash
pytest -v                                         # 22/22 tests
python scripts/run_agents.py --persist-hopsworks  # Live 4-agent LangGraph run
streamlit run app.py                              # http://localhost:8501
```

### Automated GitHub Actions Secrets
Configure these repository secrets under **Settings → Secrets and variables → Actions** to enable hourly ingestion, drift-triggered retraining (20h cooldown), and orphan `live-data` publishing:
- `HOPSWORKS_HOST` (`eu-west.cloud.hopsworks.ai`)
- `HOPSWORKS_PROJECT_NAME`
- `HOPSWORKS_API_KEY`
- `GROQ_API_KEY`
- `OPENWEATHER_API_KEY`
- `AQICN_API_KEY`
> **Zero-PAT Security Note:** No Personal Access Token or custom `GITHUB_TOKEN` secret is required—`hourly_pipeline.yml` dispatches drift-triggered retraining and pushes to `live-data` using GitHub's built-in ephemeral `${{ github.token }}` scoped strictly to `contents: write` and `actions: write`.