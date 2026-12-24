# AgentWeather

Automated multi-city, multi-metric weather and air-quality forecasting system predicting **AQI, Temperature, Precipitation (mm & rain probability), Humidity, UV Index, and Wind (speed & direction)** 24 hours ahead for **Karachi, Lahore, and London**.

Built on an end-to-end serverless ML stack (**Hopsworks Feature Store & Model Registry**, **GitHub Actions CI/CD**, **LangGraph 4-agent reasoning layer**, **SHAP/LIME explainability**, and **Streamlit**).

## Architecture Roadmap
- [x] Package scaffold, dependency manifest, and environment template
- [x] Multi-city configuration, deterministic hazard thresholds, and Architecture Decision Records
- [x] Multi-source ingestion (Open-Meteo, OpenWeather, AQICN), UTC alignment, and tiered imputation
- [x] Leak-free feature engineering and 2-year Hopsworks Feature Store backfill
- [x] Exploratory Data Analysis and synthetic peak-preservation imputation audit
- [ ] Multi-family training suite (SARIMAX, Ridge, Random Forest, LightGBM, PyTorch LSTM) + SHAP/LIME
- [ ] 4-Agent LangGraph orchestration (Forecast, Alert, Drift, Weather Report)
- [ ] Automated hourly ingestion and daily/drift-triggered GitHub Actions pipelines
- [ ] Live Streamlit broadcast dashboard
- [ ] Technical evaluation report (`REPORT.md`)

## Local Setup
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
copy .env.example .env  # fill in your API keys
pytest