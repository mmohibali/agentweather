from agentweather.config import get_settings, load_cities, load_thresholds


def test_cities_loaded_with_three_contrasting_climates():
    cities = load_cities()
    assert set(cities.keys()) == {"karachi", "lahore", "london"}
    assert cities["karachi"].country == "Pakistan"
    assert cities["lahore"].country == "Pakistan"
    assert cities["london"].country == "United Kingdom"


def test_all_six_metric_hazards_configured():
    cfg = load_thresholds()
    hazards = cfg["hazards"]
    expected = {
        "aqi",
        "temperature_c",
        "precipitation_mm",
        "rain_probability_pct",
        "humidity_pct",
        "uv_index",
        "wind_speed_kmh",
    }
    assert expected.issubset(set(hazards.keys()))
    assert cfg["pipeline"]["forecast_horizon_hours"] == 24
    assert cfg["pipeline"]["backfill_days"] == 730


def test_settings_loads_defaults():
    settings = get_settings()
    assert settings.hopsworks_project_name
    assert settings.groq_primary_model