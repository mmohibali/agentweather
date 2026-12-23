from __future__ import annotations

import logging

from agentweather.config import get_settings, load_cities
from agentweather.data.pipeline import collect_live_city_window

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def main() -> None:
    settings = get_settings()
    cities = load_cities()

    for key, city in cities.items():
        df = collect_live_city_window(city, settings, past_days=3)
        latest = df.iloc[-1]
        print(f"\n=== {city.display_name} ({len(df)} hourly rows) ===")
        print(
            f"Latest UTC: {latest['timestamp']} | Temp: {latest['temperature_c']}°C | "
            f"Humidity: {latest['humidity_pct']}% | AQI: {latest['aqi']} | "
            f"UV: {latest['uv_index']} | Wind: {latest['wind_speed_kmh']} km/h @ {latest['wind_direction_deg']}°"
        )
        print(
            f"Sources: weather={latest['weather_source']}, aqi={latest['aqi_source']} | "
            f"OWM temp delta={latest['owm_temp_delta_c']}°C | "
            f"AQICN={latest['aqicn_aqi']} (stale={latest['aqicn_is_stale']})"
        )


if __name__ == "__main__":
    main()