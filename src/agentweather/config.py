from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"


class CityConfig(BaseModel):
    key: str
    display_name: str
    country: str
    role: str
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    timezone: str
    aqicn_query: str
    climate_notes: str


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    hopsworks_host: str = "eu-west.cloud.hopsworks.ai"
    hopsworks_project_name: str = "agentweather_mmohibali"
    hopsworks_api_key: str = ""

    groq_api_key: str = ""
    groq_primary_model: str = "llama-3.3-70b-versatile"
    groq_fallback_model: str = "llama-3.1-8b-instant"

    openweather_api_key: str = ""
    aqicn_api_key: str = ""

    github_token: str = ""
    github_repo: str = "mmohibali/agentweather"


def load_cities(config_path: Path = CONFIG_DIR / "cities.yaml") -> dict[str, CityConfig]:
    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return {
        key: CityConfig(key=key, **payload)
        for key, payload in raw.get("cities", {}).items()
    }


def load_thresholds(config_path: Path = CONFIG_DIR / "thresholds.yaml") -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_settings() -> Settings:
    return Settings()