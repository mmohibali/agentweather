from __future__ import annotations

import logging
from typing import Any, Sequence

import hopsworks
import pandas as pd

from agentweather.config import Settings

logger = logging.getLogger(__name__)


def _normalize_for_hopsworks(
    df: pd.DataFrame,
    datetime_cols: Sequence[str] = (),
) -> pd.DataFrame:
    """Normalize column names, UTC timestamps, and nullable dtypes for Hopsworks offline storage."""
    out = df.copy()
    out.columns = [c.lower() for c in out.columns]
    dt_targets = {c.lower() for c in datetime_cols}

    for col in out.columns:
        if col in dt_targets or pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = pd.to_datetime(out[col], utc=True)
        elif pd.api.types.is_bool_dtype(out[col]):
            out[col] = out[col].astype(bool)
        elif out[col].dtype == "object":
            out[col] = out[col].fillna("").astype(str)
    return out


class HopsworksStore:
    """Managed interface to Hopsworks Feature Store and Model Registry."""

    RAW_FG = "raw_observations"
    FEATURES_FG = "weather_features"
    FORECAST_LEDGER_FG = "forecast_ledger"
    AGENT_LOGS_FG = "agent_call_logs"
    DRIFT_LOGS_FG = "drift_logs"

    def __init__(self, settings: Settings) -> None:
        if not settings.hopsworks_api_key:
            raise ValueError("HOPSWORKS_API_KEY is missing from environment/.env")
        self.settings = settings
        self._project: Any = None
        self._fs: Any = None
        self._mr: Any = None

    def connect(self) -> "HopsworksStore":
        if self._project is None:
            logger.info(
                "Connecting to Hopsworks project '%s' at %s",
                self.settings.hopsworks_project_name,
                self.settings.hopsworks_host,
            )
            self._project = hopsworks.login(
                host=self.settings.hopsworks_host,
                project=self.settings.hopsworks_project_name,
                api_key_value=self.settings.hopsworks_api_key,
            )
            self._fs = self._project.get_feature_store()
            self._mr = self._project.get_model_registry()
        return self

    @property
    def fs(self) -> Any:
        if self._fs is None:
            self.connect()
        return self._fs

    @property
    def mr(self) -> Any:
        if self._mr is None:
            self.connect()
        return self._mr

    def _get_or_create_fg(
        self,
        name: str,
        primary_key: list[str],
        event_time: str,
        description: str,
        version: int = 1,
    ) -> Any:
        return self.fs.get_or_create_feature_group(
            name=name,
            version=version,
            primary_key=primary_key,
            event_time=event_time,
            description=description,
            online_enabled=False,
            time_travel_format="HUDI",
        )

    def upsert_raw_observations(self, df: pd.DataFrame, wait: bool = True) -> None:
        clean = _normalize_for_hopsworks(df, datetime_cols=("timestamp",))
        if "timestamp_epoch" not in clean.columns:
            clean["timestamp_epoch"] = (clean["timestamp"].astype("int64") // 10**9).astype("int64")
        fg = self._get_or_create_fg(
            name=self.RAW_FG,
            primary_key=["city", "timestamp_epoch"],
            event_time="timestamp",
            description="Fused, UTC-aligned, and tiered-imputed hourly weather and AQI observations.",
        )
        fg.insert(clean, wait=wait)
        logger.info("Upserted %d rows into '%s'.", len(clean), self.RAW_FG)

    def upsert_features(self, df: pd.DataFrame, wait: bool = True) -> None:
        clean = _normalize_for_hopsworks(df, datetime_cols=("timestamp",))
        fg = self._get_or_create_fg(
            name=self.FEATURES_FG,
            primary_key=["city", "timestamp_epoch"],
            event_time="timestamp",
            description="Leak-free engineered features and 24h shifted targets for Karachi, Lahore, and London.",
        )
        fg.insert(clean, wait=wait)
        logger.info("Upserted %d rows into '%s'.", len(clean), self.FEATURES_FG)

    def read_features(self, city: str | None = None, version: int = 1) -> pd.DataFrame:
        fg = self.fs.get_feature_group(name=self.FEATURES_FG, version=version)
        df = fg.read()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        if city is not None:
            df = df[df["city"] == city].copy()
        return df.sort_values(["city", "timestamp"]).reset_index(drop=True)

    def append_forecast_ledger(self, df: pd.DataFrame, wait: bool = True) -> None:
        clean = _normalize_for_hopsworks(
            df, datetime_cols=("forecast_made_at", "origin_timestamp", "target_timestamp")
        )
        fg = self._get_or_create_fg(
            name=self.FORECAST_LEDGER_FG,
            primary_key=["forecast_id"],
            event_time="forecast_made_at",
            description="Immutable ledger of every hourly 24h forecast produced by the Forecast Agent.",
        )
        fg.insert(clean, wait=wait)
        logger.info("Logged %d rows into '%s'.", len(clean), self.FORECAST_LEDGER_FG)

    def append_agent_call_logs(self, df: pd.DataFrame, wait: bool = True) -> None:
        clean = _normalize_for_hopsworks(df, datetime_cols=("timestamp",))
        fg = self._get_or_create_fg(
            name=self.AGENT_LOGS_FG,
            primary_key=["call_id"],
            event_time="timestamp",
            description="v2 audit log of every LLM call (prompt preview, response, latency, status, fallback flag).",
            version=2,
        )
        fg.insert(clean, wait=wait)
        logger.info("Logged %d rows into '%s' (v2).", len(clean), self.AGENT_LOGS_FG)

    def append_drift_logs(self, df: pd.DataFrame, wait: bool = True) -> None:
        clean = _normalize_for_hopsworks(df, datetime_cols=("timestamp",))
        fg = self._get_or_create_fg(
            name=self.DRIFT_LOGS_FG,
            primary_key=["event_id"],
            event_time="timestamp",
            description="v2 granular per-metric data drift (PSI) and model drift (RMSE ratio) event log.",
            version=2,
        )
        fg.insert(clean, wait=wait)
        logger.info("Logged %d rows into '%s' (v2).", len(clean), self.DRIFT_LOGS_FG)

    def read_table_safe(self, name: str, version: int = 1) -> pd.DataFrame:
        """Read any Feature Group safely, returning an empty DataFrame if not yet created."""
        try:
            fg = self.fs.get_feature_group(name=name, version=version)
            if fg is None:
                return pd.DataFrame()
            return fg.read()
        except Exception as err:
            logger.warning("Feature Group '%s' not readable yet: %s", name, err)
            return pd.DataFrame()