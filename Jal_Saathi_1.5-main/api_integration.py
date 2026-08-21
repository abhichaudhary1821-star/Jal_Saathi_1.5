"""External data integration for Jal Saathi.

Rewrite highlights:

* A single :class:`requests.Session` with automatic retries/backoff replaces
  ad-hoc ``requests.get`` calls with bare ``except`` blocks.
* ``get_all_districts_data`` no longer fires 154 sequential HTTP requests:
  weather is fetched concurrently (bounded thread pool) and only when an API
  key is configured; otherwise a vectorised deterministic mock is returned.
* The dead WRIS/CWC/CGWB stub clients were removed — they never made network
  calls and only returned placeholder strings. Portal URLs are kept as
  constants for reference.
* All responses are validated before use; failures degrade to mock data and
  are logged, never raised into the UI.
"""
from __future__ import annotations

import hashlib
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import (
    DATA_DIR,
    DEFAULT_RANDOM_SEED,
    DISTRICTS_CSV,
    HTTP_TIMEOUT_SECONDS,
    OPENWEATHER_BASE_URL,
    openweather_api_key,
)

logger = logging.getLogger(__name__)

#: Reference portals (kept for documentation; no stub clients anymore).
WRIS_PORTAL_URL: str = "https://indiawris.gov.in/wris/#/groundWater"
CWC_FLOOD_PORTAL_URL: str = "https://cwc.gov.in/flood-forecasting"
CGWB_DATA_PORTAL_URL: str = "https://cgwb.gov.in/gwdata"

_MAX_WEATHER_WORKERS: int = 8


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class IndiaWaterAPI:
    """Weather / groundwater / river-level access with graceful degradation."""

    def __init__(
        self,
        openweather_key: str | None = None,
        districts_csv: Path | str = DISTRICTS_CSV,
    ) -> None:
        self.openweather_key = openweather_key or openweather_api_key()
        self.session: requests.Session = self._build_session()
        self.district_data: pd.DataFrame = pd.read_csv(districts_csv)

    # ------------------------------------------------------------------ #
    # Session management                                                  #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _build_session() -> requests.Session:
        session = requests.Session()
        retry = Retry(
            total=3,
            backoff_factor=0.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
        )
        adapter = HTTPAdapter(max_retries=retry, pool_maxsize=_MAX_WEATHER_WORKERS * 2)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        return session

    # ------------------------------------------------------------------ #
    # Weather                                                             #
    # ------------------------------------------------------------------ #
    def get_weather_by_district(self, district: str, state: str) -> dict[str, Any]:
        """Current weather for a district; falls back to deterministic mock."""
        if not self.openweather_key:
            return self._mock_weather(district, state)
        try:
            response = self.session.get(
                f"{OPENWEATHER_BASE_URL}/weather",
                params={"q": f"{district},IN", "appid": self.openweather_key, "units": "metric"},
                timeout=HTTP_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            data = response.json()
            return {
                "temperature": float(data["main"]["temp"]),
                "humidity": float(data["main"]["humidity"]),
                "rainfall": float(data.get("rain", {}).get("1h", 0.0)),
                "pressure": float(data["main"]["pressure"]),
                "description": str(data["weather"][0]["description"]),
                "wind_speed": float(data.get("wind", {}).get("speed", 0.0)),
                "wind_direction": float(data.get("wind", {}).get("deg", 0)),
                "source": "OpenWeatherMap",
            }
        except (requests.RequestException, KeyError, ValueError) as exc:
            logger.warning("Weather fetch failed for %s (%s); using mock.", district, exc)
            return self._mock_weather(district, state)

    def get_weather_forecast(self, district: str, days: int = 5) -> list[dict[str, Any]]:
        """Multi-day forecast; falls back to deterministic mock."""
        days = max(1, min(days, 5))
        if not self.openweather_key:
            return self._mock_forecast(district, days)
        try:
            response = self.session.get(
                f"{OPENWEATHER_BASE_URL}/forecast",
                params={"q": f"{district},IN", "appid": self.openweather_key, "units": "metric"},
                timeout=HTTP_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            items = response.json().get("list", [])[: days * 8]
            return [
                {
                    "datetime": item["dt_txt"],
                    "temperature": float(item["main"]["temp"]),
                    "humidity": float(item["main"]["humidity"]),
                    "rainfall": float(item.get("rain", {}).get("3h", 0.0)),
                    "description": str(item["weather"][0]["description"]),
                }
                for item in items
            ]
        except (requests.RequestException, KeyError, ValueError) as exc:
            logger.warning("Forecast fetch failed for %s (%s); using mock.", district, exc)
            return self._mock_forecast(district, days)

    @staticmethod
    def _stable_unit(key: str) -> float:
        """Deterministic value in [0, 1] derived from an MD5 digest."""
        digest = int(hashlib.md5(key.encode()).hexdigest()[:8], 16)
        return digest / 0xFFFFFFFF

    def _mock_weather(self, district: str, state: str) -> dict[str, Any]:
        unit = self._stable_unit(f"{state}|{district}")
        return {
            "temperature": round(24.0 + unit * 12.0, 1),
            "humidity": round(55.0 + self._stable_unit(district + "h") * 35.0, 1),
            "rainfall": round(self._stable_unit(district + "r") * 18.0, 1),
            "pressure": 1013,
            "description": ("partly cloudy" if unit < 0.6 else "overcast"),
            "wind_speed": round(2.0 + unit * 4.0, 1),
            "wind_direction": round(unit * 360),
            "source": "Mock",
        }

    def _mock_forecast(self, district: str, days: int) -> list[dict[str, Any]]:
        base = datetime.now(timezone.utc)
        forecasts: list[dict[str, Any]] = []
        for i in range(days):
            unit = self._stable_unit(f"{district}|{base.date()}|{i}")
            forecasts.append({
                "datetime": (base + timedelta(days=i)).strftime("%Y-%m-%d %H:%M"),
                "temperature": round(26.0 + unit * 8.0 - i * 0.4, 1),
                "humidity": round(60.0 + unit * 25.0, 1),
                "rainfall": round(unit * 20.0 if unit > 0.55 else 0.0, 1),
                "description": "rain" if unit > 0.75 else ("partly cloudy" if unit > 0.4 else "clear sky"),
            })
        return forecasts

    # ------------------------------------------------------------------ #
    # Groundwater & rivers (curated reference values)                     #
    # ------------------------------------------------------------------ #
    _STATE_GROUNDWATER_M: dict[str, float] = {
        "Maharashtra": 18.5, "Rajasthan": 25.0, "Gujarat": 15.2, "Uttar Pradesh": 12.8,
        "Madhya Pradesh": 14.5, "Karnataka": 22.0, "Tamil Nadu": 19.5, "Andhra Pradesh": 16.8,
        "Telangana": 17.2, "West Bengal": 8.5, "Bihar": 10.2, "Jharkhand": 9.8,
        "Odisha": 11.5, "Assam": 6.2, "Punjab": 28.0, "Haryana": 24.5, "Kerala": 14.0,
    }
    _DEFAULT_GROUNDWATER_M: float = 15.0

    def get_groundwater_by_state(self, state: str) -> dict[str, Any]:
        """Reference groundwater indicators for a state (curated snapshot)."""
        level = self._STATE_GROUNDWATER_M.get(state, self._DEFAULT_GROUNDWATER_M)
        return {
            "state": state,
            "groundwater_level": level,
            "recharge": 245,
            "extraction": 180,
            "stage_of_development": 73.5,
            "quality": "good",
            "last_updated": _utcnow_iso(),
            "source": "Curated reference (see WRIS portal)",
        }

    def get_river_level(self, station_code: str) -> dict[str, Any]:
        """River-gauge reading vs warning/danger levels from the CWC station file."""
        stations_path = DATA_DIR / "cwc_stations.csv"
        if not stations_path.exists():
            logger.info("CWC station file missing; returning neutral reading.")
            return self._neutral_river_reading(station_code)
        stations = pd.read_csv(stations_path)
        row = stations.loc[stations["station_code"] == station_code]
        if row.empty:
            return self._neutral_river_reading(station_code)
        record = row.iloc[0]
        level = float(record["warning_level"]) - 1.5  # indicative current level
        status = ("danger" if level >= record["danger_level"]
                  else "warning" if level >= record["warning_level"] else "normal")
        return {
            "station_code": station_code,
            "level": round(level, 2),
            "warning_level": float(record["warning_level"]),
            "danger_level": float(record["danger_level"]),
            "status": status,
            "lat": float(record["lat"]),
            "lon": float(record["lon"]),
            "last_updated": _utcnow_iso(),
            "source": "CWC station reference",
        }

    @staticmethod
    def _neutral_river_reading(station_code: str) -> dict[str, Any]:
        return {
            "station_code": station_code,
            "level": 15.2, "warning_level": 18.0, "danger_level": 22.0,
            "status": "normal", "lat": 22.5, "lon": 78.9,
            "last_updated": _utcnow_iso(), "source": "Default",
        }

    # ------------------------------------------------------------------ #
    # Bulk operations                                                     #
    # ------------------------------------------------------------------ #
    def get_all_districts_data(
        self,
        states: list[str] | None = None,
        use_live_weather: bool | None = None,
    ) -> pd.DataFrame:
        """Assemble per-district weather + groundwater rows.

        When live weather is enabled this fans out bounded concurrent requests;
        otherwise it is fully offline and vectorised.
        """
        frame = self.district_data
        if states:
            frame = frame[frame["state"].isin(states)]
        live = use_live_weather if use_live_weather is not None else bool(self.openweather_key)

        records: list[dict[str, Any]] = []
        if live:
            jobs = [(row.district, row.state) for row in frame.itertuples()]
            with ThreadPoolExecutor(max_workers=_MAX_WEATHER_WORKERS) as pool:
                futures = {pool.submit(self.get_weather_by_district, d, s): (d, s) for d, s in jobs}
                weather_by_district: dict[str, dict[str, Any]] = {}
                for future in as_completed(futures):
                    district, state = futures[future]
                    weather_by_district[district] = future.result()
        else:
            weather_by_district = {
                row.district: self._mock_weather(row.district, row.state)
                for row in frame.itertuples()
            }

        gw_cache: dict[str, dict[str, Any]] = {}
        for row in frame.itertuples():
            if row.state not in gw_cache:
                gw_cache[row.state] = self.get_groundwater_by_state(row.state)
            gw = gw_cache[row.state]
            records.append({
                "state": row.state,
                "district": row.district,
                "lat": row.lat,
                "lon": row.lon,
                **weather_by_district.get(row.district, {}),
                "groundwater_level": gw["groundwater_level"],
                "stage_of_development": gw["stage_of_development"],
            })
        return pd.DataFrame(records)

    def get_all_india_summary(self) -> pd.DataFrame:
        """One aggregated row per state."""
        rows: list[dict[str, Any]] = []
        for state in sorted(self.district_data["state"].unique()):
            count = int((self.district_data["state"] == state).sum())
            gw = self.get_groundwater_by_state(state)
            rows.append({
                "state": state,
                "districts_count": count,
                "avg_groundwater": gw["groundwater_level"],
                "stage_of_development": gw["stage_of_development"],
                "status": "Normal" if gw["groundwater_level"] < 25 else "Critical",
            })
        return pd.DataFrame(rows)

    def get_district_forecast(self, state: str, district: str, days: int = 7) -> list[dict[str, Any]]:
        """Deterministic daily outlook used by planning views."""
        base_date = datetime.now(timezone.utc).date()
        rng = np.random.default_rng(
            int(hashlib.md5(f"{state}|{district}|{DEFAULT_RANDOM_SEED}".encode()).hexdigest()[:8], 16)
        )
        rainfall_series = np.round(rng.uniform(2, 25, size=days), 1)
        temperature_series = np.round(rng.uniform(22, 34, size=days), 1)
        humidity_series = np.round(rng.uniform(55, 90, size=days), 1)
        return [
            {
                "date": (base_date + timedelta(days=i)).isoformat(),
                "rainfall": float(rainfall_series[i]),
                "temperature": float(temperature_series[i]),
                "humidity": float(humidity_series[i]),
            }
            for i in range(days)
        ]
