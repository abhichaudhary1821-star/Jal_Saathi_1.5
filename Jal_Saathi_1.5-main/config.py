"""Central configuration for Jal Saathi.

All filesystem paths, physical-conversion constants and external-service
settings live here so that behaviour is consistent across modules and easy
to override in one place.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Filesystem layout                                                            #
# --------------------------------------------------------------------------- #
PROJECT_ROOT: Path = Path(__file__).resolve().parent
DATA_DIR: Path = PROJECT_ROOT / "data"
MODEL_DIR: Path = PROJECT_ROOT / "models"
ARTIFACT_DIR: Path = MODEL_DIR / "artifacts"

DB_PATH: Path = DATA_DIR / "jalsathi.db"

DISTRICTS_CSV: Path = DATA_DIR / "india_districts.csv"
PRIMARY_DATA_CSV: Path = DATA_DIR / "punjab_manipur_data.csv"
HISTORICAL_CSV: Path = DATA_DIR / "historical_water_data.csv"
CWC_STATIONS_CSV: Path = DATA_DIR / "cwc_stations.csv"

for _directory in (DATA_DIR, ARTIFACT_DIR):
    _directory.mkdir(parents=True, exist_ok=True)


def csv_path(name: str) -> Path:
    """Return an absolute path for a CSV file residing in :data:`DATA_DIR`."""
    return DATA_DIR / name


# --------------------------------------------------------------------------- #
# Physical conversion constants                                                #
# --------------------------------------------------------------------------- #
#: 1 cubic foot per second sustained for one day == 24*60*60 ft^3 ~= 2446.58 m^3
CUSECS_TO_MCM_PER_DAY: float = 86_400 * 0.028316846592 / 1_000_000  # ≈ 0.0864

#: Millimetres of rain over one square kilometre == 1000 m^3 == 0.001 MCM
MM_OVER_KM2_TO_MCM: float = 0.001


# --------------------------------------------------------------------------- #
# Domain defaults                                                              #
# --------------------------------------------------------------------------- #
#: States with full curated datasets; everything else falls back gracefully.
PRIMARY_STATES: tuple[str, ...] = ("Punjab", "Manipur", "Delhi")

SEVERITY_ORDER: tuple[str, ...] = ("Extreme", "Severe", "High", "Moderate", "Low")
SEVERITY_RANK: dict[str, int] = {name: i for i, name in enumerate(SEVERITY_ORDER)}

SEVERITY_COLORS: dict[str, str] = {
    "Extreme": "#ff0000",
    "Severe": "#ff6600",
    "High": "#ffaa00",
    "Moderate": "#ffdd00",
    "Low": "#00aa00",
}

#: Falkenmark water-stress threshold (m^3 per person per year).
FALKENMARK_THRESHOLD: float = 1700.0


# --------------------------------------------------------------------------- #
# External services (read once; never log secret values)                       #
# --------------------------------------------------------------------------- #
def openweather_api_key() -> str | None:
    """Return the OpenWeatherMap API key from the environment, if configured."""
    return os.getenv("OPENWEATHER_API_KEY") or None


OPENWEATHER_BASE_URL: str = "https://api.openweathermap.org/data/2.5"
HTTP_TIMEOUT_SECONDS: float = 10.0


# --------------------------------------------------------------------------- #
# Reproducibility                                                              #
# --------------------------------------------------------------------------- #
DEFAULT_RANDOM_SEED: int = 42
