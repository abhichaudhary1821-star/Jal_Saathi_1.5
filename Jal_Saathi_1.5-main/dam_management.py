"""Dam monitoring, water-balance projection and reservoir allocation.

Rewrite highlights:

* Telemetry is **deterministic**: values derive from a per-dam/per-day seed,
  so dashboard metrics no longer change on every Streamlit rerun. All figures
  are clearly labelled as simulated until real CWC feeds are wired in.
* The dam registry is curated — placeholder names ("Maharashtra_1",
  "Gujarat_1", …), garbled entries and duplicate keys are gone; each dam now
  carries a fixed catchment area so flood-release forecasts are reproducible.
* Unit conversions use named constants instead of magic ``0.0864``.
* :meth:`ReservoirOptimizer.optimize_allocation` guarantees non-negative,
  physically feasible allocations under deficit via priority tiers.
"""
from __future__ import annotations

import hashlib
import logging
import sqlite3
from contextlib import contextmanager
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import CUSECS_TO_MCM_PER_DAY, DB_PATH


@contextmanager
def _connect(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Yield a connection, committing on success and always closing."""
    conn = sqlite3.connect(db_path, timeout=15)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Registry: name -> state, river, gross capacity (MCM), location, catchment    #
# Capacities are indicative published gross-storage figures.                   #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Dam:
    """Static attributes of one reservoir."""

    name: str
    state: str
    river: str
    capacity_mcm: float
    lat: float
    lon: float
    year: int
    catchment_area_km2: float


def _dam(name: str, state: str, river: str, capacity_mcm: float, lat: float, lon: float,
         year: int, catchment_km2: float) -> tuple[str, Dam]:
    return name, Dam(name, state, river, capacity_mcm, lat, lon, year, catchment_km2)


INDIA_DAMS: dict[str, Dam] = dict([
    _dam("Bhakra Nangal", "Punjab", "Satluj", 9650, 31.41, 76.45, 1963, 56_980),
    _dam("Ranjit Sagar", "Punjab", "Ravi", 3240, 32.44, 75.75, 2000, 6_085),
    _dam("Pong", "Himachal Pradesh", "Beas", 8530, 32.01, 75.65, 1974, 12_561),
    _dam("Chamera-I", "Himachal Pradesh", "Ravi", 1100, 32.55, 76.13, 1994, 7_050),
    _dam("Tehri", "Uttarakhand", "Bhagirathi", 3540, 30.38, 78.48, 2006, 7_504),
    _dam("Ramganga (Kalagarh)", "Uttarakhand", "Ramganga", 2440, 29.53, 78.75, 1974, 3_134),
    _dam("Maneri Bhali", "Uttarakhand", "Bhagirathi", 420, 30.25, 78.55, 1985, 2_900),
    _dam("Hirakud", "Odisha", "Mahanadi", 5810, 21.52, 83.87, 1957, 83_400),
    _dam("Indira Sagar", "Madhya Pradesh", "Narmada", 9749, 22.11, 76.52, 2005, 61_600),
    _dam("Omkareshwar", "Madhya Pradesh", "Narmada", 846, 22.24, 76.15, 2007, 62_000),
    _dam("Gandhi Sagar", "Madhya Pradesh", "Chambal", 7320, 24.72, 75.54, 1960, 23_049),
    _dam("Rana Pratap Sagar", "Rajasthan", "Chambal", 1560, 24.75, 75.57, 1970, 24_763),
    _dam("Jawahar Sagar", "Rajasthan", "Chambal", 270, 24.95, 75.61, 1972, 26_500),
    _dam("Kota Barrage", "Rajasthan", "Chambal", 100, 25.18, 75.86, 1960, 27_300),
    _dam("Mahi Bajaj Sagar", "Rajasthan", "Mahi", 2170, 23.57, 74.60, 1983, 16_585),
    _dam("Jawai", "Rajasthan", "Luni", 210, 24.95, 73.35, 1972, 2_985),
    _dam("Sardar Sarovar", "Gujarat", "Narmada", 5800, 21.83, 73.69, 2017, 88_000),
    _dam("Ukai", "Gujarat", "Tapi", 7414, 21.25, 73.55, 1972, 62_325),
    _dam("Kakrapar", "Gujarat", "Tapi", 450, 21.30, 73.35, 1954, 63_700),
    _dam("Dharoi", "Gujarat", "Sabarmati", 908, 23.90, 72.86, 1976, 5_520),
    _dam("Koyna", "Maharashtra", "Koyna", 2797, 17.41, 73.75, 1964, 892),
    _dam("Jayakwadi", "Maharashtra", "Godavari", 2909, 19.48, 75.39, 1976, 21_750),
    _dam("Bhandardara", "Maharashtra", "Pravara", 309, 19.60, 73.85, 1926, 139),
    _dam("Ujjani", "Maharashtra", "Bhima", 3370, 18.05, 75.13, 1980, 14_850),
    _dam("Khadakwasla", "Maharashtra", "Mutha", 190, 18.45, 73.90, 1879, 501),
    _dam("Almatti", "Karnataka", "Krishna", 3740, 16.55, 75.88, 1997, 28_677),
    _dam("Narayanpur", "Karnataka", "Krishna", 870, 15.80, 75.50, 1982, 31_200),
    _dam("Krishna Raja Sagara", "Karnataka", "Kaveri", 1268, 12.42, 76.42, 1932, 10_592),
    _dam("Kabini", "Karnataka", "Kabini", 453, 11.95, 76.25, 1974, 2_141),
    _dam("Hemavathi", "Karnataka", "Hemavathi", 1030, 12.75, 76.05, 1981, 2_487),
    _dam("Tungabhadra", "Karnataka", "Tungabhadra", 3766, 15.23, 76.34, 1953, 28_180),
    _dam("Mettur (Stanley)", "Tamil Nadu", "Kaveri", 2331, 11.80, 77.91, 1934, 42_290),
    _dam("Lower Bhavani", "Tamil Nadu", "Bhavani", 931, 11.44, 77.36, 1955, 2_165),
    _dam("Amaravathi", "Tamil Nadu", "Amaravathi", 264, 10.70, 77.47, 1957, 838),
    _dam("Mullaperiyar", "Kerala", "Periyar", 443, 9.53, 77.15, 1895, 624),
    _dam("Idukki", "Kerala", "Periyar", 1996, 9.84, 76.87, 1976, 649),
    _dam("Idamalayar", "Kerala", "Idamalayar", 1018, 10.35, 76.68, 1985, 75),
    _dam("Kallada", "Kerala", "Kallada", 402, 8.95, 77.05, 1969, 554),
    _dam("Nagarjuna Sagar", "Telangana", "Krishna", 11_149, 16.55, 79.31, 1974, 215_000),
    _dam("Srisailam", "Andhra Pradesh", "Krishna", 8727, 16.08, 78.87, 1981, 206_000),
    _dam("Pulichintala", "Andhra Pradesh", "Krishna", 1210, 16.85, 80.25, 2018, 8_108),
    _dam("Singur", "Telangana", "Manjira", 620, 17.85, 77.55, 1989, 2_800),
    _dam("Maithon", "Jharkhand", "Barakar", 688, 23.78, 86.80, 1957, 6_294),
    _dam("Panchet", "Jharkhand", "Damodar", 641, 23.66, 86.76, 1959, 10_884),
    _dam("Konar", "Jharkhand", "Konar", 232, 23.95, 85.86, 1955, 997),
    _dam("Tilaiya", "Jharkhand", "Barakar", 205, 24.25, 85.53, 1953, 984),
    _dam("Kangsabati", "West Bengal", "Kangsabati", 1040, 22.92, 86.90, 1965, 3_618),
    _dam("Massanjore", "Jharkhand", "Mayurakshi", 630, 24.10, 87.42, 1955, 1_854),
    _dam("Balimela", "Odisha", "Sileru", 1438, 18.42, 82.06, 1977, 4_900),
    _dam("Rengali", "Odisha", "Brahmani", 3412, 21.03, 84.71, 1985, 25_440),
    _dam("Hasdeo Bango", "Chhattisgarh", "Hasdeo", 3500, 22.85, 82.60, 1978, 6_320),
    _dam("Subansiri Lower", "Assam", "Subansiri", 280, 27.33, 94.22, 2022, 12_225),
    _dam("Ranganadi", "Arunachal Pradesh", "Ranganadi", 160, 27.19, 93.72, 2001, 1_615),
    _dam("Doyang", "Nagaland", "Doyang", 96, 26.02, 94.27, 2000, 2_300),
    _dam("Mapithel", "Manipur", "Thoubal", 151, 24.85, 94.13, 2020, 415),
    _dam("Khuga", "Manipur", "Khuga", 74, 24.42, 93.72, 2010, 380),
    _dam("Gumti", "Tripura", "Gumti", 260, 23.45, 91.75, 1976, 1_480),
    _dam("Salal", "Jammu & Kashmir", "Chenab", 130, 33.15, 74.83, 1987, 20_340),
    _dam("Baglihar", "Jammu & Kashmir", "Chenab", 164, 33.15, 75.35, 2009, 27_700),
    _dam("Uri-I", "Jammu & Kashmir", "Jhelum", 8, 34.07, 74.32, 1997, 12_300),
    _dam("Hathnikund Barrage", "Haryana", "Yamuna", 60, 30.43, 77.42, 1999, 10_700),
    _dam("Wazirabad Barrage", "Delhi", "Yamuna", 12, 28.71, 77.23, 1951, 11_400),
])


class DamManager:
    """Deterministic dam telemetry, projections and release planning."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.dams: dict[str, Dam] = INDIA_DAMS
        self.db_path = Path(db_path)
        self._init_dam_table()

    # ------------------------------------------------------------------ #
    # Storage                                                             #
    # ------------------------------------------------------------------ #
    def _init_dam_table(self) -> None:
        from database import WaterDatabase  # reuse schema bootstrap
        WaterDatabase(self.db_path)

    # ------------------------------------------------------------------ #
    # Registry access                                                     #
    # ------------------------------------------------------------------ #
    def get_all_dams(self, state: str | None = None) -> pd.DataFrame:
        """Return the curated registry as a DataFrame, optionally by state."""
        rows = [vars(dam) for dam in self.dams.values() if state is None or dam.state == state]
        return pd.DataFrame(rows)

    def get_dam_names(self, limit: int | None = None) -> list[str]:
        names = list(self.dams)
        return names[:limit] if limit else names

    def get_dam(self, dam_name: str) -> Dam | None:
        return self.dams.get(dam_name)

    # ------------------------------------------------------------------ #
    # Simulated telemetry                                                 #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _daily_seed(dam_name: str, day: date) -> int:
        digest = hashlib.sha256(f"{dam_name}|{day.isoformat()}".encode()).digest()
        return int.from_bytes(digest[:4], "big")

    def get_dam_status(self, dam_name: str, day: date | None = None) -> dict[str, Any] | None:
        """Return storage/inflow/outflow status for a dam.

        Values are simulated with a seed of ``sha256(name|date)``, so they are
        stable for a given calendar day and reproducible across reruns.
        """
        dam = self.dams.get(dam_name)
        if dam is None:
            return None
        rng = np.random.default_rng(self._daily_seed(dam_name, day or date.today()))

        storage_pct = float(rng.uniform(30, 95))
        if storage_pct > 90:
            status = "critical_overflow"
        elif storage_pct > 80:
            status = "warning_high"
        elif storage_pct < 30:
            status = "critical_low"
        elif storage_pct < 40:
            status = "warning_low"
        else:
            status = "normal"

        inflow_cusecs = float(rng.uniform(100, 5000))
        outflow_cusecs = min(float(rng.uniform(50, 4000)), inflow_cusecs * 1.2)

        return {
            "dam_name": dam_name,
            "state": dam.state,
            "river": dam.river,
            "capacity_mcm": dam.capacity_mcm,
            "current_level_mcm": round(dam.capacity_mcm * storage_pct / 100.0, 2),
            "storage_pct": round(storage_pct, 2),
            "inflow_cusecs": round(inflow_cusecs, 1),
            "outflow_cusecs": round(outflow_cusecs, 1),
            "status": status,
            "simulated": True,
        }

    def save_dam_levels(self) -> int:
        """Snapshot every dam's current status into SQLite; returns row count."""
        timestamp = datetime.now(timezone.utc).isoformat()
        rows = []
        for name in self.dams:
            status = self.get_dam_status(name)
            if status:
                rows.append((name, status["current_level_mcm"], status["inflow_cusecs"],
                             status["outflow_cusecs"], status["storage_pct"], status["status"], timestamp))
        with _connect(self.db_path) as conn:
            conn.executemany(
                """
                INSERT INTO dam_levels
                    (dam_name, current_level, inflow, outflow, storage_pct, status, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def get_dam_history(self, dam_name: str, limit: int = 50) -> pd.DataFrame:
        """Return recent stored snapshots for one dam."""
        with _connect(self.db_path) as conn:
            return pd.read_sql_query(
                "SELECT * FROM dam_levels WHERE dam_name = ? ORDER BY timestamp DESC LIMIT ?",
                conn,
                params=(dam_name, int(limit)),
            )

    # ------------------------------------------------------------------ #
    # Projections                                                         #
    # ------------------------------------------------------------------ #
    def calculate_water_balance(self, dam_name: str, days: int = 7) -> dict[str, Any] | None:
        """Project storage after ``days`` using a simple mass balance."""
        status = self.get_dam_status(dam_name)
        if status is None:
            return None
        daily_inflow_mcm = status["inflow_cusecs"] * CUSECS_TO_MCM_PER_DAY
        daily_outflow_mcm = status["outflow_cusecs"] * CUSECS_TO_MCM_PER_DAY
        net_change = (daily_inflow_mcm - daily_outflow_mcm) * days
        projected = max(0.0, status["current_level_mcm"] + net_change)
        projected_pct = min(100.0, projected / status["capacity_mcm"] * 100.0)
        return {
            "dam_name": dam_name,
            "current_storage_mcm": status["current_level_mcm"],
            "current_pct": status["storage_pct"],
            "daily_inflow_mcm": round(daily_inflow_mcm, 2),
            "daily_outflow_mcm": round(daily_outflow_mcm, 2),
            "net_daily_change_mcm": round(net_change / days, 2),
            "projected_mcm": round(projected, 2),
            "projected_pct": round(projected_pct, 2),
            "projection_days": days,
        }

    def flood_release_forecast(self, dam_name: str, heavy_rainfall_mm: float) -> dict[str, Any] | None:
        """Estimate storm inflow and recommended pre-release.

        Uses the dam's **fixed** catchment area (no more randomised safety
        decisions). Runoff coefficient 0.5 is a documented planning default.
        """
        dam = self.dams.get(dam_name)
        status = self.get_dam_status(dam_name)
        if dam is None or status is None:
            return None

        runoff_coefficient = 0.5
        storm_volume_mcm = dam.catchment_area_km2 * heavy_rainfall_mm / 1000.0 * runoff_coefficient
        additional_inflow_cusecs = storm_volume_mcm / CUSECS_TO_MCM_PER_DAY

        # Safe surcharge headroom: 10% of gross capacity released over 3 days.
        max_safety_outflow_cusecs = (dam.capacity_mcm * 0.10) / (CUSECS_TO_MCM_PER_DAY * 3)
        recommended_outflow = min(additional_inflow_cusecs, max_safety_outflow_cusecs)

        return {
            "dam_name": dam_name,
            "heavy_rainfall_mm": heavy_rainfall_mm,
            "catchment_area_km2": dam.catchment_area_km2,
            "storm_volume_mcm": round(storm_volume_mcm, 2),
            "additional_inflow_cusecs": round(additional_inflow_cusecs, 1),
            "recommended_outflow_cusecs": round(recommended_outflow, 1),
            "safety_level": "safe" if additional_inflow_cusecs < max_safety_outflow_cusecs else "overflow_risk",
            "action_required": "Release water gradually" if recommended_outflow > 1000 else "Monitor closely",
        }

    def suggest_release_schedule(self, dam_name: str, target_reduction_pct: float,
                                 days: int = 7) -> dict[str, Any] | None:
        """Plan a drawdown schedule to reach a target storage reduction."""
        status = self.get_dam_status(dam_name)
        if status is None:
            return None
        target_reduction_pct = float(np.clip(target_reduction_pct, 0, 100))
        achievable = max(0.0, min(status["storage_pct"] - 20.0, target_reduction_pct))
        volume_mcm = status["capacity_mcm"] * achievable / 100.0
        daily_release_mcm = volume_mcm / days
        return {
            "dam_name": dam_name,
            "current_storage_pct": status["storage_pct"],
            "target_reduction_pct": achievable,
            "water_to_release_mcm": round(volume_mcm, 2),
            "recommended_days": days,
            "daily_release_mcm": round(daily_release_mcm, 2),
            "daily_release_cusecs": round(daily_release_mcm / CUSECS_TO_MCM_PER_DAY, 1),
            "end_storage_pct": round(status["storage_pct"] - achievable, 2),
        }


# --------------------------------------------------------------------------- #
# Allocation optimiser                                                         #
# --------------------------------------------------------------------------- #
class ReservoirOptimizer:
    """Allocate limited reservoir water across competing crops."""

    CROP_WATER_REQUIREMENTS: dict[str, dict[str, Any]] = {
        "rice": {"water_mcm_per_ha": 1.2, "season": "kharif", "tier": "food_security"},
        "wheat": {"water_mcm_per_ha": 0.5, "season": "rabi", "tier": "food_security"},
        "cotton": {"water_mcm_per_ha": 0.7, "season": "kharif", "tier": "economic"},
        "sugarcane": {"water_mcm_per_ha": 1.8, "season": "annual", "tier": "economic"},
        "vegetables": {"water_mcm_per_ha": 0.6, "season": "rabi", "tier": "balanced"},
        "pulses": {"water_mcm_per_ha": 0.3, "season": "rabi", "tier": "food_security"},
    }
    _PRIORITY_TIERS: dict[str, set[str]] = {
        "food_security": {"food_security"},
        "economic": {"economic"},
        "balanced": set(),
    }

    def optimize_allocation(
        self,
        available_water_mcm: float,
        crops_areas: dict[str, float],
        priority: str = "balanced",
    ) -> dict[str, Any]:
        """Allocate water so that protected crops are met first.

        Under deficit, protected-tier crops receive their full requirement and
        the remaining supply is shared proportionally among the rest — never
        negative, never exceeding availability.
        """
        if priority not in self._PRIORITY_TIERS:
            raise ValueError(f"priority must be one of {sorted(self._PRIORITY_TIERS)}")
        protected_tiers = self._PRIORITY_TIERS[priority]

        demands: dict[str, float] = {}
        for crop, area_ha in crops_areas.items():
            spec = self.CROP_WATER_REQUIREMENTS.get(crop)
            if spec and area_ha > 0:
                demands[crop] = area_ha * spec["water_mcm_per_ha"]

        total_needed = sum(demands.values())
        allocations: dict[str, dict[str, float]] = {
            crop: {"area_ha": crops_areas[crop], "water_needed_mcm": needed}
            for crop, needed in demands.items()
        }

        remaining = min(available_water_mcm, total_needed)
        deficit = max(0.0, total_needed - available_water_mcm)

        # Pass 1: fully satisfy protected tiers.
        for crop, needed in demands.items():
            tier = self.CROP_WATER_REQUIREMENTS[crop]["tier"]
            if tier in protected_tiers and remaining > 0:
                granted = min(needed, remaining)
                allocations[crop]["water_allocated_mcm"] = round(granted, 2)
                remaining -= granted
        # Pass 2: share what's left proportionally among unprotected crops.
        unprotected = [c for c in demands if "water_allocated_mcm" not in allocations[c]]
        unprotected_demand = sum(demands[c] for c in unprotected)
        ratio = min(1.0, remaining / unprotected_demand) if unprotected_demand > 0 else 0.0
        for crop in unprotected:
            allocations[crop]["water_allocated_mcm"] = round(demands[crop] * ratio, 2)

        return {
            "available_water_mcm": available_water_mcm,
            "total_needed_mcm": round(total_needed, 2),
            "deficit_mcm": round(deficit, 2),
            "allocations": allocations,
            "priority": priority,
        }

    @staticmethod
    def calculate_reservoir_zones() -> dict[str, dict[str, Any]]:
        """Return standard reservoir operating zones (share of gross storage)."""
        return {
            "dead_storage": {"pct": 10, "purpose": "sediment storage"},
            "active_storage": {"pct": 70, "purpose": "water supply & irrigation"},
            "flood_storage": {"pct": 15, "purpose": "flood control"},
            "surcharge": {"pct": 5, "purpose": "emergency flood passage"},
        }

    def get_release_strategy(self, current_storage_pct: float) -> dict[str, str]:
        """Map storage level to an operating strategy."""
        if current_storage_pct > 90:
            return {"strategy": "flood_release", "action": "Gradually release excess water",
                    "priority": "flood_safety", "release_rate": "high"}
        if current_storage_pct > 70:
            return {"strategy": "normal_release", "action": "Maintain normal release for demand",
                    "priority": "demand_meet", "release_rate": "normal"}
        if current_storage_pct > 50:
            return {"strategy": "conservative_release", "action": "Reduce release, prioritize storage",
                    "priority": "conservation", "release_rate": "low"}
        return {"strategy": "emergency_conservation", "action": "Minimum release only, seek alternative sources",
                "priority": "emergency", "release_rate": "minimum"}
