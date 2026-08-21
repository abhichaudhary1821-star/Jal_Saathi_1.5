"""Water-security intelligence: scoring, quality analysis and monsoon outlook.

Fixes vs. the legacy ``alerts_and_ai`` module:

* Monsoon variance now uses a stable MD5 digest instead of the process-salted
  builtin ``hash()``, so forecasts are identical across runs/restarts.
* Quality thresholds handle parameters that only define an upper bound.
* Recharge-method keys no longer contain stray whitespace.
* All public functions carry type hints, docstrings and input validation.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from config import FALKENMARK_THRESHOLD


# --------------------------------------------------------------------------- #
# Water security scoring                                                       #
# --------------------------------------------------------------------------- #
class WaterManagementAI:
    """Rule-based water-security scoring and recharge planning.

    The score blends three signals: groundwater depth, per-capita availability
    (Falkenmark-style) and annual rainfall. It is deterministic by design.
    """

    RECHARGE_METHODS: dict[str, dict[str, Any]] = {
        "rainwater_harvesting": {"cost": "medium", "effectiveness": "high", "suitable_for": ["urban", "rural"]},
        "check_dams": {"cost": "low", "effectiveness": "medium", "suitable_for": ["rural"]},
        "recharge_wells": {"cost": "high", "effectiveness": "high", "suitable_for": ["urban"]},
        "percolation_tanks": {"cost": "low", "effectiveness": "medium", "suitable_for": ["rural"]},
        "artificial_recharge": {"cost": "high", "effectiveness": "very high", "suitable_for": ["urban", "industrial"]},
        "watershed_development": {"cost": "medium", "effectiveness": "high", "suitable_for": ["rural"]},
    }

    #: Effectiveness multiplier applied to raw recharge potential per method.
    _EFFECTIVENESS_FACTOR: dict[str, float] = {
        "very high": 0.45,
        "high": 0.30,
        "medium": 0.15,
        "low": 0.08,
    }

    def analyze_water_security(
        self,
        state: str,
        district: str,
        groundwater_level: float,
        rainfall: float,
        population: float,
    ) -> dict[str, Any]:
        """Compute a 0–100 water-security score for a district.

        Args:
            groundwater_level: Depth to water table in metres (higher = worse).
            rainfall: Annual rainfall in millimetres.
            population: Resident population (must be positive).
        """
        if population <= 0:
            raise ValueError("population must be positive")
        if groundwater_level < 0:
            raise ValueError("groundwater_level cannot be negative")

        score = 70.0
        if groundwater_level < 10:
            score -= 30
        elif groundwater_level < 15:
            score -= 15

        # Per-capita renewable availability proxy (m^3/person/year).
        per_capita = (groundwater_level * 1_000_000.0) / population
        if per_capita < 1000:
            score -= 20
        elif per_capita < FALKENMARK_THRESHOLD:
            score -= 10

        if rainfall < 500:
            score -= 15
        elif rainfall > 2000:
            score += 10

        score = max(0.0, min(100.0, score))
        level = ("critical" if score < 40 else
                 "stressed" if score < 60 else
                 "moderate" if score < 75 else "secure")

        return {
            "security_score": round(score, 1),
            "security_level": level,
            "state": state,
            "district": district,
            "groundwater_level": groundwater_level,
            "rainfall": rainfall,
            "per_capita_availability": round(per_capita, 2),
        }

    def get_recommendations(self, security_analysis: dict[str, Any]) -> list[dict[str, str]]:
        """Map a security analysis to prioritised intervention actions."""
        level = security_analysis.get("security_level", "moderate")
        playbooks: dict[str, list[dict[str, str]]] = {
            "critical": [
                {"priority": "urgent", "action": "Implement emergency groundwater recharge",
                 "methods": "rainwater_harvesting, check_dams"},
                {"priority": "urgent", "action": "Restrict groundwater extraction",
                 "methods": "regulatory_measures"},
                {"priority": "high", "action": "Promote water-efficient agriculture",
                 "methods": "drip_irrigation"},
            ],
            "stressed": [
                {"priority": "high", "action": "Scale up rainwater harvesting",
                 "methods": "rainwater_harvesting, recharge_wells"},
                {"priority": "medium", "action": "Implement watershed development",
                 "methods": "watershed_development"},
                {"priority": "medium", "action": "Improve irrigation efficiency",
                 "methods": "drip_irrigation"},
            ],
        }
        recommendations = list(playbooks.get(level, [
            {"priority": "medium", "action": "Maintain groundwater levels through conservation",
             "methods": "rainwater_harvesting"},
            {"priority": "low", "action": "Continue monitoring and awareness",
             "methods": "awareness_campaigns"},
        ]))
        recommendations.append(
            {"priority": "ongoing", "action": "Plant native trees to improve soil moisture retention",
             "methods": "afforestation"}
        )
        return recommendations

    @staticmethod
    def calculate_recharge_potential(area_sq_km: float, rainfall_mm: float) -> float:
        """Estimate annual artificial-recharge potential in million litres/day.

        Volume (MCM/yr) = area × runoff depth × coefficient; converted to MLD.
        """
        if area_sq_km <= 0 or rainfall_mm <= 0:
            return 0.0
        recharge_coefficient = 0.15
        volume_mcm_year = area_sq_km * (rainfall_mm / 1000.0) * recharge_coefficient
        mld = volume_mcm_year * 1_000_000 / 365.0  # 1 MCM == 1 megalitre
        return round(mld, 2)

    def suggest_recharge_plan(
        self,
        state: str,
        district: str,
        area: float,
        rainfall: float,
        budget_tier: str,
    ) -> dict[str, Any]:
        """Recommend recharge methods filtered by budget tier."""
        tier = budget_tier.lower().strip()
        if tier not in {"low", "medium", "high"}:
            raise ValueError("budget_tier must be one of: low, medium, high")

        potential = self.calculate_recharge_potential(area, rainfall)
        cost_rank = {"low": 0, "medium": 1, "high": 2}
        methods: list[dict[str, Any]] = []
        for name, props in self.RECHARGE_METHODS.items():
            if cost_rank[props["cost"]] > cost_rank[tier]:
                continue
            factor = self._EFFECTIVENESS_FACTOR.get(props["effectiveness"], 0.10)
            methods.append({
                "method": name.replace("_", " ").title(),
                "cost": props["cost"],
                "effectiveness": props["effectiveness"],
                "recharge_potential_mld": round(potential * factor, 2),
            })
        methods.sort(key=lambda m: m["recharge_potential_mld"], reverse=True)

        return {
            "state": state,
            "district": district,
            "area_sq_km": area,
            "annual_rainfall_mm": rainfall,
            "total_recharge_potential_mld": potential,
            "recommended_methods": methods,
            "budget_category": tier,
        }


# --------------------------------------------------------------------------- #
# Water quality                                                                #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class QualityThreshold:
    """BIS-style acceptable range for one water-quality parameter."""

    minimum: float | None
    maximum: float | None
    ideal: float


class WaterQualityAnalyzer:
    """Compare samples against BIS-style drinking-water limits."""

    THRESHOLDS: dict[str, QualityThreshold] = {
        "ph": QualityThreshold(6.5, 8.5, 7.0),
        "tds": QualityThreshold(None, 500.0, 200.0),
        "turbidity": QualityThreshold(None, 5.0, 1.0),
        "chloride": QualityThreshold(None, 250.0, 100.0),
        "nitrate": QualityThreshold(None, 45.0, 10.0),
        "fluoride": QualityThreshold(None, 1.5, 0.5),
        "iron": QualityThreshold(None, 0.3, 0.1),
        "arsenic": QualityThreshold(None, 0.01, 0.0),
    }

    REGIONAL_BASELINES: dict[str, dict[str, float]] = {
        "Punjab": {"ph": 7.2, "tds": 350, "turbidity": 2, "chloride": 120, "nitrate": 15, "fluoride": 0.4},
        "Maharashtra": {"ph": 7.5, "tds": 420, "turbidity": 3, "chloride": 150, "nitrate": 25, "fluoride": 0.8},
        "Rajasthan": {"ph": 8.1, "tds": 600, "turbidity": 4, "chloride": 200, "nitrate": 35, "fluoride": 1.2},
        "West Bengal": {"ph": 6.8, "tds": 280, "turbidity": 8, "chloride": 80, "nitrate": 12, "fluoride": 0.3},
        "Assam": {"ph": 6.5, "tds": 150, "turbidity": 12, "chloride": 40, "nitrate": 8, "fluoride": 0.1},
        "Gujarat": {"ph": 7.8, "tds": 480, "turbidity": 3, "chloride": 180, "nitrate": 30, "fluoride": 1.0},
        "Karnataka": {"ph": 7.3, "tds": 380, "turbidity": 2, "chloride": 110, "nitrate": 20, "fluoride": 0.6},
        "Tamil Nadu": {"ph": 7.6, "tds": 520, "turbidity": 5, "chloride": 160, "nitrate": 28, "fluoride": 0.9},
    }
    _DEFAULT_BASELINE: dict[str, float] = {
        "ph": 7.0, "tds": 300, "turbidity": 3, "chloride": 100, "nitrate": 15, "fluoride": 0.5,
    }

    def analyze_sample(self, sample_data: dict[str, float]) -> dict[str, Any]:
        """Classify each parameter and produce an overall status + advice."""
        results: dict[str, Any] = {"overall_status": "good", "parameters": {}, "recommendations": []}

        for param, value in sample_data.items():
            threshold = self.THRESHOLDS.get(param)
            if threshold is None or value is None:
                continue
            status = "good"
            if threshold.minimum is not None and value < threshold.minimum:
                status = "low"
                results["recommendations"].append(f"{param.upper()} below minimum ({threshold.minimum}) — check source acidity/mineral content.")
            elif threshold.maximum is not None and value > threshold.maximum:
                status = "unsafe"
                results["recommendations"].append(f"{param.upper()} exceeds safe limit ({threshold.maximum}) — treatment required.")
            elif value > threshold.ideal * 1.5 and threshold.maximum is not None:
                status = "moderate"

            if status == "unsafe":
                results["overall_status"] = "unsafe"
            elif status == "moderate" and results["overall_status"] != "unsafe":
                results["overall_status"] = "moderate"

            results["parameters"][param] = {
                "value": value,
                "status": status,
                "acceptable_min": threshold.minimum,
                "acceptable_max": threshold.maximum,
            }

        if not results["recommendations"]:
            results["recommendations"].append("Water quality is within acceptable limits. Continue monitoring.")
        return results

    def get_regional_quality(self, state: str) -> dict[str, float]:
        """Return representative baseline quality for a state."""
        return dict(self.REGIONAL_BASELINES.get(state, self._DEFAULT_BASELINE))


# --------------------------------------------------------------------------- #
# Monsoon forecast                                                             #
# --------------------------------------------------------------------------- #
class MonsoonForecast:
    """Deterministic seasonal rainfall outlook with documented heuristics."""

    MONTHS: tuple[str, ...] = ("june", "july", "august", "september")

    BASE_RAINFALL: dict[str, dict[str, float]] = {
        "Punjab": {"june": 45, "july": 180, "august": 150, "september": 50},
        "Maharashtra": {"june": 120, "july": 280, "august": 220, "september": 100},
        "Assam": {"june": 280, "july": 380, "august": 320, "september": 240},
        "West Bengal": {"june": 180, "july": 300, "august": 280, "september": 180},
        "Gujarat": {"june": 80, "july": 220, "august": 180, "september": 70},
        "Rajasthan": {"june": 30, "july": 120, "august": 100, "september": 40},
        "Bihar": {"june": 140, "july": 260, "august": 240, "september": 140},
        "Odisha": {"june": 160, "july": 280, "august": 250, "september": 150},
    }
    _DEFAULT_RAINFALL: dict[str, float] = {"june": 100, "july": 200, "august": 180, "september": 90}

    SOUTHWEST_REGIONS: frozenset[str] = frozenset(
        {"Karnataka", "Kerala", "Tamil Nadu", "Maharashtra", "Gujarat"}
    )

    @staticmethod
    def _stable_variance(key: str, spread_pct: float = 15.0) -> float:
        """Deterministic pseudo-random variance in [-spread, +spread] percent.

        Uses an MD5 digest so results do not change between processes
        (unlike builtin ``hash()`` which is salted per run).
        """
        digest = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16)
        unit_fraction = digest / 0xFFFFFFFF  # [0, 1]
        return (unit_fraction * 2 - 1) * (spread_pct / 100.0)

    def get_seasonal_forecast(self, state: str, year: int = 2026) -> dict[str, Any]:
        """Return a month-by-month monsoon outlook for a state."""
        normals = self.BASE_RAINFALL.get(state, self._DEFAULT_RAINFALL)
        forecast: list[dict[str, Any]] = []
        for index, month in enumerate(self.MONTHS):
            variance = self._stable_variance(f"{state}|{year}|{month}")
            predicted = normals[month] * (1.0 + variance)
            forecast.append({
                "month": month.capitalize(),
                "predicted_rainfall": round(predicted, 1),
                "normal_rainfall": normals[month],
                "anomaly": f"{'+' if variance >= 0 else ''}{round(variance * 100, 1)}%",
                "flood_probability": "high" if predicted > normals[month] * 1.2 else "normal",
            })
        return {
            "state": state,
            "year": year,
            "monsoon_type": "southwest" if state in self.SOUTHWEST_REGIONS else "northeast",
            "forecast": forecast,
        }
