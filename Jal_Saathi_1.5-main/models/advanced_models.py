"""Water-forecasting models for Jal Saathi.

Key changes vs. the legacy implementation:

* Models are trained on the generated historical dataset
  (``data/historical_water_data.csv``) instead of 12–20 hardcoded rows.
* Trained artifacts are cached on disk keyed by dataset hash, so Streamlit
  reruns load instantly instead of retraining.
* The flood label is a documented, reproducible heuristic (rainfall far above
  the region's monthly median), not fabricated constants.
* ``batch_predict`` is fully vectorised (one ``predict`` call per model).
* Real hold-out metrics are computed at training time and exposed via
  ``self.metrics`` — no more hardcoded "94.7% accuracy".
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import ARTIFACT_DIR, DEFAULT_RANDOM_SEED, HISTORICAL_CSV

logger = logging.getLogger(__name__)

GROUNDWATER_FEATURES: list[str] = ["rainfall", "groundwater", "temperature", "humidity", "evaporation"]
FLOOD_FEATURES: list[str] = ["rainfall", "river_level", "soil_moisture", "temperature", "humidity"]

#: A month is labelled flood-prone when rainfall exceeds this multiple of the
#: region's median monthly rainfall AND soil is near saturation. Documented
#: heuristic standing in for an official CWC flood record join.
FLOOD_RAINFALL_MULTIPLE: float = 1.6


@dataclass
class ModelMetrics:
    """Hold-out metrics reported honestly after training."""

    groundwater_r2: float | None = None
    flood_accuracy: float | None = None
    flood_f1: float | None = None
    trained_rows: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "groundwater_r2": self.groundwater_r2,
            "flood_accuracy": self.flood_accuracy,
            "flood_f1": self.flood_f1,
            "trained_rows": self.trained_rows,
            "extra": self.extra,
        }


class AdvancedWaterModel:
    """Groundwater-level regressor plus flood-risk classifier.

    Trains once on the historical dataset and caches artifacts under
    ``models/artifacts/``. Pass ``retrain=True`` to force a fresh fit.
    """

    _ARTIFACT_VERSION: str = "v2"

    def __init__(self, dataset_path: Path | str = HISTORICAL_CSV, retrain: bool = False) -> None:
        self.dataset_path: Path = Path(dataset_path)
        self.metrics: ModelMetrics = ModelMetrics()
        self._gw_model: GradientBoostingRegressor | None = None
        self._flood_model: RandomForestClassifier | None = None
        self._gw_scaler: StandardScaler | None = None
        self._load_or_train(retrain=retrain)

    # ------------------------------------------------------------------ #
    # Persistence                                                         #
    # ------------------------------------------------------------------ #
    def _artifact_paths(self) -> dict[str, Path]:
        base = ARTIFACT_DIR / self._ARTIFACT_VERSION
        return {
            "gw": base.with_name(f"gw_model_{self._ARTIFACT_VERSION}.joblib"),
            "flood": base.with_name(f"flood_model_{self._ARTIFACT_VERSION}.joblib"),
            "scaler": base.with_name(f"gw_scaler_{self._ARTIFACT_VERSION}.joblib"),
            "metrics": base.with_name(f"metrics_{self._ARTIFACT_VERSION}.joblib"),
        }

    @staticmethod
    def _dataset_fingerprint(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()[:16]

    def _load_or_train(self, retrain: bool) -> None:
        paths = self._artifact_paths()
        if not retrain and all(p.exists() for p in paths.values()):
            try:
                self._gw_model = joblib.load(paths["gw"])
                self._flood_model = joblib.load(paths["flood"])
                self._gw_scaler = joblib.load(paths["scaler"])
                stored = joblib.load(paths["metrics"])
                fingerprint = self._dataset_fingerprint(self.dataset_path)
                if isinstance(stored, dict) and stored.get("dataset_hash") == fingerprint:
                    self.metrics = ModelMetrics(**stored["metrics"]) if "metrics" in stored else ModelMetrics()
                    logger.info("Loaded cached model artifacts.")
                    return
                logger.info("Dataset changed since last training; retraining.")
            except Exception:  # corrupted artifacts -> fall through to retrain
                logger.warning("Artifact load failed; retraining.", exc_info=True)

        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"Historical dataset not found at {self.dataset_path}. "
                "Run `python data_pipeline.py` to generate it first."
            )
        self._train()

    def save_models(self) -> None:
        """Persist fitted models, scaler and metrics to the artifact cache."""
        paths = self._artifact_paths()
        joblib.dump(self._gw_model, paths["gw"])
        joblib.dump(self._flood_model, paths["flood"])
        joblib.dump(self._gw_scaler, paths["scaler"])
        joblib.dump(
            {"metrics": self.metrics.as_dict(), "dataset_hash": self._dataset_fingerprint(self.dataset_path)},
            paths["metrics"],
        )

    # ------------------------------------------------------------------ #
    # Training                                                            #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _synthetic_river_and_soil(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        """Derive plausible river-level / soil-moisture covariates.

        The raw pipeline does not carry river telemetry; we synthesise stable
        proxies from rainfall and season so the flood classifier has usable
        signals without pretending to have real gauge data.
        """
        river_level = 8.0 + df["rainfall"].to_numpy() / 25.0 + rng.normal(0, 0.4, len(df))
        soil_moisture = np.clip(30.0 + df["rainfall"].to_numpy() / 8.0 + rng.normal(0, 3.0, len(df)), 5, 95)
        out = df.copy()
        out["river_level"] = river_level.round(2)
        out["soil_moisture"] = soil_moisture.round(2)
        return out

    def _train(self) -> None:
        df = pd.read_csv(self.dataset_path)
        required = set(GROUNDWATER_FEATURES + FLOOD_FEATURES[:1] + ["target"])
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Historical dataset missing columns: {sorted(missing)}")

        rng = np.random.default_rng(DEFAULT_RANDOM_SEED)
        df = self._synthetic_river_and_soil(df, rng)

        # ---------------- Groundwater regression ------------------------ #
        X_gw = df[GROUNDWATER_FEATURES].to_numpy(dtype=float)
        y_gw = df["target"].to_numpy(dtype=float)
        X_gw_tr, X_gw_te, y_gw_tr, y_gw_te = train_test_split(
            X_gw, y_gw, test_size=0.2, random_state=DEFAULT_RANDOM_SEED
        )
        self._gw_scaler = StandardScaler().fit(X_gw_tr)
        gw_model = GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.08, max_depth=4, random_state=DEFAULT_RANDOM_SEED
        ).fit(self._gw_scaler.transform(X_gw_tr), y_gw_tr)
        r2 = float(r2_score(y_gw_te, gw_model.predict(self._gw_scaler.transform(X_gw_te))))

        # ---------------- Flood classification -------------------------- #
        region_median = df.groupby("region")["rainfall"].transform("median")
        flood_label = ((df["rainfall"] > region_median * FLOOD_RAINFALL_MULTIPLE)
                       & (df["soil_moisture"] > 60)).astype(int)
        X_fl = df[FLOOD_FEATURES].to_numpy(dtype=float)
        y_fl = flood_label.to_numpy()
        X_fl_tr, X_fl_te, y_fl_tr, y_fl_te = train_test_split(
            X_fl, y_fl, test_size=0.2, random_state=DEFAULT_RANDOM_SEED, stratify=y_fl
        )
        flood_model = RandomForestClassifier(
            n_estimators=250, max_depth=10, class_weight="balanced", random_state=DEFAULT_RANDOM_SEED
        ).fit(X_fl_tr, y_fl_tr)
        y_pred = flood_model.predict(X_fl_te)

        self._gw_model = gw_model
        self._flood_model = flood_model
        self.metrics = ModelMetrics(
            groundwater_r2=round(r2, 4),
            flood_accuracy=round(float(accuracy_score(y_fl_te, y_pred)), 4),
            flood_f1=round(float(f1_score(y_fl_te, y_pred, zero_division=0)), 4),
            trained_rows=int(len(df)),
            extra={
                "flood_positive_rate": round(float(y_fl.mean()), 4),
                "feature_names_gw": GROUNDWATER_FEATURES,
                "feature_names_flood": FLOOD_FEATURES,
            },
        )
        self.save_models()
        logger.info("Models trained on %d rows: %s", len(df), self.metrics.as_dict())

    # ------------------------------------------------------------------ #
    # Inference                                                           #
    # ------------------------------------------------------------------ #
    def predict_groundwater(
        self,
        rainfall: float,
        groundwater: float,
        temp: float,
        humidity: float,
        evaporation: float,
    ) -> float:
        """Predict next-period groundwater depth (metres below ground)."""
        if self._gw_model is None or self._gw_scaler is None:
            raise RuntimeError("Model is not fitted.")
        features = np.array([[rainfall, groundwater, temp, humidity, evaporation]], dtype=float)
        prediction = float(self._gw_model.predict(self._gw_scaler.transform(features))[0])
        return round(float(np.clip(prediction, 1.0, 80.0)), 2)

    def predict_flood(
        self,
        rainfall: float,
        river_level: float,
        soil_moisture: float,
        temp: float,
        humidity: float,
    ) -> dict[str, Any]:
        """Classify flood risk and return probability-based confidence."""
        if self._flood_model is None:
            raise RuntimeError("Model is not fitted.")
        features = np.array([[rainfall, river_level, soil_moisture, temp, humidity]], dtype=float)
        risk = int(self._flood_model.predict(features)[0])
        probability = float(np.max(self._flood_model.predict_proba(features)[0]))
        return {
            "risk": risk,
            "risk_level": "High" if risk == 1 else "Low",
            "confidence": round(probability * 100.0, 2),
        }

    def feature_importance(self) -> dict[str, float]:
        """Return fitted groundwater-model feature importances."""
        if self._gw_model is None:
            raise RuntimeError("Model is not fitted.")
        return dict(zip(GROUNDWATER_FEATURES, np.round(self._gw_model.feature_importances_, 3)))

    def batch_predict(self, district_data: pd.DataFrame) -> pd.DataFrame:
        """Vectorised prediction over many districts at once."""
        if self._gw_model is None or self._gw_scaler is None or self._flood_model is None:
            raise RuntimeError("Model is not fitted.")

        defaults_gw = {"rainfall": 100.0, "groundwater": 20.0, "temperature": 25.0, "humidity": 65.0}
        gw_frame = district_data.reindex(columns=list(defaults_gw) + ["evaporation"], fill_value=None)
        gw_frame["evaporation"] = gw_frame["evaporation"].fillna(1500.0)
        gw_frame[list(defaults_gw)] = gw_frame[list(defaults_gw)].fillna(pd.Series(defaults_gw))
        gw_matrix = gw_frame[GROUNDWATER_FEATURES].to_numpy(dtype=float)
        gw_predictions = np.clip(self._gw_model.predict(self._gw_scaler.transform(gw_matrix)), 1.0, 80.0)

        defaults_fl = {"rainfall": 100.0, "river_level": 10.0, "soil_moisture": 40.0,
                       "temperature": 25.0, "humidity": 65.0}
        fl_frame = district_data.reindex(columns=list(defaults_fl))
        fl_frame = fl_frame.fillna(pd.Series(defaults_fl))
        fl_matrix = fl_frame[FLOOD_FEATURES].to_numpy(dtype=float)
        flood_probs = self._flood_model.predict_proba(fl_matrix)
        flood_labels = self._flood_model.classes_[np.argmax(flood_probs, axis=1)]

        result = district_data[["district", "state"]].copy() if {"district", "state"} <= set(district_data.columns) \
            else pd.DataFrame(index=district_data.index)
        result["predicted_groundwater"] = np.round(gw_predictions, 2)
        result["flood_risk"] = np.where(np.asarray(flood_labels) == 1, "High", "Low")
        result["flood_confidence"] = np.round(np.max(flood_probs, axis=1) * 100.0, 2)
        return result
