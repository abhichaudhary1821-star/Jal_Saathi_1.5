"""Persistence layer for Jal Saathi.

Rewritten with:
* context-managed connections (no leaked handles on exceptions),
* fully parameterised SQL and whitelisted table names (no injection),
* indexes on the columns used for filtering/ordering,
* timezone-aware UTC timestamps,
* type hints and docstrings throughout.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

import pandas as pd

from config import DB_PATH

# Whitelist of tables that may be exported; anything else is rejected.
_EXPORTABLE_TABLES: frozenset[str] = frozenset(
    {
        "predictions",
        "alerts",
        "subscribers",
        "water_quality",
        "monsoon_forecast",
        "alert_logs",
        "dam_levels",
    }
)


def _utcnow_iso() -> str:
    """Return a timezone-aware UTC ISO-8601 timestamp."""
    return datetime.now(timezone.utc).isoformat()


class WaterDatabase:
    """SQLite-backed store for predictions, alerts, subscribers and telemetry."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path: Path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    # ------------------------------------------------------------------ #
    # Connection / schema management                                      #
    # ------------------------------------------------------------------ #
    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a connection, committing on success and always closing."""
        conn = sqlite3.connect(self.db_path, timeout=15)
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    state TEXT NOT NULL,
                    district TEXT NOT NULL,
                    flood_risk INTEGER,
                    groundwater_level REAL,
                    predicted_groundwater REAL,
                    rainfall REAL,
                    temperature REAL,
                    humidity REAL,
                    timestamp TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_predictions_state_ts
                    ON predictions (state, timestamp DESC);

                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    state TEXT NOT NULL,
                    district TEXT NOT NULL,
                    alert_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    message TEXT,
                    sent INTEGER DEFAULT 0,
                    timestamp TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_alerts_state_ts
                    ON alerts (state, timestamp DESC);

                CREATE TABLE IF NOT EXISTS subscribers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT,
                    phone TEXT,
                    name TEXT,
                    state TEXT,
                    district TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS water_quality (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    state TEXT NOT NULL,
                    district TEXT,
                    ph REAL, tds REAL, turbidity REAL, chloride REAL,
                    nitrate REAL, fluoride REAL, iron REAL, arsenic REAL,
                    timestamp TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS monsoon_forecast (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    state TEXT NOT NULL,
                    year INTEGER NOT NULL,
                    month TEXT NOT NULL,
                    predicted_rainfall REAL,
                    normal_rainfall REAL,
                    anomaly TEXT,
                    flood_probability TEXT,
                    timestamp TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS alert_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    message TEXT,
                    recipients TEXT,
                    timestamp TEXT NOT NULL,
                    status TEXT,
                    dispatcher TEXT,
                    acknowledged INTEGER DEFAULT 0,
                    acknowledged_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_alert_logs_ts
                    ON alert_logs (timestamp DESC);

                CREATE TABLE IF NOT EXISTS dam_levels (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dam_name TEXT NOT NULL,
                    current_level REAL,
                    inflow REAL,
                    outflow REAL,
                    storage_pct REAL,
                    status TEXT,
                    timestamp TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_dam_levels_name_ts
                    ON dam_levels (dam_name, timestamp DESC);
                """
            )

    # ------------------------------------------------------------------ #
    # Generic helpers                                                     #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _dataframe(query: str, params: Sequence[Any], conn: sqlite3.Connection) -> pd.DataFrame:
        return pd.read_sql_query(query, conn, params=list(params))

    # ------------------------------------------------------------------ #
    # Predictions                                                         #
    # ------------------------------------------------------------------ #
    def save_prediction(
        self,
        state: str,
        district: str,
        flood_risk: int,
        groundwater: float,
        predicted_gw: float,
        rainfall: float,
        temp: float,
        humidity: float,
    ) -> None:
        """Persist one model prediction."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO predictions
                    (state, district, flood_risk, groundwater_level,
                     predicted_groundwater, rainfall, temperature, humidity, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (state, district, int(flood_risk), float(groundwater), float(predicted_gw),
                 float(rainfall), float(temp), float(humidity), _utcnow_iso()),
            )

    def get_predictions(
        self,
        state: str | None = None,
        district: str | None = None,
        limit: int = 100,
    ) -> pd.DataFrame:
        """Return the most recent predictions, optionally filtered by location."""
        query = "SELECT * FROM predictions"
        params: list[Any] = []
        clauses: list[str] = []
        if state:
            clauses.append("state = ?")
            params.append(state)
        if district:
            clauses.append("district = ?")
            params.append(district)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(int(limit))
        with self._connect() as conn:
            return self._dataframe(query, params, conn)

    # ------------------------------------------------------------------ #
    # Alerts                                                              #
    # ------------------------------------------------------------------ #
    def save_alert(
        self,
        state: str,
        district: str,
        alert_type: str,
        severity: str,
        message: str,
        sent: bool = True,
    ) -> None:
        """Persist an alert record."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO alerts (state, district, alert_type, severity, message, sent, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (state, district, alert_type, severity, message, int(sent), _utcnow_iso()),
            )

    def get_alerts(
        self,
        state: str | None = None,
        severity: str | None = None,
        limit: int = 50,
    ) -> pd.DataFrame:
        """Return recent alerts, optionally filtered by state/severity."""
        query = "SELECT * FROM alerts"
        params: list[Any] = []
        clauses: list[str] = []
        if state:
            clauses.append("state = ?")
            params.append(state)
        if severity:
            clauses.append("severity = ?")
            params.append(severity)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(int(limit))
        with self._connect() as conn:
            return self._dataframe(query, params, conn)

    def log_alert(
        self,
        title: str,
        message: str,
        recipients: str | Sequence[str],
        timestamp: str | None = None,
        status: str = "sent",
        dispatcher: str = "mock",
    ) -> int:
        """Insert an alert-dispatch log row and return its generated id."""
        recipients_str = recipients if isinstance(recipients, str) else ", ".join(recipients)
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO alert_logs (title, message, recipients, timestamp, status, dispatcher)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (title, message, recipients_str, timestamp or _utcnow_iso(), status, dispatcher),
            )
            return int(cursor.lastrowid or 0)

    def get_alert_logs(self, limit: int = 100) -> pd.DataFrame:
        """Return recent alert-dispatch log entries."""
        with self._connect() as conn:
            return self._dataframe(
                "SELECT * FROM alert_logs ORDER BY timestamp DESC LIMIT ?",
                [int(limit)],
                conn,
            )

    def acknowledge_alert(self, alert_id: int) -> bool:
        """Mark an alert-log entry acknowledged. Returns True when a row changed."""
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE alert_logs SET acknowledged = 1, acknowledged_at = ? WHERE id = ?",
                (_utcnow_iso(), int(alert_id)),
            )
            return cursor.rowcount > 0

    # ------------------------------------------------------------------ #
    # Subscribers                                                         #
    # ------------------------------------------------------------------ #
    def add_subscriber(
        self,
        email: str | None,
        phone: str | None,
        name: str | None,
        state: str | None = None,
        district: str | None = None,
    ) -> None:
        """Register an alert subscriber."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO subscribers (email, phone, name, state, district, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (email, phone, name, state, district, _utcnow_iso()),
            )

    def get_subscribers(self) -> pd.DataFrame:
        """Return all subscribers."""
        with self._connect() as conn:
            return self._dataframe("SELECT * FROM subscribers ORDER BY id", [], conn)

    # ------------------------------------------------------------------ #
    # Water quality & monsoon forecasts                                   #
    # ------------------------------------------------------------------ #
    def save_water_quality(self, state: str, district: str | None, quality_data: dict[str, float]) -> None:
        """Persist a water-quality sample keyed by BIS parameter names."""
        keys = ("ph", "tds", "turbidity", "chloride", "nitrate", "fluoride", "iron", "arsenic")
        values = [quality_data.get(key) for key in keys]
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO water_quality (state, district, {', '.join(keys)}, timestamp)
                VALUES (?, ?, {', '.join('?' * len(keys))}, ?)
                """,
                [state, district, *values, _utcnow_iso()],
            )

    def get_water_quality(self, state: str | None = None, limit: int = 50) -> pd.DataFrame:
        """Return recent water-quality samples, optionally filtered by state."""
        query = "SELECT * FROM water_quality"
        params: list[Any] = []
        if state:
            query += " WHERE state = ?"
            params.append(state)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(int(limit))
        with self._connect() as conn:
            return self._dataframe(query, params, conn)

    def save_monsoon_forecast(self, state: str, year: int, forecast_data: list[dict[str, Any]]) -> None:
        """Persist monthly monsoon-forecast rows in a single transaction."""
        rows = [
            (
                state,
                int(year),
                month_data["month"],
                month_data["predicted_rainfall"],
                month_data["normal_rainfall"],
                month_data["anomaly"],
                month_data["flood_probability"],
                _utcnow_iso(),
            )
            for month_data in forecast_data
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO monsoon_forecast
                    (state, year, month, predicted_rainfall, normal_rainfall,
                     anomaly, flood_probability, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    # ------------------------------------------------------------------ #
    # Statistics & export                                                 #
    # ------------------------------------------------------------------ #
    def get_statistics(self) -> dict[str, int]:
        """Return headline counts used by dashboard KPI cards."""
        with self._connect() as conn:
            cursor = conn.cursor()

            def count(sql: str) -> int:
                cursor.execute(sql)
                return int(cursor.fetchone()[0])

            return {
                "total_predictions": count("SELECT COUNT(*) FROM predictions"),
                "total_alerts": count("SELECT COUNT(*) FROM alerts"),
                "total_subscribers": count("SELECT COUNT(*) FROM subscribers"),
                "high_risk_count": count("SELECT COUNT(*) FROM predictions WHERE flood_risk = 1"),
            }

    def export_to_csv(self, table_name: str, output_path: Path | str) -> Path:
        """Export a whitelisted table to CSV. Raises ValueError otherwise."""
        if table_name not in _EXPORTABLE_TABLES:
            raise ValueError(f"Table '{table_name}' is not exportable.")
        out = Path(output_path)
        with self._connect() as conn:
            df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)  # noqa: S608 - whitelisted
        df.to_csv(out, index=False)
        return out
