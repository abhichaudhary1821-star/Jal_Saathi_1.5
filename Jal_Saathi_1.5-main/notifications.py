"""Alert routing and delivery for Jal Saathi.

Design:

* :class:`AlertRouter` fans alerts out to official recipients (Ministry of
  Jal Shakti, state control rooms, NDRF) and persists every dispatch.
* Delivery is pluggable via :class:`NotificationBackend`. The default
  :class:`MockBackend` records messages without side effects; configure the
  SMTP/Twilio environment variables to enable :class:`EmailBackend` /
  :class:`SmsBackend`.
* Subscriber management and threshold-based alert generation live in
  :class:`AlertSystem`, which now keeps *real* dispatch history (the legacy
  ``get_alert_history`` returned subscribers — a bug).
"""
from __future__ import annotations

import logging
import os
import smtplib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Any, Protocol, Sequence

import requests

from config import HTTP_TIMEOUT_SECONDS
from database import WaterDatabase

logger = logging.getLogger(__name__)


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# --------------------------------------------------------------------------- #
# Official recipient directory                                                 #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Contact:
    """A named alert recipient."""

    name: str
    email: str | None = None
    phone: str | None = None


MINISTRY_CONTACTS: tuple[Contact, ...] = (
    Contact("Ministry of Jal Shakti", email="secy-mowr@nic.in"),
    Contact("National Water Mission", email="nwm@nic.in"),
)
NDRF_CONTACTS: tuple[Contact, ...] = (
    Contact("NDRF HQ", email="ndrf-hq@nic.in", phone="+91-11-26166169"),
    Contact("State Control Room", email="scr@nic.in"),
)
STATE_CONTACTS: dict[str, Contact] = {
    "Punjab": Contact("Punjab Water Resources", email="punjabwater@nic.in", phone="+91-172-2740018"),
    "Manipur": Contact("Manipur Water Resources", email="manipurwater@nic.in", phone="+91-385-2451394"),
    "Delhi": Contact("Delhi Jal Board", email="djb@delhi.gov.in", phone="+91-11-23632363"),
}
_FALLBACK_STATE_CONTACT = Contact("State Water Resources Department", email="irrigation@state.gov.in")


# --------------------------------------------------------------------------- #
# Delivery backends                                                            #
# --------------------------------------------------------------------------- #
class NotificationBackend(Protocol):
    """Anything that can deliver one message."""

    def send(self, contact: Contact, subject: str, body: str) -> dict[str, Any]:
        ...  # pragma: no cover


@dataclass
class MockBackend:
    """Records deliveries in memory; safe default with zero side effects."""

    sent: list[dict[str, Any]] = field(default_factory=list)

    def send(self, contact: Contact, subject: str, body: str) -> dict[str, Any]:
        record = {"to": contact.name, "subject": subject, "status": "mock_sent"}
        self.sent.append(record)
        logger.info("[mock] alert -> %s | %s", contact.name, subject)
        return record


class EmailBackend:
    """SMTP delivery (Gmail by default). Enabled when SMTP_EMAIL is set."""

    def __init__(self) -> None:
        self._email = os.getenv("SMTP_EMAIL")
        self._password = os.getenv("SMTP_PASSWORD")
        self._host = os.getenv("SMTP_HOST", "smtp.gmail.com")
        self._port = int(os.getenv("SMTP_PORT", "587"))

    @property
    def configured(self) -> bool:
        return bool(self._email and self._password)

    def send(self, contact: Contact, subject: str, body: str) -> dict[str, Any]:
        if not self.configured or not contact.email:
            return {"to": contact.email or contact.name, "status": "skipped_no_credentials"}
        message = MIMEMultipart()
        message["From"], message["To"], message["Subject"] = self._email, contact.email, subject
        message.attach(MIMEText(body, "plain"))
        try:
            with smtplib.SMTP(self._host, self._port, timeout=HTTP_TIMEOUT_SECONDS) as server:
                server.starttls()
                server.login(self._email, self._password)  # type: ignore[arg-type]
                server.sendmail(self._email, [contact.email], message.as_string())
            return {"to": contact.email, "status": "sent"}
        except Exception as exc:
            logger.error("Email delivery to %s failed: %s", contact.email, exc)
            return {"to": contact.email, "status": "error", "error": str(exc)}


class SmsBackend:
    """Twilio SMS delivery. Enabled when TWILIO_SID / TOKEN / PHONE are set."""

    def __init__(self) -> None:
        self._sid = os.getenv("TWILIO_SID")
        self._token = os.getenv("TWILIO_TOKEN")
        self._from_phone = os.getenv("TWILIO_PHONE")

    @property
    def configured(self) -> bool:
        return bool(self._sid and self._token and self._from_phone)

    def send(self, contact: Contact, subject: str, body: str) -> dict[str, Any]:
        if not self.configured or not contact.phone:
            return {"to": contact.phone or contact.name, "status": "skipped_no_credentials"}
        try:
            response = requests.post(
                f"https://api.twilio.com/2010-04-01/Accounts/{self._sid}/Messages.json",
                auth=(self._sid, self._token),
                data={"To": contact.phone, "From": self._from_phone, "Body": f"{subject}: {body}"},
                timeout=HTTP_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            return {"to": contact.phone, "status": "sent"}
        except requests.RequestException as exc:
            logger.error("SMS delivery to %s failed: %s", contact.phone, exc)
            return {"to": contact.phone, "status": "error", "error": str(exc)}


# --------------------------------------------------------------------------- #
# Router                                                                       #
# --------------------------------------------------------------------------- #
class AlertRouter:
    """Compose, deliver and log alerts to official recipients."""

    def __init__(
        self,
        db: WaterDatabase | None = None,
        backend: NotificationBackend | None = None,
    ) -> None:
        self.db = db
        self.backend: NotificationBackend = backend if backend is not None else MockBackend()

    @staticmethod
    def _resolve_contacts(recipients: Sequence[str], state: str | None) -> list[Contact]:
        contacts: list[Contact] = []
        for choice in recipients:
            choice = choice.lower().strip()
            if choice == "ministry":
                contacts.extend(MINISTRY_CONTACTS)
            elif choice == "ndrf":
                contacts.extend(NDRF_CONTACTS)
            elif choice == "state" and state:
                contacts.append(STATE_CONTACTS.get(state, _FALLBACK_STATE_CONTACT))
        # De-duplicate while preserving order.
        seen: set[str] = set()
        unique: list[Contact] = []
        for contact in contacts:
            if contact.name not in seen:
                seen.add(contact.name)
                unique.append(contact)
        return unique

    def dispatch_alert(
        self,
        alert_type: str,
        district: str,
        state: str,
        message: str,
        recipients: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Deliver an alert and persist it. Returns a structured receipt."""
        chosen = list(recipients) if recipients else ["ministry", "state", "ndrf"]
        contacts = self._resolve_contacts(chosen, state)
        subject = f"{alert_type} Alert for {district}, {state}"

        results = [self.backend.send(contact, subject, message) for contact in contacts]

        alert_id: int | None = None
        if self.db is not None:
            alert_id = self.db.log_alert(
                title=alert_type,
                message=f"{district}, {state}: {message}",
                recipients=[c.name for c in contacts],
                timestamp=_utcnow_iso(),
                status="sent" if any(r["status"] != "error" for r in results) else "failed",
                dispatcher=type(self.backend).__name__,
            )

        return {
            "alert_id": alert_id,
            "alert_type": alert_type,
            "district": district,
            "state": state,
            "recipients": [c.name for c in contacts],
            "results": results,
            "timestamp": _utcnow_iso(),
        }


# --------------------------------------------------------------------------- #
# Threshold-based subscriber alerts                                            #
# --------------------------------------------------------------------------- #
@dataclass
class Subscriber:
    """A person registered for threshold-based notifications."""

    name: str
    email: str | None
    phone: str | None
    state: str | None = None
    district: str | None = None


class AlertSystem:
    """Generates threshold-based alerts and notifies matching subscribers."""

    GROUNDWATER_CRITICAL_M: float = 10.0
    GROUNDWATER_WARNING_M: float = 15.0

    def __init__(self, db: WaterDatabase | None = None) -> None:
        self.db = db
        self.subscribers: dict[str, Subscriber] = {}
        self.history: list[dict[str, Any]] = []
        self._email_backend = EmailBackend()
        self._sms_backend = SmsBackend()

    # -- subscriber registry -------------------------------------------------
    def add_subscriber(
        self,
        email: str | None,
        phone: str | None,
        name: str,
        state: str | None = None,
        district: str | None = None,
    ) -> int:
        """Register a subscriber keyed by e-mail; returns registry size."""
        key = (email or phone or name).strip().lower()
        self.subscribers[key] = Subscriber(name=name, email=email, phone=phone, state=state, district=district)
        return len(self.subscribers)

    def remove_subscriber(self, email: str) -> bool:
        """Unregister a subscriber. Returns True when found."""
        return self.subscribers.pop(email.strip().lower(), None) is not None

    # -- delivery ------------------------------------------------------------
    def _notify(self, subscriber: Subscriber, alert: dict[str, str]) -> None:
        subject = f"JalSaathi Alert: {alert['type'].title()}"
        if subscriber.email:
            result = self._email_backend.send(Contact(subscriber.name, email=subscriber.email), subject, alert["message"])
            self.history.append({"channel": "email", **result, "alert": alert["type"]})
        if subscriber.phone:
            result = self._sms_backend.send(Contact(subscriber.name, phone=subscriber.phone), subject, alert["message"])
            self.history.append({"channel": "sms", **result, "alert": alert["type"]})

    def check_and_alert(
        self,
        flood_risk: int,
        groundwater_level: float,
        state: str,
        district: str,
        river_level: float | None = None,
    ) -> list[dict[str, str]]:
        """Evaluate thresholds, notify matching subscribers, return alerts."""
        alerts: list[dict[str, str]] = []

        if flood_risk == 1:
            river_note = f" River level: {river_level}m." if river_level is not None else ""
            alerts.append({
                "type": "flood",
                "severity": "high",
                "message": f"FLOOD ALERT: High flood risk detected in {district}, {state}.{river_note} "
                           "Take precautionary measures immediately.",
            })

        if groundwater_level < self.GROUNDWATER_CRITICAL_M:
            alerts.append({
                "type": "groundwater",
                "severity": "critical",
                "message": f"GROUNDWATER ALERT: Critical low groundwater ({groundwater_level}m) in {district}, {state}. "
                           "Consider water conservation measures.",
            })
        elif groundwater_level < self.GROUNDWATER_WARNING_M:
            alerts.append({
                "type": "groundwater",
                "severity": "moderate",
                "message": f"GROUNDWATER WARNING: Low groundwater ({groundwater_level}m) in {district}, {state}. Monitor usage.",
            })

        for subscriber in self.subscribers.values():
            if subscriber.state in (None, state):
                for alert in alerts:
                    self._notify(subscriber, alert)

        if self.db is not None:
            for alert in alerts:
                self.db.save_alert(state, district, alert["type"], alert["severity"], alert["message"])
        return alerts

    def get_alert_history(self) -> list[dict[str, Any]]:
        """Return actual delivery attempts from this session."""
        return list(self.history)
