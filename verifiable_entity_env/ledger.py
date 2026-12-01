"""In-memory entity, signal, and CRM ledgers with human-owned field protection."""

from datetime import date, datetime, timezone
from typing import Any


HUMAN_OWNED_COLUMNS = ("ae_status", "contact_priority", "next_follow_up_date", "ae_notes")
PERMANENT_TABLES = {"entities", "groups", "exhibitions"}


def _as_date(value: str | date | datetime | None) -> date:
    if value is None:
        return datetime.now(timezone.utc).date()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(value[:10])


class EntityLedger:
    """Separate durable identity records from signals that age out of routing."""

    def __init__(self, signal_ttl_days: int = 60) -> None:
        if signal_ttl_days < 1:
            raise ValueError("signal_ttl_days must be positive")
        self.signal_ttl_days = signal_ttl_days
        self.entities: dict[str, dict[str, Any]] = {}
        self.groups: dict[str, dict[str, Any]] = {}
        self.exhibitions: dict[str, dict[str, Any]] = {}
        self.signals: dict[str, list[dict[str, Any]]] = {}
        self.crm_profiles: dict[str, dict[str, Any]] = {}

    def add_entity(self, entity_id: str, record: dict[str, Any]) -> dict[str, Any]:
        current = self.entities.setdefault(entity_id, {})
        current.update(record)
        return dict(current)

    def add_signal(self, entity_id: str, signal_type: str, observed_at: str | date | datetime, details: str = "") -> dict[str, Any]:
        signal = {"signal_type": signal_type, "observed_at": _as_date(observed_at).isoformat(), "details": details, "stale": False}
        self.signals.setdefault(entity_id, []).append(signal)
        return dict(signal)

    def mark_stale_signals_over_60d(self, as_of: str | date | datetime | None = None) -> int:
        cutoff_date = _as_date(as_of)
        marked = 0
        for items in self.signals.values():
            for signal in items:
                age = (cutoff_date - _as_date(signal["observed_at"])).days
                stale = age > self.signal_ttl_days
                if stale and not signal["stale"]:
                    marked += 1
                signal["stale"] = stale
        return marked

    def fresh_signals(self, entity_id: str, as_of: str | date | datetime | None = None) -> list[dict[str, Any]]:
        today = _as_date(as_of)
        fresh = []
        for signal in self.signals.get(entity_id, []):
            age = (today - _as_date(signal["observed_at"])).days
            if 0 <= age <= self.signal_ttl_days:
                fresh.append(dict(signal))
        return fresh

    def has_fresh_signal(self, entity_id: str, signal_types: set[str], as_of: str | date | datetime | None = None) -> bool:
        return any(signal["signal_type"] in signal_types for signal in self.fresh_signals(entity_id, as_of))

    def upsert_crm_profile(self, entity_id: str, automated_fields: dict[str, Any]) -> dict[str, Any]:
        profile = self.crm_profiles.setdefault(entity_id, {})
        human_values = {key: profile[key] for key in HUMAN_OWNED_COLUMNS if key in profile}
        refresh_values = {key: value for key, value in automated_fields.items() if key not in HUMAN_OWNED_COLUMNS and key != "human_locked"}
        profile.update(refresh_values)
        profile.update(human_values)
        profile.setdefault("human_locked", False)
        return dict(profile)

    def apply_human_correction(self, entity_id: str, corrections: dict[str, Any]) -> dict[str, Any]:
        profile = self.crm_profiles.setdefault(entity_id, {})
        for key, value in corrections.items():
            if key in HUMAN_OWNED_COLUMNS:
                profile[key] = value
        profile["human_locked"] = True
        return dict(profile)

    def apply_automated_routing(self, entity_id: str, routing_fields: dict[str, Any]) -> bool:
        profile = self.crm_profiles.setdefault(entity_id, {})
        if profile.get("human_locked", False):
            return False
        for key, value in routing_fields.items():
            if key not in HUMAN_OWNED_COLUMNS and key != "human_locked":
                profile[key] = value
        return True

    def safe_cleanup(self, table: str, key: str) -> bool:
        if table in PERMANENT_TABLES:
            raise ValueError("Permanent ledger table cannot be cleaned up: " + table)
        collection = getattr(self, table, None)
        if not isinstance(collection, dict):
            raise ValueError("Unknown cleanup table: " + table)
        return collection.pop(key, None) is not None
