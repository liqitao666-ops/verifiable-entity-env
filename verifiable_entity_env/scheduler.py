"""Deterministic priority scheduling with daily watermarks and resumable batches."""

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .ledger import EntityLedger
from .resources import resolve_resource


POLICY_PATH = resolve_resource(Path("configs") / "workflow_policy.json")


def _utc_day(value: str | date | datetime | None) -> date:
    if value is None:
        return datetime.now(timezone.utc).date()
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).date() if value.tzinfo else value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(value[:10])


class PriorityScheduler:
    """Admit and order tickets using the checked-in five-tier policy."""

    def __init__(self, ledger: EntityLedger | None = None, config_path: str | Path | None = None, today: str | date | None = None) -> None:
        path = Path(config_path) if config_path else POLICY_PATH
        with path.open("r", encoding="utf-8") as handle:
            self.policy = json.load(handle)
        self.ledger = ledger or EntityLedger(self.policy["signal_staleness_days"])
        self.current_day = _utc_day(today)
        self.daily_deep_count = 0
        self.tickets: dict[str, dict[str, Any]] = {}
        self._sequence = 0
        self._batch_prechecks: dict[str, int] = {}
        self._batch_sizes: dict[str, int] = {}

    def register_batch(self, batch_id: str, item_count: int, prechecked: int = 0) -> None:
        if not batch_id or not 2 <= item_count <= 100:
            raise ValueError("A directed batch requires an id and 2 to 100 items")
        if not 0 <= prechecked <= item_count:
            raise ValueError("prechecked must be within the batch size")
        if batch_id in self._batch_sizes:
            raise ValueError("batch_id must be unique: " + batch_id)
        self._batch_prechecks[batch_id] = prechecked
        self._batch_sizes[batch_id] = item_count

    def _select_tier(self, priority_tier: str | None, signal_type: str | None, entity_id: str | None, as_of: date) -> str:
        if priority_tier is not None:
            if priority_tier not in self.policy["priority_scores"]:
                raise ValueError("Unknown priority tier: " + priority_tier)
            if priority_tier == "P1":
                if signal_type != "trade_show" or not entity_id or not self.ledger.has_fresh_signal(entity_id, {"active_hiring", "filing"}, as_of):
                    raise ValueError("P1 requires a trade-show signal and a fresh hiring or filing signal")
            if priority_tier == "P2" and signal_type == "trade_show":
                if entity_id and self.ledger.has_fresh_signal(entity_id, {"active_hiring", "filing"}, as_of):
                    return "P1"
                return "P3"
            return priority_tier
        if signal_type == "urgent":
            return "P0"
        if signal_type == "directed_batch":
            return "P0_BATCH"
        if signal_type == "trade_show":
            if entity_id and self.ledger.has_fresh_signal(entity_id, {"active_hiring", "filing"}, as_of):
                return "P1"
            return "P3"
        if signal_type in {"active_hiring", "filing"}:
            return "P2"
        return "P3"

    def enqueue(self, ticket_id: str, task_id: str, priority_tier: str | None = None, signal_type: str | None = None, entity_id: str | None = None, batch_id: str | None = None, created_at: str | date | datetime | None = None, item_index: int | None = None) -> dict[str, Any]:
        if ticket_id in self.tickets:
            raise ValueError("ticket_id must be unique: " + ticket_id)
        day = _utc_day(created_at) if created_at is not None else self.current_day
        if day > self.current_day:
            self.rollover(day)
        tier = self._select_tier(priority_tier, signal_type, entity_id, day)
        if tier == "P0_BATCH" and (not batch_id or batch_id not in self._batch_sizes):
            raise ValueError("P0_BATCH tickets require a registered batch_id")
        if batch_id and batch_id in self._batch_sizes:
            current = sum(ticket["batch_id"] == batch_id for ticket in self.tickets.values())
            if current + self._batch_prechecks[batch_id] >= self._batch_sizes[batch_id]:
                raise ValueError("batch has no remaining items: " + batch_id)
        regular_limit = self.policy["daily_deep_limit"]
        batch_limit = self.policy["batch_buffer_limit"]
        admitted = False
        if tier == "P0":
            admitted = True
        elif tier == "P0_BATCH":
            admitted = self.daily_deep_count < batch_limit
        else:
            admitted = self.daily_deep_count < regular_limit
        self._sequence += 1
        ticket = {
            "ticket_id": ticket_id,
            "task_id": task_id,
            "priority_tier": tier,
            "priority_score": self.policy["priority_scores"][tier],
            "status": "QUEUED" if admitted else "PAUSED_RESUMABLE",
            "created_at": (created_at.isoformat() if isinstance(created_at, (date, datetime)) else str(created_at or self.current_day.isoformat())),
            "deferred_until_date": None if admitted else (self.current_day + timedelta(days=1)).isoformat(),
            "batch_id": batch_id,
            "item_index": item_index,
            "_sequence": self._sequence,
        }
        self.tickets[ticket_id] = ticket
        if admitted and tier != "P0":
            self.daily_deep_count += 1
        if batch_id and batch_id not in self._batch_prechecks:
            self._batch_prechecks[batch_id] = 0
        return {key: value for key, value in ticket.items() if not key.startswith("_")}

    def next_ticket(self) -> dict[str, Any] | None:
        queued = [ticket for ticket in self.tickets.values() if ticket["status"] == "QUEUED"]
        if not queued:
            return None
        queued.sort(key=lambda ticket: (-ticket["priority_score"], ticket["_sequence"]))
        selected = queued[0]
        selected["status"] = "IN_PROGRESS"
        return {key: value for key, value in selected.items() if not key.startswith("_")}

    def settle(self, ticket_id: str) -> None:
        if ticket_id not in self.tickets:
            raise KeyError(ticket_id)
        self.tickets[ticket_id]["status"] = "SETTLED"

    def rollover(self, next_utc_date: str | date | None = None) -> int:
        next_day = _utc_day(next_utc_date) if next_utc_date is not None else self.current_day + timedelta(days=1)
        if next_day <= self.current_day:
            raise ValueError("rollover date must be after the current UTC date")
        self.current_day = next_day
        self.daily_deep_count = 0
        resumed = 0
        deferred = sorted((ticket for ticket in self.tickets.values() if ticket["status"] == "PAUSED_RESUMABLE" and ticket["deferred_until_date"] <= next_day.isoformat()), key=lambda ticket: ticket["_sequence"])
        for ticket in deferred:
            limit = self.policy["batch_buffer_limit"] if ticket["priority_tier"] == "P0_BATCH" else self.policy["daily_deep_limit"]
            if self.daily_deep_count >= limit:
                ticket["deferred_until_date"] = (next_day + timedelta(days=1)).isoformat()
                continue
            ticket["status"] = "QUEUED"
            ticket["deferred_until_date"] = None
            self.daily_deep_count += 1
            resumed += 1
        return resumed

    def get_batch_progress(self, batch_id: str) -> dict[str, int]:
        members = [ticket for ticket in self.tickets.values() if ticket["batch_id"] == batch_id]
        return {
            "precheck": self._batch_prechecks.get(batch_id, 0),
            "queue": sum(ticket["status"] in {"QUEUED", "IN_PROGRESS"} for ticket in members),
            "deferred": sum(ticket["status"] == "PAUSED_RESUMABLE" for ticket in members),
            "settled": sum(ticket["status"] == "SETTLED" for ticket in members),
            "total": self._batch_sizes.get(batch_id, len(members) + self._batch_prechecks.get(batch_id, 0)),
        }
