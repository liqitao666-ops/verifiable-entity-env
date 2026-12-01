"""Priority order, dual watermarks, promotion, and rollover tests."""

import unittest

from verifiable_entity_env.ledger import EntityLedger
from verifiable_entity_env.scheduler import PriorityScheduler


class SchedulerAndQuotaTests(unittest.TestCase):
    def test_priority_tiers_preempt_in_configured_order(self) -> None:
        ledger = EntityLedger()
        ledger.add_signal("p1-entity", "active_hiring", "2026-02-28")
        scheduler = PriorityScheduler(ledger=ledger, today="2026-03-01")
        scheduler.enqueue("p3", "task-p3", "P3")
        scheduler.enqueue("p2", "task-p2", "P2")
        scheduler.enqueue("p1", "task-p1", "P1", "trade_show", "p1-entity")
        scheduler.register_batch("batch-a", 2)
        scheduler.enqueue("batch", "task-batch", "P0_BATCH", batch_id="batch-a")
        scheduler.enqueue("urgent", "task-urgent", "P0")
        self.assertEqual([scheduler.next_ticket()["ticket_id"] for _ in range(5)], ["urgent", "batch", "p1", "p2", "p3"])

    def test_trade_show_is_promoted_only_with_a_fresh_complementary_signal(self) -> None:
        ledger = EntityLedger()
        ledger.add_signal("co-1", "active_hiring", "2026-02-01")
        scheduler = PriorityScheduler(ledger=ledger, today="2026-03-01")
        promoted = scheduler.enqueue("trade-1", "task-1", "P2", "trade_show", "co-1")
        stale_ledger = EntityLedger()
        stale_ledger.add_signal("co-2", "filing", "2025-12-01")
        other = PriorityScheduler(ledger=stale_ledger, today="2026-03-01")
        not_promoted = other.enqueue("trade-2", "task-2", "P2", "trade_show", "co-2")
        self.assertEqual(promoted["priority_tier"], "P1")
        self.assertEqual(not_promoted["priority_tier"], "P3")

    def test_regular_quota_batch_buffer_and_p0_bypass(self) -> None:
        scheduler = PriorityScheduler(today="2026-03-01")
        for index in range(80):
            ticket = scheduler.enqueue("regular-" + str(index), "task-" + str(index), "P3")
            self.assertEqual(ticket["status"], "QUEUED")
        regular_overflow = scheduler.enqueue("regular-overflow", "task-overflow", "P3")
        self.assertEqual(regular_overflow["status"], "PAUSED_RESUMABLE")
        scheduler.register_batch("batch-110", 31)
        for index in range(30):
            ticket = scheduler.enqueue("batch-" + str(index), "batch-task-" + str(index), "P0_BATCH", batch_id="batch-110")
            self.assertEqual(ticket["status"], "QUEUED")
        batch_overflow = scheduler.enqueue("batch-overflow", "batch-task-overflow", "P0_BATCH", batch_id="batch-110")
        self.assertEqual(batch_overflow["status"], "PAUSED_RESUMABLE")
        urgent = scheduler.enqueue("urgent", "urgent-task", "P0")
        self.assertEqual(urgent["status"], "QUEUED")
        self.assertEqual(urgent["deferred_until_date"], None)
        self.assertEqual(scheduler.daily_deep_count, 110)

    def test_paused_batch_resumes_on_next_utc_day_and_progress_is_aggregated(self) -> None:
        scheduler = PriorityScheduler(today="2026-03-01")
        scheduler.register_batch("batch-resume", 3, prechecked=1)
        scheduler.enqueue("batch-first", "task-first", "P0_BATCH", batch_id="batch-resume")
        scheduler.enqueue("batch-second", "task-second", "P0_BATCH", batch_id="batch-resume")
        first = scheduler.next_ticket()
        scheduler.settle(first["ticket_id"])
        progress = scheduler.get_batch_progress("batch-resume")
        self.assertEqual(progress, {"precheck": 1, "queue": 1, "deferred": 0, "settled": 1, "total": 3})

        full = PriorityScheduler(today="2026-03-01")
        full.register_batch("batch-full-a", 100)
        full.register_batch("batch-full-b", 11)
        for index in range(100):
            full.enqueue("full-" + str(index), "task-" + str(index), "P0_BATCH", batch_id="batch-full-a")
        for index in range(10):
            full.enqueue("full-" + str(index + 100), "task-" + str(index + 100), "P0_BATCH", batch_id="batch-full-b")
        deferred = full.enqueue("full-overflow", "task-overflow", "P0_BATCH", batch_id="batch-full-b")
        self.assertEqual(deferred["status"], "PAUSED_RESUMABLE")
        self.assertEqual(deferred["deferred_until_date"], "2026-03-02")
        self.assertEqual(full.rollover(), 1)
        self.assertEqual(full.tickets["full-overflow"]["status"], "QUEUED")


if __name__ == "__main__":
    unittest.main()
