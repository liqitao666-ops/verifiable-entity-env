"""Fail-open triage and human-safe ledger behaviour tests."""

import unittest

from verifiable_entity_env.ledger import EntityLedger
from verifiable_entity_env.triage_gate import evaluate_triage


class TriageAndLedgerTests(unittest.TestCase):
    def test_only_high_confidence_valid_drop_can_end_early(self) -> None:
        drop = {"decision": "DROP_NON_TARGET", "suspected_role": "formation agency", "confidence": "HIGH", "reason": "The evidence shows incorporation services only."}
        self.assertEqual(evaluate_triage(drop)["decision"], "DROP_NON_TARGET")
        medium = dict(drop, confidence="MEDIUM")
        self.assertEqual(evaluate_triage(medium)["decision"], "PASS_TO_DEEP_AUDIT")
        self.assertTrue(evaluate_triage(medium)["override_applied"])

    def test_invalid_verdict_and_timeout_fail_open(self) -> None:
        invalid = {"decision": "DROP_NON_TARGET", "confidence": "HIGH"}
        result = evaluate_triage(invalid)
        self.assertEqual(result["decision"], "PASS_TO_DEEP_AUDIT")
        self.assertTrue(result["schema_errors"])
        valid_drop = {"decision": "DROP_NON_TARGET", "suspected_role": "intermediary", "confidence": "HIGH", "reason": "Verified service provider."}
        timed_out = evaluate_triage(valid_drop, timed_out=True)
        self.assertEqual(timed_out["decision"], "PASS_TO_DEEP_AUDIT")
        self.assertTrue(timed_out["override_applied"])

    def test_signal_ttl_is_sixty_days_and_permanent_entities_remain(self) -> None:
        ledger = EntityLedger()
        ledger.add_entity("entity-1", {"name": "Albion Optics Limited"})
        ledger.add_signal("entity-1", "active_hiring", "2025-12-31")
        ledger.add_signal("entity-1", "filing", "2026-01-31")
        ledger.add_signal("entity-1", "trade_show", "2026-01-01")
        marked = ledger.mark_stale_signals_over_60d("2026-03-02")
        self.assertEqual(marked, 1)
        fresh = ledger.fresh_signals("entity-1", "2026-03-02")
        self.assertEqual([item["signal_type"] for item in fresh], ["filing", "trade_show"])
        self.assertEqual(ledger.entities["entity-1"]["name"], "Albion Optics Limited")

    def test_crm_refresh_strips_automated_human_columns_and_lock_is_immutable(self) -> None:
        ledger = EntityLedger()
        initial = ledger.upsert_crm_profile("entity-2", {"company_name": "PawSignal Technology Limited", "ae_notes": "automated note"})
        self.assertNotIn("ae_notes", initial)
        ledger.apply_human_correction("entity-2", {"ae_status": "qualified", "contact_priority": "high", "next_follow_up_date": "2026-04-01", "ae_notes": "Call after the trade show."})
        refreshed = ledger.upsert_crm_profile("entity-2", {"company_name": "PawSignal Technology Limited", "ae_status": "new", "contact_priority": "low", "ae_notes": "overwrite attempt", "routing_score": 0.9})
        self.assertTrue(refreshed["human_locked"])
        self.assertEqual(refreshed["ae_status"], "qualified")
        self.assertEqual(refreshed["contact_priority"], "high")
        self.assertEqual(refreshed["ae_notes"], "Call after the trade show.")
        self.assertEqual(refreshed["routing_score"], 0.9)
        self.assertFalse(ledger.apply_automated_routing("entity-2", {"ae_status": "discarded", "routing_score": 0.1}))
        self.assertEqual(ledger.crm_profiles["entity-2"]["ae_status"], "qualified")

    def test_cleanup_cannot_delete_permanent_entity_or_group_rows(self) -> None:
        ledger = EntityLedger()
        for table in ("entities", "groups", "exhibitions"):
            with self.subTest(table=table):
                with self.assertRaises(ValueError):
                    ledger.safe_cleanup(table, "record-1")


if __name__ == "__main__":
    unittest.main()
