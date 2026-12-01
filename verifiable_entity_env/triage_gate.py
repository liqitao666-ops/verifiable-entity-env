"""Conservative fail-open triage for early entity filtering."""

from typing import Any

from .contracts import load_schema, validate


def evaluate_triage(raw_verdict: Any, timed_out: bool = False) -> dict[str, Any]:
    """Drop only a schema-valid, high-confidence explicit non-target verdict."""
    errors = validate(raw_verdict, load_schema("triage_verdict.schema.json"))
    valid = not errors
    safe_default = {
        "decision": "PASS_TO_DEEP_AUDIT",
        "suspected_role": "unknown",
        "confidence": "LOW",
        "reason": "Invalid or incomplete triage verdict; retain the entity for audit.",
    }
    verdict = dict(raw_verdict) if valid else safe_default
    may_drop = valid and not timed_out and verdict["decision"] == "DROP_NON_TARGET" and verdict["confidence"] == "HIGH"
    if may_drop:
        return {**verdict, "override_applied": False, "schema_errors": []}
    override_applied = verdict["decision"] != "PASS_TO_DEEP_AUDIT" or not valid or timed_out
    reason = verdict["reason"]
    if timed_out:
        reason = "Triage timed out; routed to deep audit."
    elif not valid:
        reason = "Invalid triage schema; routed to deep audit."
    elif verdict["decision"] == "DROP_NON_TARGET":
        reason = "Drop confidence was not HIGH; routed to deep audit."
    return {
        **verdict,
        "decision": "PASS_TO_DEEP_AUDIT",
        "reason": reason[:240],
        "override_applied": override_applied,
        "schema_errors": errors,
    }
