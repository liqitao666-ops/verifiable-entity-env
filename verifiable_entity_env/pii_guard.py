"""In-memory redaction for personal data likely to appear in UK evidence."""

import re
from typing import Any


REDACTED = "[REDACTED_PII]"
_PATTERNS = (
    re.compile(r"(?<![A-Z0-9])(?:\+44[\s-]?7\d{3}|07\d{3})(?:[\s-]?\d{3}){2}(?!\d)", re.IGNORECASE),
    re.compile(r"\b(?!BG|GB|KN|NK|NT|TN|ZZ)[A-CEGHJ-PR-TW-Z][A-CEGHJ-NPR-TW-Z][\s-]?\d{2}[\s-]?\d{2}[\s-]?\d{2}[\s-]?[A-D]\b", re.IGNORECASE),
    re.compile(r"\b[A-Z0-9._%+-]+@(gmail\.com|outlook\.com|hotmail\.co\.uk|yahoo\.co\.uk|icloud\.com)\b", re.IGNORECASE),
)


def redact_text(value: str) -> tuple[str, int]:
    """Redact UK mobiles, National Insurance numbers, and personal webmail."""
    count = 0
    result = value
    for pattern in _PATTERNS:
        result, found = pattern.subn(REDACTED, result)
        count += found
    return result, count


def shred_pii(value: Any) -> tuple[Any, int]:
    """Return a recursively redacted copy and the number of removed values."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, list):
        output = []
        count = 0
        for item in value:
            safe_item, item_count = shred_pii(item)
            output.append(safe_item)
            count += item_count
        return output, count
    if isinstance(value, dict):
        output = {}
        count = 0
        for key, item in value.items():
            safe_item, item_count = shred_pii(item)
            output[key] = safe_item
            count += item_count
        return output, count
    return value, 0
