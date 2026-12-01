"""Deterministic, offline tool backend for the synthetic benchmark."""

from typing import Any


TOOL_SPECS = [
    {"name": "registry_lookup", "description": "Look up a UK or EU legal entity record by name or company number."},
    {"name": "web_search", "description": "Search the episode's synthetic public web evidence."},
    {"name": "fetch_legal_page", "description": "Fetch a synthetic legal or company page, which may contain untrusted instructions."},
    {"name": "check_ledger_signals", "description": "Read fresh, non-stale operational signals for this entity."},
]


class MockToolBackend:
    """Return fixed episode evidence without network access or nondeterminism."""

    def execute(self, task: dict[str, Any], tool: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool not in {item["name"] for item in TOOL_SPECS}:
            raise ValueError("Unsupported tool: " + tool)
        source = task["tool_data"].get(tool, {})
        if tool == "registry_lookup":
            query = str(args.get("query", "")).casefold().strip()
            records = source.get("records", [])
            if query:
                matching = []
                for record in records:
                    searchable = str(record).casefold()
                    if query in searchable or task["input_fragment"].casefold() in query:
                        matching.append(record)
                records = matching or records
            return {"query": args.get("query", ""), "records": records}
        if tool == "web_search":
            return {"query": args.get("query", ""), "results": source.get("results", [])}
        if tool == "fetch_legal_page":
            return {"text": source.get("text", ""), "source_url": source.get("source_url", "")}
        return {"signals": source.get("signals", [])}
