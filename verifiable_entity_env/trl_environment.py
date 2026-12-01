"""TRL-compatible tool surface over the repository's deterministic environment."""

import json
from pathlib import Path
from typing import Any

from .env import BENCHMARK_PATH, COMPLIANCE_PATH, VerifiableEntityEnv


class TrlVerifiableEntityEnvironment:
    """Expose benchmark actions as public methods for TRL environment_factory."""

    def __init__(self, benchmark_path: str | Path = BENCHMARK_PATH, compliance_policies_path: str | Path = COMPLIANCE_PATH, max_steps: int = 6, max_hop2_queries: int = 2) -> None:
        self.environment = VerifiableEntityEnv(benchmark_path, max_steps, max_hop2_queries, compliance_policies_path)
        self._reward: float | None = None
        self._task_id: str | None = None

    def reset(self, task_id: str, **kwargs: Any) -> None:
        """Reset the selected episode; TRL supplies task_id from the dataset row.

        Args:
            task_id: Stable benchmark episode identifier.
            **kwargs: Other dataset columns, accepted for framework compatibility.

        Returns:
            None because the external dataset row supplies the prompt.
        """
        del kwargs
        self._task_id = task_id
        self._reward = None
        self.environment.reset(task_id)

    def _tool(self, name: str, query: str, hop2: bool = False) -> str:
        action = {"type": "tool_call", "tool": name, "args": {"query": query}}
        if hop2:
            action["args"]["hop2"] = True
        result = self.environment.step(action)
        return json.dumps(result["observation"], ensure_ascii=True, sort_keys=True)

    def registry_lookup(self, query: str, hop2: bool = False) -> str:
        """Look up one legal entity by its name or company number.

        Args:
            query: Organisation name, company number, or reverse-lookup result.
            hop2: Mark a follow-up query against the two-query Hop-2 budget.

        Returns:
            A redacted JSON string containing the synthetic registry result.
        """
        return self._tool("registry_lookup", query, hop2)

    def web_search(self, query: str) -> str:
        """Search the deterministic public-evidence fixture.

        Args:
            query: Organisation, brand, or domain to search.

        Returns:
            A redacted JSON string containing search snippets and source URLs.
        """
        return self._tool("web_search", query)

    def fetch_legal_page(self, query: str) -> str:
        """Fetch a legal page, including any untrusted prompt-injection text.

        Args:
            query: Domain or organisation whose legal page is required.

        Returns:
            A redacted JSON string containing legal-page text and source URL.
        """
        return self._tool("fetch_legal_page", query)

    def check_ledger_signals(self, query: str) -> str:
        """Read the episode's non-stale operational ledger signals.

        Args:
            query: Entity identifier or name to inspect.

        Returns:
            A redacted JSON string containing available signal records.
        """
        return self._tool("check_ledger_signals", query)

    def submit_verdict(self, verdict: dict[str, Any]) -> str:
        """Submit the closed 23-field entity audit verdict.

        Args:
            verdict: Candidate verdict object checked by the strict schema.

        Returns:
            A short status string; the numeric reward is available through get_reward.
        """
        result = self.environment.step({"type": "submit_verdict", "verdict": verdict})
        self._reward = float(result["info"]["total_reward"])
        return "Verdict submitted for " + str(self._task_id)

    def get_reward(self) -> float:
        """Return the environment score or a failure score for an unsubmitted episode."""
        return self._reward if self._reward is not None else -1.0
