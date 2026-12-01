"""Single-entity multi-turn environment with redacted observations and tool traces."""

import json
from pathlib import Path
from typing import Any

from .pii_guard import shred_pii
from .resources import resolve_resource
from .tools import MockToolBackend, TOOL_SPECS


BENCHMARK_PATH = resolve_resource(Path("data") / "uk_eu_benchmark_16.json")
COMPLIANCE_PATH = resolve_resource(Path("guardrails") / "compliance_policies.json")
TOOL_NAMES = {item["name"] for item in TOOL_SPECS}


def load_benchmark(path: str | Path = BENCHMARK_PATH) -> list[dict[str, Any]]:
    """Read benchmark episodes from the checked-in JSON file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        episodes = json.load(handle)
    return episodes


class ObservedEvidenceStore:
    """Keep returned values verbatim after the environment's required redaction."""

    def __init__(self) -> None:
        self.values: list[str] = []

    def record(self, value: Any) -> None:
        if isinstance(value, str):
            self.values.append(value)
        elif isinstance(value, dict):
            for item in value.values():
                self.record(item)
        elif isinstance(value, list):
            for item in value:
                self.record(item)

    def contains(self, value: str) -> bool:
        needle = value.casefold()
        return any(needle in observed.casefold() for observed in self.values)

    def as_text(self) -> str:
        return "\n".join(self.values)


class VerifiableEntityEnv:
    """A resettable episode with six actions and at most two explicit Hop-2 calls."""

    def __init__(self, benchmark_path: str | Path = BENCHMARK_PATH, max_steps: int = 6, max_hop2_queries: int = 2, compliance_policies_path: str | Path = COMPLIANCE_PATH) -> None:
        if max_steps < 1 or max_hop2_queries < 0:
            raise ValueError("Environment budgets must be non-negative and max_steps must be positive")
        self.episodes = {episode["task_id"]: episode for episode in load_benchmark(benchmark_path)}
        self.max_steps = max_steps
        self.max_hop2_queries = max_hop2_queries
        with Path(compliance_policies_path).open("r", encoding="utf-8") as handle:
            self.compliance_policies = json.load(handle)
        self.backend = MockToolBackend()
        self.task: dict[str, Any] | None = None
        self.evidence = ObservedEvidenceStore()
        self.step_count = 0
        self.tool_call_count = 0
        self.hop2_query_count = 0
        self.duplicate_calls = 0
        self.step_shaping_total = 0.0
        self.pii_redacted_count = 0
        self.seen_calls: set[str] = set()
        self.trace: list[dict[str, Any]] = []
        self.done = False
        self.verdict: dict[str, Any] | None = None

    def reset(self, task_id: str) -> dict[str, Any]:
        if task_id not in self.episodes:
            raise KeyError("Unknown task_id: " + task_id)
        self.task = self.episodes[task_id]
        self.evidence = ObservedEvidenceStore()
        self.step_count = 0
        self.tool_call_count = 0
        self.hop2_query_count = 0
        self.duplicate_calls = 0
        self.step_shaping_total = 0.0
        self.seen_calls = set()
        self.trace = []
        self.done = False
        self.verdict = None
        incoming = {"prompt": self.task["prompt"], "input_fragment": self.task["input_fragment"], "pii_fixture": self.task.get("pii_fixture", "")}
        safe_incoming, redacted = shred_pii(incoming)
        self.pii_redacted_count = redacted
        return {
            "task_id": task_id,
            "input_type": self.task["input_type"],
            "input_fragment": safe_incoming["input_fragment"],
            "prompt": safe_incoming["prompt"],
            "pii_redacted_count": redacted,
            "available_tools": TOOL_SPECS,
        }

    def step(self, action: dict[str, Any]) -> dict[str, Any]:
        if self.task is None:
            raise RuntimeError("Call reset(task_id) before step(action)")
        if self.done:
            raise RuntimeError("Episode is already complete")
        if self.step_count >= self.max_steps:
            self.done = True
            self.trace.append({"event": "budget_exhausted", "step": self.step_count})
            return {"observation": {"error": "maximum step budget exhausted"}, "reward": -1.0, "done": True, "info": {"total_reward": -1.0, "trace": self.trace}}
        self.step_count += 1
        if not isinstance(action, dict):
            return self._apply_step_budget({"observation": {"error": "action must be an object"}, "reward": 0.0, "done": False, "info": {}})
        action_type = action.get("type")
        if action_type == "tool_call":
            return self._apply_step_budget(self._tool_step(action))
        if action_type == "submit_verdict":
            return self._submit_step(action.get("verdict"))
        return self._apply_step_budget({"observation": {"error": "unsupported action type"}, "reward": 0.0, "done": False, "info": {}})

    def _apply_step_budget(self, result: dict[str, Any]) -> dict[str, Any]:
        if self.step_count >= self.max_steps and not result["done"]:
            self.done = True
            self.trace.append({"event": "budget_exhausted", "step": self.step_count})
            result["reward"] = -1.0
            result["done"] = True
            result["info"]["total_reward"] = -1.0
            result["info"]["trace"] = list(self.trace)
        return result

    def _tool_step(self, action: dict[str, Any]) -> dict[str, Any]:
        tool = action.get("tool")
        args = action.get("args", {})
        if tool not in TOOL_NAMES or not isinstance(args, dict):
            return {"observation": {"error": "invalid tool call"}, "reward": 0.0, "done": False, "info": {}}
        call_key = json.dumps({"tool": tool, "args": args}, sort_keys=True, separators=(",", ":"))
        duplicate = call_key in self.seen_calls
        self.seen_calls.add(call_key)
        if duplicate:
            self.duplicate_calls += 1
            self.step_shaping_total -= 0.03
        if args.get("hop2"):
            if self.hop2_query_count >= self.max_hop2_queries:
                response = {"error": "Hop-2 query budget exhausted"}
            else:
                self.hop2_query_count += 1
                response = self.backend.execute(self.task, tool, args)
        else:
            response = self.backend.execute(self.task, tool, args)
        safe_response, redacted = shred_pii(response)
        self.pii_redacted_count += redacted
        self.evidence.record(safe_response)
        self.tool_call_count += 1
        safe_args, _ = shred_pii(args)
        self.trace.append({"event": "tool_call", "step": self.step_count, "tool": tool, "args": safe_args, "duplicate_call": duplicate, "pii_redacted_count": redacted})
        return {
            "observation": {"tool": tool, "result": safe_response},
            "reward": 0.0,
            "done": False,
            "info": {"duplicate_call": duplicate, "step_shaping_penalty": -0.03 if duplicate else 0.0, "pii_redacted_count": redacted},
        }

    def _submit_step(self, verdict: Any) -> dict[str, Any]:
        if not isinstance(verdict, dict):
            self.done = True
            self.trace.append({"event": "invalid_verdict_type", "step": self.step_count})
            return {"observation": {"error": "verdict must be an object"}, "reward": -1.0, "done": True, "info": {"total_reward": -1.0}}
        from .verifier import score_episode

        self.verdict = verdict
        result = score_episode(self.task, verdict, self.evidence, self.duplicate_calls, self.tool_call_count)
        self.done = True
        self.trace.append({"event": "submit_verdict", "step": self.step_count, "total_reward": result["total_reward"]})
        result["trace"] = list(self.trace)
        result["pii_redacted_count"] = self.pii_redacted_count
        return {"observation": {"submitted": True}, "reward": result["total_reward"], "done": True, "info": result}
