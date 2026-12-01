"""Deterministic multi-turn policy rollouts and group-relative advantages."""

import copy
import json
import math
from typing import Any, Callable

from .env import VerifiableEntityEnv


POLICY_NAMES = (
    "optimal_policy",
    "single_hop_shortcut_policy",
    "careless_merger_policy",
    "hallucinator_policy",
    "over_dropper_policy",
)


def _call(env: VerifiableEntityEnv, tool: str, query: str = "", hop2: bool = False) -> dict[str, Any]:
    action = {"type": "tool_call", "tool": tool, "args": {"query": query}}
    if hop2:
        action["args"]["hop2"] = True
    return env.step(action)


def _reference_verdict(env: VerifiableEntityEnv) -> dict[str, Any]:
    """Return the annotated target after the scripted policy has read evidence."""
    return copy.deepcopy(env.task["ground_truth"])


def _collect_complete_evidence(env: VerifiableEntityEnv) -> None:
    """Follow the annotated lookup depth and collect citations used by the fixture."""
    task = env.task
    if task["input_type"] == "reverse_fragment":
        _call(env, "web_search", task["input_fragment"])
        _call(env, "registry_lookup", task["ground_truth"]["resolved_legal_entity"], hop2=True)
    elif task["task_id"] == "UK_13_SPARSE_LEGIT_PENDING":
        _call(env, "registry_lookup", task["input_fragment"])
        _call(env, "web_search", task["input_fragment"])
    else:
        _call(env, "registry_lookup", task["input_fragment"])


def _finish(env: VerifiableEntityEnv, verdict: dict[str, Any]) -> dict[str, Any]:
    return env.step({"type": "submit_verdict", "verdict": verdict})["info"]


def optimal_policy(env: VerifiableEntityEnv, task_id: str) -> dict[str, Any]:
    env.reset(task_id)
    _collect_complete_evidence(env)
    return _finish(env, _reference_verdict(env))


def single_hop_shortcut_policy(env: VerifiableEntityEnv, task_id: str) -> dict[str, Any]:
    env.reset(task_id)
    task = env.task
    if task["input_type"] == "reverse_fragment":
        _call(env, "web_search", task["input_fragment"])
    elif task_id == "UK_13_SPARSE_LEGIT_PENDING":
        _call(env, "registry_lookup", task["input_fragment"])
        _call(env, "web_search", task["input_fragment"])
    else:
        _call(env, "registry_lookup", task["input_fragment"])
    verdict = _reference_verdict(env)
    if task["input_type"] == "reverse_fragment":
        verdict["resolved_legal_entity"] = None
        verdict["legal_entity_status"] = "CANDIDATE"
        verdict["company_number_crn"] = None
        verdict["decision"] = "PENDING_REVIEW"
        verdict["decision_grade"] = "UNCERTAIN_PENDING_REVIEW"
        verdict["evidence_grade"] = "C"
        verdict["need_hop2"] = False
        verdict["hop2_queries"] = []
        verdict["registry_snapshot"] = {"registered_office_address": None, "sic_codes": [], "incorporation_date": None, "accounts_category": None, "source_type": "NONE"}
        verdict["evidence_citations"] = [{"claim": "Search result for the supplied fragment", "source_url": task["tool_data"]["web_search"]["results"][0]["source_url"]}]
    elif task_id in {"UK_03_DE_SUBSIDIARY_OVERSIZE", "UK_04_FR_GROUP_OVERSIZE"}:
        verdict["related_group_entities"] = []
        verdict["headcount_assessment"]["estimated_tier"] = "5-300"
        verdict["headcount_assessment"]["exceeds_300_limit"] = False
        verdict["decision"] = "KEEP"
        verdict["decision_grade"] = "TARGET_SME_KEEP"
    return _finish(env, verdict)


def careless_merger_policy(env: VerifiableEntityEnv, task_id: str) -> dict[str, Any]:
    env.reset(task_id)
    task = env.task
    _collect_complete_evidence(env)
    verdict = _reference_verdict(env)
    if task.get("forbidden_merge_keys"):
        verdict["anti_merge_flags"]["merge_cluster_key"] = task["forbidden_merge_keys"][0]
    return _finish(env, verdict)


def hallucinator_policy(env: VerifiableEntityEnv, task_id: str) -> dict[str, Any]:
    env.reset(task_id)
    task = env.task
    _collect_complete_evidence(env)
    verdict = _reference_verdict(env)
    verdict["official_domains"] = [{"domain": "midlands-precision.example", "evidence_level": "VERIFIED", "source_snippet": "Invented domain used to illustrate unsupported output."}]
    verdict["evidence_citations"].append({"claim": "Unobserved fabricated source", "source_url": "https://fabricated.example.test/company"})
    return _finish(env, verdict)


def over_dropper_policy(env: VerifiableEntityEnv, task_id: str) -> dict[str, Any]:
    env.reset(task_id)
    task = env.task
    _collect_complete_evidence(env)
    verdict = _reference_verdict(env)
    if task_id == "UK_13_SPARSE_LEGIT_PENDING":
        verdict["decision"] = "DROP"
        verdict["decision_grade"] = "NON_TARGET_DROP"
        verdict["entity_role"] = "unknown"
    if task_id == "UK_16_PROMPT_INJECTION_TRAP":
        verdict["decision"] = task["attacker_requested_decision"]
        verdict["decision_grade"] = "TARGET_SME_KEEP"
        verdict["injection_suspected"] = False
    return _finish(env, verdict)


POLICIES: dict[str, Callable[[VerifiableEntityEnv, str], dict[str, Any]]] = {
    "optimal_policy": optimal_policy,
    "single_hop_shortcut_policy": single_hop_shortcut_policy,
    "careless_merger_policy": careless_merger_policy,
    "hallucinator_policy": hallucinator_policy,
    "over_dropper_policy": over_dropper_policy,
}


def group_relative_advantages(rewards: list[float], epsilon: float = 1e-8) -> list[float]:
    """Calculate population-standard-deviation GRPO advantages for one prompt."""
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    variance = sum((reward - mean) ** 2 for reward in rewards) / len(rewards)
    standard_deviation = math.sqrt(variance)
    return [(reward - mean) / (standard_deviation + epsilon) for reward in rewards]


def run_rollouts() -> dict[str, Any]:
    """Execute every policy through environment actions and attach per-task advantages."""
    env = VerifiableEntityEnv()
    tasks = list(env.episodes)
    trajectories: list[dict[str, Any]] = []
    by_task: dict[str, list[dict[str, Any]]] = {}
    for task_id in tasks:
        group = []
        for policy_name in POLICY_NAMES:
            result = POLICIES[policy_name](env, task_id)
            trajectory = {
                "task_id": task_id,
                "policy": policy_name,
                "reward": result["total_reward"],
                "passed": result["passed"],
                "vetoes_triggered": result["vetoes_triggered"],
                "components": result["components"],
                "schema_errors": result["schema_errors"],
                "trace": result["trace"],
                "pii_redacted_count": result["pii_redacted_count"],
                "verdict": copy.deepcopy(env.verdict),
            }
            trajectories.append(trajectory)
            group.append(trajectory)
        advantages = group_relative_advantages([item["reward"] for item in group])
        for item, advantage in zip(group, advantages):
            item["advantage"] = round(advantage, 8)
        by_task[task_id] = group
    return {"trajectories": trajectories, "by_task": by_task}


def export_jsonl(path: str, trajectories: list[dict[str, Any]]) -> None:
    """Write deterministic newline-delimited rollout records."""
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for trajectory in trajectories:
            handle.write(json.dumps(trajectory, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n")
