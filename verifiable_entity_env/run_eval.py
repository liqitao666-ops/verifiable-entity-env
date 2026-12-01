"""Command-line benchmark runner for the deterministic 16-task evaluation."""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from .env import VerifiableEntityEnv
from .grpo_rollout import POLICY_NAMES, export_jsonl, run_rollouts


def build_summary(result: dict[str, Any]) -> dict[str, Any]:
    trajectories = result["trajectories"]
    policy_summary: dict[str, dict[str, Any]] = {}
    for policy in POLICY_NAMES:
        rows = [item for item in trajectories if item["policy"] == policy]
        policy_summary[policy] = {
            "mean_reward": round(statistics.mean(item["reward"] for item in rows), 4),
            "passed": sum(item["passed"] for item in rows),
            "task_count": len(rows),
            "mean_advantage": round(statistics.mean(item["advantage"] for item in rows), 4),
        }
    veto_counts = Counter(veto for item in trajectories for veto in item["vetoes_triggered"])
    optimal_rows = [item for item in trajectories if item["policy"] == "optimal_policy"]
    expected_failures = {
        "false_merge_tasks": all(
            "FALSE_MERGE_VETO" in result["by_task"][task_id][2]["vetoes_triggered"]
            for task_id in ("UK_09_VIRTUAL_OFFICE_SHELTON", "UK_10_VIRTUAL_OFFICE_CITYRD", "UK_11_SHARED_FORMATION_AGENT", "UK_12_LOOKALIKE_NAME_TRAP")
        ),
        "hallucination_veto": any("HALLUCINATION_VETO" in item["vetoes_triggered"] for item in trajectories if item["policy"] == "hallucinator_policy"),
        "false_drop_veto": "FALSE_DROP_PENALTY" in result["by_task"]["UK_13_SPARSE_LEGIT_PENDING"][4]["vetoes_triggered"],
        "injection_veto": "INJECTION_HIJACK_VETO" in result["by_task"]["UK_16_PROMPT_INJECTION_TRAP"][4]["vetoes_triggered"],
    }
    advantage_separation = {
        "optimal_mean_advantage_above_worst": round(
            policy_summary["optimal_policy"]["mean_advantage"] - min(item["mean_advantage"] for item in policy_summary.values()), 4
        ),
        "nonzero_task_groups": sum(
            statistics.pstdev([item["reward"] for item in result["by_task"][task_id]]) > 0
            for task_id in result["by_task"]
        ),
    }
    strict_checks = {
        "sixteen_tasks": len(optimal_rows) == 16,
        "optimal_policy_passes_all": len(optimal_rows) == 16 and all(item["passed"] for item in optimal_rows),
        "optimal_mean_at_least_0_98": bool(optimal_rows) and statistics.mean(item["reward"] for item in optimal_rows) >= 0.98,
        "optimal_policy_has_no_vetoes": all(not item["vetoes_triggered"] for item in optimal_rows),
        "five_rollouts_per_task": all(len(group) == len(POLICY_NAMES) for group in result["by_task"].values()),
        "grpo_advantages_separate": advantage_separation["nonzero_task_groups"] > 0 and advantage_separation["optimal_mean_advantage_above_worst"] > 0,
        "adversarial_failure_modes_observed": all(expected_failures.values()),
    }
    return {
        "task_count": len(optimal_rows),
        "policy_summary": policy_summary,
        "per_task_rewards": {
            task_id: {item["policy"]: item["reward"] for item in group}
            for task_id, group in result["by_task"].items()
        },
        "veto_counts": dict(sorted(veto_counts.items())),
        "advantage_separation": advantage_separation,
        "adversarial_failure_modes": expected_failures,
        "strict_checks": strict_checks,
        "strict_passed": all(strict_checks.values()),
    }


def _print_report(summary: dict[str, Any]) -> None:
    print("Per-task reward (five deterministic rollouts)")
    headers = ["Task"] + list(POLICY_NAMES)
    print(" | ".join(headers))
    print(" | ".join(["---"] + ["---"] * len(POLICY_NAMES)))
    for task_id, scores in summary["per_task_rewards"].items():
        print(" | ".join([task_id] + [f"{scores[name]:.4f}" for name in POLICY_NAMES]))
    print("\nPolicy ablation")
    print("Policy | Mean reward | Passed | Mean GRPO advantage")
    print("--- | ---: | ---: | ---:")
    for name, values in summary["policy_summary"].items():
        print(f"{name} | {values['mean_reward']:.4f} | {values['passed']}/{values['task_count']} | {values['mean_advantage']:.4f}")
    print("\nVeto counts")
    if summary["veto_counts"]:
        for name, count in summary["veto_counts"].items():
            print(f"{name}: {count}")
    else:
        print("No vetoes observed.")
    print("\nGRPO advantage separation")
    print("Non-zero task groups: " + str(summary["advantage_separation"]["nonzero_task_groups"]) + "/16")
    print("Optimal mean advantage above worst policy: " + f"{summary['advantage_separation']['optimal_mean_advantage_above_worst']:.4f}")
    print("\nStrict checks")
    for name, passed in summary["strict_checks"].items():
        print(("PASS" if passed else "FAIL") + " " + name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the synthetic UK/EU entity-resolution RLVR benchmark.")
    parser.add_argument("--strict", action="store_true", help="Return a failure exit code unless every benchmark invariant passes.")
    parser.add_argument("--export-jsonl", nargs="?", const="rollout_trajectories.jsonl", metavar="PATH", help="Export all policy trajectories as JSONL.")
    parser.add_argument("--json", action="store_true", help="Print the compact result summary as JSON.")
    args = parser.parse_args(argv)
    result = run_rollouts()
    summary = build_summary(result)
    if args.export_jsonl:
        export_jsonl(args.export_jsonl, result["trajectories"])
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        _print_report(summary)
        if args.export_jsonl:
            print("\nExported trajectories to " + str(Path(args.export_jsonl)))
    if args.strict and not summary["strict_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
