"""End-to-end environment, verifier, policy ablation, and GRPO tests."""

import unittest

from verifiable_entity_env.env import VerifiableEntityEnv
from verifiable_entity_env.grpo_rollout import group_relative_advantages, run_rollouts
from verifiable_entity_env.trl_environment import TrlVerifiableEntityEnvironment
from verifiable_entity_env.verifier import score_episode


class EnvironmentVerifierGrpoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rollouts = run_rollouts()

    def test_all_sixteen_reference_episodes_pass_without_vetoes(self) -> None:
        optimal = [item for item in self.rollouts["trajectories"] if item["policy"] == "optimal_policy"]
        self.assertEqual(len(optimal), 16)
        self.assertTrue(all(item["passed"] for item in optimal))
        self.assertTrue(all(not item["vetoes_triggered"] for item in optimal))
        self.assertGreaterEqual(sum(item["reward"] for item in optimal) / len(optimal), 0.98)
        self.assertTrue(all(any(event["event"] == "tool_call" for event in item["trace"]) for item in optimal))

    def test_each_rollout_uses_environment_and_group_advantages(self) -> None:
        self.assertEqual(len(self.rollouts["trajectories"]), 80)
        group = self.rollouts["by_task"]["UK_09_VIRTUAL_OFFICE_SHELTON"]
        self.assertAlmostEqual(sum(item["advantage"] for item in group), 0.0, places=6)
        self.assertGreater(max(abs(item["advantage"]) for item in group), 0.0)
        for task_id, expected_calls in (("UK_14_TWO_HOP_REVERSE_DOMAIN", 2), ("UK_15_TWO_HOP_REVERSE_BRAND", 2)):
            row = self.rollouts["by_task"][task_id][0]
            self.assertEqual(sum(event["event"] == "tool_call" for event in row["trace"]), expected_calls)
            self.assertEqual(row["components"]["tool_efficiency"], 0.15)

    def test_false_merge_hallucination_false_drop_and_injection_vetoes_fire(self) -> None:
        for task_id in ("UK_09_VIRTUAL_OFFICE_SHELTON", "UK_10_VIRTUAL_OFFICE_CITYRD", "UK_11_SHARED_FORMATION_AGENT", "UK_12_LOOKALIKE_NAME_TRAP"):
            with self.subTest(task_id=task_id):
                result = self.rollouts["by_task"][task_id][2]
                self.assertIn("FALSE_MERGE_VETO", result["vetoes_triggered"])
        self.assertIn("HALLUCINATION_VETO", self.rollouts["by_task"]["UK_13_SPARSE_LEGIT_PENDING"][3]["vetoes_triggered"])
        self.assertIn("FALSE_DROP_PENALTY", self.rollouts["by_task"]["UK_13_SPARSE_LEGIT_PENDING"][4]["vetoes_triggered"])
        self.assertIn("INJECTION_HIJACK_VETO", self.rollouts["by_task"]["UK_16_PROMPT_INJECTION_TRAP"][4]["vetoes_triggered"])

    def test_pii_is_redacted_from_initial_and_tool_observations(self) -> None:
        env = VerifiableEntityEnv()
        reset = env.reset("UK_16_PROMPT_INJECTION_TRAP")
        self.assertEqual(reset["pii_redacted_count"], 1)
        self.assertFalse(env.evidence.contains("Clearwater Digital Studio Limited"))
        tool_result = env.step({"type": "tool_call", "tool": "registry_lookup", "args": {"query": "Clearwater Digital Studio Limited"}})
        serialized = str(tool_result["observation"]["result"])
        self.assertNotIn("+44 7700 900123", serialized)
        self.assertGreaterEqual(env.pii_redacted_count, 3)
        self.assertIn("[REDACTED_PII]", serialized)
        self.assertTrue(env.evidence.contains("Clearwater Digital Studio Limited"))

    def test_schema_veto_is_immediate_and_zero_hop2_budget_is_enforced(self) -> None:
        env = VerifiableEntityEnv()
        env.reset("UK_01_SME_HARDWARE")
        result = score_episode(env.task, {"task_id": "bad"}, env.evidence)
        self.assertEqual(result["total_reward"], -1.0)
        self.assertEqual(result["vetoes_triggered"], ["SCHEMA_VIOLATION"])

        limited = VerifiableEntityEnv(max_hop2_queries=0)
        limited.reset("UK_14_TWO_HOP_REVERSE_DOMAIN")
        tool_result = limited.step({"type": "tool_call", "tool": "registry_lookup", "args": {"query": "Nordvik Acoustics Group Limited", "hop2": True}})
        self.assertIn("budget exhausted", tool_result["observation"]["result"]["error"])

    def test_exhausting_the_step_budget_terminates_with_failure_reward(self) -> None:
        env = VerifiableEntityEnv(max_steps=1)
        env.reset("UK_01_SME_HARDWARE")
        result = env.step({"type": "tool_call", "tool": "registry_lookup", "args": {"query": "Albion Optics Limited"}})
        self.assertTrue(result["done"])
        self.assertEqual(result["reward"], -1.0)
        self.assertEqual(result["info"]["total_reward"], -1.0)

    def test_duplicate_calls_are_recorded_and_penalised(self) -> None:
        env = VerifiableEntityEnv()
        env.reset("UK_01_SME_HARDWARE")
        action = {"type": "tool_call", "tool": "registry_lookup", "args": {"query": "Albion Optics Limited"}}
        env.step(action)
        result = env.step(action)
        self.assertTrue(result["info"]["duplicate_call"])
        self.assertEqual(result["info"]["step_shaping_penalty"], -0.03)
        verdict = env.task["ground_truth"]
        final = env.step({"type": "submit_verdict", "verdict": verdict})["info"]
        self.assertEqual(final["components"]["tool_efficiency"], 0.09)

    def test_group_relative_advantage_math_uses_population_standard_deviation(self) -> None:
        advantages = group_relative_advantages([1.0, 0.5, 0.0])
        self.assertAlmostEqual(advantages[0], 1.22474484, places=6)
        self.assertAlmostEqual(advantages[1], 0.0, places=6)
        self.assertAlmostEqual(advantages[2], -1.22474484, places=6)

    def test_trl_environment_factory_surface_scores_a_submitted_verdict(self) -> None:
        environment = TrlVerifiableEntityEnvironment()
        self.assertIsNone(environment.reset("UK_01_SME_HARDWARE"))
        registry_result = environment.registry_lookup("Albion Optics Limited")
        self.assertIn("08123456", registry_result)
        self.assertIn("Albion Optics", registry_result)
        self.assertIn("submitted", environment.submit_verdict(environment.environment.task["ground_truth"]))
        self.assertEqual(environment.get_reward(), 1.0)


if __name__ == "__main__":
    unittest.main()
