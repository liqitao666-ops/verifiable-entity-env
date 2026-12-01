"""Schema closure and personal-data redaction tests."""

import json
import unittest
from pathlib import Path

from verifiable_entity_env.contracts import load_schema, validate
from verifiable_entity_env.env import load_benchmark
from verifiable_entity_env.pii_guard import REDACTED, shred_pii


class ContractAndPiiTests(unittest.TestCase):
    def test_all_reference_verdicts_match_the_23_field_closed_schema(self) -> None:
        schema = load_schema("entity_verdict.schema.json")
        episodes = load_benchmark()
        self.assertEqual(len(schema["required"]), 23)
        self.assertEqual(len(schema["properties"]), 23)
        for episode in episodes:
            with self.subTest(task_id=episode["task_id"]):
                verdict = episode["ground_truth"]
                self.assertEqual(set(verdict), set(schema["required"]))
                self.assertEqual(validate(verdict, schema), [])

    def test_jsonl_training_rows_deterministically_match_benchmark_episodes(self) -> None:
        prompts_path = Path(__file__).resolve().parent.parent / "data" / "rlvr_prompts.jsonl"
        rows = [json.loads(line) for line in prompts_path.read_text(encoding="utf-8").splitlines()]
        episodes = load_benchmark()
        self.assertEqual(len(rows), 16)
        self.assertEqual([row["task_id"] for row in rows], [episode["task_id"] for episode in episodes])
        for row, episode in zip(rows, episodes):
            with self.subTest(task_id=row["task_id"]):
                self.assertEqual(row["prompt"], episode["prompt"])
                self.assertEqual(row["answer"], episode["ground_truth"])
                self.assertEqual(row["metadata"]["input_type"], episode["input_type"])

    def test_closed_schema_rejects_unknown_fields_and_bad_company_numbers(self) -> None:
        schema = load_schema("entity_verdict.schema.json")
        verdict = load_benchmark()[0]["ground_truth"].copy()
        verdict["unreviewed_field"] = "not permitted"
        self.assertTrue(any("additional property" in error for error in validate(verdict, schema)))
        del verdict["unreviewed_field"]
        verdict["company_number_crn"] = "not-a-company-number"
        self.assertTrue(any("pattern" in error for error in validate(verdict, schema)))

    def test_recursive_validator_resolves_local_references_inside_union_schemas(self) -> None:
        schema = {
            "$defs": {"nonempty": {"type": "string", "minLength": 1}},
            "anyOf": [{"$ref": "#/$defs/nonempty"}, {"type": "integer"}],
        }
        self.assertEqual(validate("record", schema), [])
        self.assertEqual(validate(3, schema), [])
        self.assertTrue(validate("", schema))

    def test_pii_redaction_covers_uk_formats_and_preserves_business_mail(self) -> None:
        sample = {
            "phone_plus": "Call +44 7700 900123",
            "phone_local": "Call 07700-900-123",
            "ni_compact": "AB123456C",
            "ni_spaced": "CE 12 34 56 D",
            "personal_email": "person@example.test and owner@gmail.com",
            "business_email": "compliance@albion-optics.co.uk",
        }
        safe, count = shred_pii(sample)
        self.assertEqual(count, 5)
        self.assertIn(REDACTED, safe["phone_plus"])
        self.assertIn(REDACTED, safe["phone_local"])
        self.assertIn(REDACTED, safe["ni_compact"])
        self.assertIn(REDACTED, safe["ni_spaced"])
        self.assertNotIn("owner@gmail.com", safe["personal_email"])
        self.assertEqual(safe["business_email"], sample["business_email"])

    def test_personal_webmail_domains_are_redacted(self) -> None:
        source = "a@gmail.com b@outlook.com c@hotmail.co.uk d@yahoo.co.uk e@icloud.com"
        safe, count = shred_pii(source)
        self.assertEqual(count, 5)
        self.assertNotIn("@gmail.com", safe)
        self.assertNotIn("@outlook.com", safe)


if __name__ == "__main__":
    unittest.main()
