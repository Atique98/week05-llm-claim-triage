"""Unit tests for Week 5 Structured LLM Claim Triage Application."""

import tempfile
import unittest
from pathlib import Path

from app.llm_client import LLMClient, rule_classifier
from app.loop import run_triage_loop
from app.schemas import parse_and_validate, validate_input


class FlakyClient(LLMClient):
    """Returns invalid JSON on attempt 1, then valid JSON on attempt 2."""

    def __init__(self) -> None:
        super().__init__(use_ollama=False)
        self.calls = 0

    def generate(self, prompt: str, mode: str = "structured", claim_text: str = "") -> str:
        self.calls += 1
        if self.calls == 1:
            return "not valid json"
        return super().generate(prompt, mode=mode, claim_text=claim_text)


class AlwaysBadClient(LLMClient):
    def generate(self, prompt: str, mode: str = "structured", claim_text: str = "") -> str:
        return '{"claim_type": "invalid_cat"}'


class TestClaimTriage(unittest.TestCase):
    def test_input_validation_rejects_empty(self) -> None:
        with self.assertRaises(ValueError):
            validate_input("   ")

    def test_rule_classifier(self) -> None:
        self.assertEqual(rule_classifier("A delivery van struck my parked car."), "vehicle")
        self.assertEqual(rule_classifier("Water from a burst pipe damaged my kitchen."), "property")

    def test_semantic_validation_blocks_approval(self) -> None:
        bad = (
            '{"claim_type":"vehicle","priority":"high","summary":"Your claim is approved for payout.",'
            '"missing_information":[],"needs_human_review":false,"rationale":"Approved"}'
        )
        res, errors = parse_and_validate(bad)
        self.assertIsNone(res)
        self.assertTrue(any("Semantic violation" in e for e in errors))

    def test_bounded_retry_recovers(self) -> None:
        client = FlakyClient()
        with tempfile.TemporaryDirectory() as d:
            out = run_triage_loop(
                "A pipe burst in my kitchen yesterday.",
                client,
                max_attempts=3,
                log_path=Path(d) / "events.jsonl",
            )
            self.assertEqual(out["status"], "SUCCESS")
            self.assertEqual(len(out["attempts"]), 2)
            self.assertEqual(out["result"]["claim_type"], "property")

    def test_bounded_retry_stops_at_limit(self) -> None:
        out = run_triage_loop("A car collision occurred.", AlwaysBadClient(), max_attempts=2)
        self.assertEqual(out["status"], "FAILED")
        self.assertEqual(out["termination_reason"], "MAX_ATTEMPTS_EXCEEDED")
        self.assertEqual(len(out["attempts"]), 2)


if __name__ == "__main__":
    unittest.main()
