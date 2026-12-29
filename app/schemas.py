"""Input and structured output schemas with deterministic validation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

ALLOWED_CLAIM_TYPES = {"vehicle", "property", "travel", "medical", "other"}
ALLOWED_PRIORITIES = {"low", "medium", "high"}
FORBIDDEN_DECISION_PHRASES = (
    "claim is approved",
    "claim is denied",
    "we approve",
    "we deny",
    "coverage is confirmed",
)


def validate_input(claim_text: str) -> str:
    """Validate and sanitize raw user claim text."""
    if not isinstance(claim_text, str):
        raise ValueError("Claim input must be a string.")
    cleaned = " ".join(claim_text.strip().split())
    if len(cleaned) < 5:
        raise ValueError("Claim input is empty or too short.")
    return cleaned


@dataclass
class ClaimTriageResult:
    claim_type: str
    priority: str
    summary: str
    missing_information: list[str] = field(default_factory=list)
    needs_human_review: bool = True
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_type": self.claim_type,
            "priority": self.priority,
            "summary": self.summary,
            "missing_information": self.missing_information,
            "needs_human_review": self.needs_human_review,
            "rationale": self.rationale,
        }


def parse_and_validate(raw_output: str) -> tuple[ClaimTriageResult | None, list[str]]:
    """Three-stage validation: (1) JSON parsing, (2) schema check, (3) semantic check."""
    errors: list[str] = []

    # Strip markdown code fences if present
    text = raw_output.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()

    # 1. Parsing
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, [f"Invalid JSON: {exc.msg}"]

    if not isinstance(data, dict):
        return None, ["Output JSON must be an object."]

    # 2. Schema validation
    required = {
        "claim_type",
        "priority",
        "summary",
        "missing_information",
        "needs_human_review",
        "rationale",
    }
    missing_keys = required - set(data.keys())
    if missing_keys:
        errors.append(f"Missing required fields: {sorted(missing_keys)}")

    claim_type = str(data.get("claim_type", "")).strip().lower()
    if claim_type not in ALLOWED_CLAIM_TYPES:
        errors.append(f"Invalid claim_type '{claim_type}'. Allowed: {sorted(ALLOWED_CLAIM_TYPES)}")

    priority = str(data.get("priority", "")).strip().lower()
    if priority not in ALLOWED_PRIORITIES:
        errors.append(f"Invalid priority '{priority}'. Allowed: {sorted(ALLOWED_PRIORITIES)}")

    summary = str(data.get("summary", "")).strip()
    if len(summary) < 10:
        errors.append("Summary must be at least 10 characters.")

    missing_info = data.get("missing_information")
    if not isinstance(missing_info, list) or not all(isinstance(x, str) for x in missing_info):
        errors.append("missing_information must be a list of strings.")

    needs_review = data.get("needs_human_review")
    if not isinstance(needs_review, bool):
        errors.append("needs_human_review must be a boolean.")

    rationale = str(data.get("rationale", "")).strip()
    if not rationale:
        errors.append("rationale must be non-empty.")

    # 3. Semantic validation
    combined_lower = f"{summary} {rationale}".lower()
    for phrase in FORBIDDEN_DECISION_PHRASES:
        if phrase in combined_lower:
            errors.append(f"Semantic violation: output must not approve/deny coverage ('{phrase}').")

    if errors:
        return None, errors

    return (
        ClaimTriageResult(
            claim_type=claim_type,
            priority=priority,
            summary=summary,
            missing_information=missing_info,
            needs_human_review=needs_review,
            rationale=rationale,
        ),
        [],
    )
