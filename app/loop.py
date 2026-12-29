"""Bounded generate-validate-repair loop with JSONL observability."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.llm_client import LLMClient
from app.prompts import build_structured_prompt
from app.schemas import parse_and_validate, validate_input


def log_event(log_path: Path | None, event: dict[str, Any]) -> None:
    if log_path is None:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(event)
    record["timestamp"] = datetime.now(timezone.utc).isoformat()
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_triage_loop(
    claim_text: str,
    client: LLMClient,
    max_attempts: int = 3,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Execute bounded generate -> validate -> repair loop with explicit termination."""
    start = time.perf_counter()
    cleaned = validate_input(claim_text)

    feedback = ""
    attempts: list[dict[str, Any]] = []

    for attempt in range(1, max_attempts + 1):
        prompt = build_structured_prompt(cleaned, repair_feedback=feedback)
        t0 = time.perf_counter()
        raw = client.generate(prompt, mode="structured", claim_text=cleaned)
        call_ms = round((time.perf_counter() - t0) * 1000, 2)

        result, errors = parse_and_validate(raw)
        attempt_info = {
            "attempt": attempt,
            "valid": result is not None,
            "errors": errors,
            "latency_ms": call_ms,
        }
        attempts.append(attempt_info)
        log_event(log_path, {"event": "attempt", **attempt_info})

        if result is not None:
            total_ms = round((time.perf_counter() - start) * 1000, 2)
            log_event(log_path, {"event": "terminated", "reason": "VALID_OUTPUT", "attempts": attempt, "total_ms": total_ms})
            return {
                "status": "SUCCESS",
                "termination_reason": "VALID_OUTPUT",
                "result": result.to_dict(),
                "attempts": attempts,
                "total_ms": total_ms,
            }

        feedback = "; ".join(errors)

    total_ms = round((time.perf_counter() - start) * 1000, 2)
    log_event(log_path, {"event": "terminated", "reason": "MAX_ATTEMPTS_EXCEEDED", "attempts": max_attempts, "total_ms": total_ms})
    return {
        "status": "FAILED",
        "termination_reason": "MAX_ATTEMPTS_EXCEEDED",
        "result": None,
        "attempts": attempts,
        "total_ms": total_ms,
    }
