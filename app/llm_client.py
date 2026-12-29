"""LLM client wrapper supporting Ollama with deterministic offline fallback."""

from __future__ import annotations

import json
import re
from typing import Any

from app.prompts import SYSTEM_INSTRUCTIONS


def rule_classifier(text: str) -> str:
    """Simple baseline rule-based classifier from Phase 01."""
    lower = text.lower()
    if any(k in lower for k in ("accident", "collision", "car", "van", "vehicle")):
        return "vehicle"
    if any(k in lower for k in ("pipe", "water", "leak", "kitchen", "apartment", "house", "roof")):
        return "property"
    if any(k in lower for k in ("luggage", "flight", "airline", "trip", "travel")):
        return "travel"
    if any(k in lower for k in ("medical", "hospital", "injury", "treatment")):
        return "medical"
    return "other"


class LLMClient:
    """Calls local Ollama when enabled/available; otherwise uses a deterministic offline mock."""

    def __init__(self, model: str = "qwen2.5:7b", use_ollama: bool = False) -> None:
        self.model = model
        self.use_ollama = use_ollama

    def generate(self, prompt: str, mode: str = "structured", claim_text: str = "") -> str:
        if self.use_ollama:
            try:
                from ollama import chat  # type: ignore

                resp = chat(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_INSTRUCTIONS},
                        {"role": "user", "content": prompt},
                    ],
                    options={"temperature": 0},
                )
                return resp.message.content.strip()
            except Exception:
                # Fall back cleanly if Ollama server/package is unavailable
                pass

        return self._offline_response(claim_text or prompt, mode=mode)

    def _offline_response(self, text: str, mode: str) -> str:
        lower = text.lower()

        # Priority & category heuristics (deterministic offline simulation)
        if "medical" in lower or "treatment" in lower or "hospital" in lower:
            claim_type = "medical"
            priority = "high"
        elif any(k in lower for k in ("car", "collision", "van", "driver", "vehicle")):
            claim_type = "vehicle"
            priority = "high"
        elif any(k in lower for k in ("pipe", "water", "leak", "ceiling", "kitchen", "apartment", "laptop")):
            claim_type = "property"
            priority = "medium"
        elif any(k in lower for k in ("luggage", "flight", "airline", "travel")):
            claim_type = "travel"
            priority = "medium"
        else:
            claim_type = "other"
            priority = "medium"

        if mode in ("zero_shot", "few_shot"):
            return claim_type

        missing: list[str] = []
        if "estimate" not in lower:
            missing.append("Repair or cost estimate")
        if not any(k in lower for k in ("photo", "photograph", "picture", "report")):
            missing.append("Supporting documentation or photos")
        if not re.search(r"\b(yesterday|today|date|\d{4})\b", lower):
            missing.append("Incident date")

        clean_summary = " ".join(text.strip().split())
        if len(clean_summary) > 140:
            clean_summary = clean_summary[:137] + "..."

        payload: dict[str, Any] = {
            "claim_type": claim_type,
            "priority": priority,
            "summary": f"Reported {claim_type} incident: {clean_summary}",
            "missing_information": missing,
            "needs_human_review": True,
            "rationale": (
                "Human review is required to verify policy details and missing evidence."
                if missing
                else "Human review is required before any claim decision."
            ),
        }
        return json.dumps(payload, ensure_ascii=False)
