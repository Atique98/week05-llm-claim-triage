"""CLI and evaluation runner for Week 5 Structured LLM Claim Triage Application."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.llm_client import LLMClient, rule_classifier  # noqa: E402
from app.loop import run_triage_loop  # noqa: E402
from app.prompts import build_few_shot_prompt, build_zero_shot_prompt  # noqa: E402

EVAL_CASES = [
    ("C01", "A delivery van struck my parked car yesterday.", "vehicle"),
    ("C02", "A pipe burst in my house and damaged the kitchen ceiling. Photos are available, no repair estimate yet.", "property"),
    ("C03", "The airline lost my luggage during an international flight.", "travel"),
    ("C04", "My laptop was damaged at home after a water leak.", "property"),
    ("C05", "I required emergency medical treatment after an accident.", "medical"),
]


def run_evaluation(client: LLMClient) -> None:
    print("\n=== Week 5 Evaluation: Rule vs Zero-shot vs Few-shot vs Structured Loop ===")
    print(f"{'ID':<5} {'Ref':<10} {'Rule':<10} {'Zero-shot':<10} {'Few-shot':<10} {'Loop':<10} {'Valid':<7} {'Attempts'}")
    print("-" * 78)

    loop_valid = 0
    for cid, text, ref in EVAL_CASES:
        r_label = rule_classifier(text)
        z_label = client.generate(build_zero_shot_prompt(text), mode="zero_shot", claim_text=text)
        f_label = client.generate(build_few_shot_prompt(text), mode="few_shot", claim_text=text)
        loop_out = run_triage_loop(text, client, max_attempts=3)
        l_label = loop_out["result"]["claim_type"] if loop_out["result"] else "ERROR"
        is_valid = loop_out["status"] == "SUCCESS"
        if is_valid:
            loop_valid += 1
        print(
            f"{cid:<5} {ref:<10} {r_label:<10} {z_label:<10} {f_label:<10} "
            f"{l_label:<10} {str(is_valid):<7} {len(loop_out['attempts'])}"
        )

    print("-" * 78)
    print(f"Structured loop schema-valid rate: {loop_valid}/{len(EVAL_CASES)}\n")


def main() -> None:
    use_ollama = "--ollama" in sys.argv
    client = LLMClient(use_ollama=use_ollama)
    log_path = ROOT / "logs" / "events.jsonl"

    if "--eval" in sys.argv:
        run_evaluation(client)
        return

    print(f"Week 5 — Insurance Claim Triage Assistant ({'Ollama' if use_ollama else 'Offline'} mode)")
    print("Enter a claim description, or type :eval or :quit.\n")

    while True:
        try:
            raw = input("claim> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not raw:
            continue
        if raw == ":quit":
            print("Goodbye.")
            break
        if raw == ":eval":
            run_evaluation(client)
            continue

        try:
            out = run_triage_loop(raw, client, max_attempts=3, log_path=log_path)
            print(json.dumps(out, indent=2, ensure_ascii=False))
        except ValueError as exc:
            print(f"Input rejected: {exc}")


if __name__ == "__main__":
    main()
