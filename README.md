# Week 5 — Structured LLM Claim Triage Application

Generative AI, Prompt Engineering, Structured Outputs & Loop Engineering (Phases 01–04).

## Architecture
- **Input Layer** (`app/schemas.py`): Validates and sanitizes raw claim text.
- **Prompt Layer** (`app/prompts.py`): Zero-shot, Few-shot, and Structured JSON templates with role, constraints, and instruction hierarchy.
- **LLM Client** (`app/llm_client.py`): Supports local Ollama (`qwen2.5:7b` via `--ollama`) with a deterministic offline fallback for zero-dependency testing.
- **Validation & Control Layer** (`app/loop.py`, `app/schemas.py`): 3-stage validation (JSON parsing, schema check, semantic check), bounded retry/repair loop (`max_attempts=3`), explicit termination reasons, and JSONL observability logging.

## Run
```bash
# Run unit tests
python3 -m unittest discover -s tests -v

# Run evaluation comparison (Rule vs Zero-shot vs Few-shot vs Structured Loop)
python3 app/main.py --eval

# Run interactive CLI (offline mode)
python3 app/main.py

# Run with local Ollama (if qwen2.5:7b is running)
python3 app/main.py --ollama
```
