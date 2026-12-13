# AGENTS.md

Repository instructions for coding agents working in `Marketing-RSI`.

## Overview & Layout
- `harness_rsi/`: Primary Marketing-RSI v2 codebase — 8-component `HarnessTree`, runtime guardrails, 3-way intent router, Qdrant+BM25 hybrid RAG, Redis+Qdrant 3-tier memory, AAIF `SKILL.md` skills loader (`skills_library/`), Multi-Agent Orchestrator, 4D Judge, evolution engine (`evolution/`), 4-step gate (`gating.py`), holdout A/B verifier (`holdout.py`), and FastAPI Control/Data Plane + MCP server (`backend/`).
- `medicalrsi/`: Preserved baseline medical/marketing contracts, dataset generator, SQLite tools, and grading functions. Keep changes here minimal and non-breaking so `tests/marketing` stays green.
- `tests/harness_rsi/` & `tests/marketing/`: Automated verification suites.
- `configs/`: Runtime YAML configurations (`harness_rsi.yaml`, etc.).
- `docs/architecture/`: Architecture reference and interview design Q&A.

## Non-Negotiable Guardrails
1. **Holdout Isolation**: Never expose `gold-holdout.jsonl` answers to evolution, `TraceFilesystem`, `FailureMiner`, or live serving (`include_holdout_gold=False`). Holdout truth is read exclusively inside `harness_rsi/holdout.py`.
2. **KV-Cache Static Prefix**: Never mutate `HarnessTree.solver_prompt` or `messages[0]` per request with turn-specific memory, skills, or schemas; inject per-turn context through `dynamic_context` (`messages[1]`) or user-turn additions.
3. **AAIF Skills Format**: Domain skills live in `harness_rsi/skills_library/<skill-slug>/SKILL.md` with optional `references/`. Keep `metadata.skill_id` stable for API/test consumers.
4. **Verification Before Completion**:
   - Lint: `ruff check harness_rsi tests/harness_rsi`
   - Tests: `pytest tests/marketing tests/harness_rsi -v`
