# Marketing-RSI v2: 8-Component Harness RSI & Production Agent Architecture

## 1. Why Replace LoRA RSI with Harness RSI?

In domain agent systems with deterministic SQL/API tools and strict evidence constraints (like marketing compliance auditing and VOC diagnosis), the dominant failure modes are **not** linguistic fluency gaps that require gradient updates on model weights:

1. **SOP & Tool-Use Drift**: Failing to preserve canonical denominators (`wrong_count`) or collapsing unknown versions into `v1` (`wrong_bucket`).
2. **Unconstrained Reasoning / Over-spending**: Bloated context windows and redundant tool calls increasing token spend and P95 latency.
3. **Lack of Runtime Safety Enforcement**: Even fine-tuned LoRA weights have non-zero hallucination rates and require deterministic pre-final verification.

By replacing weight-tuning LoRA RSI (`peft` / `transformers` / GPU training) with **Harness RSI** (keeping model weights frozen and evolving the 8-component execution harness around the model), the system gains:
- **Zero-GPU Iteration**: Optimizes prompts, skills, tool guidance, declarative guardrails, context compaction policies, experience memory, intent routing, and RAG policies via any model API (OpenAI-compatible `gpt-4.1-mini` / DeepSeek / vLLM, local Ollama, or deterministic replay).
- **Content-Addressed Reproducibility**: Every harness version is an immutable SHA-256 snapshot with human-readable unified diffs (`git`-like component diffs) instead of opaque weight matrices.
- **Instant Canary & Auto-Rollback**: Production traffic routes deterministically across `stable` and `canary` harnesses with a P0-error & failure-rate circuit breaker.

---

## 2. Synthesis of 2026 Open-Source Agent & Harness Engineering Practices

| Open-Source Reference | Core Mechanism Adopted | Implementation in `harness_rsi` |
|---|---|---|
| [`Human-Agent-Society/reef`](https://github.com/Human-Agent-Society/reef) | Control Plane / Data Plane separation, OpenAI `/v1/responses` & `/v1/chat/completions` gateways with Receipt IDs, file-tree export, GEPA Pareto | [`harness_rsi/backend/`](../../harness_rsi/backend/), `POST /v1/responses`, [`GEPAParetoStrategy`](../../harness_rsi/evolution/gepa.py) |
| [`china-qijizhifeng/agentic-harness-engineering`](https://github.com/china-qijizhifeng/agentic-harness-engineering) | AHE 3 observability pillars: file-level components, layered trace digests (`analysis_overview.md`), falsifiable `DecisionManifesto` + next-round flip attribution | [`DecisionManifesto`](../../harness_rsi/models.py), [`TraceFilesystem`](../../harness_rsi/traces.py), [`EvolutionEngine`](../../harness_rsi/evolution/base.py) |
| [`google-research/harness2`](https://github.com/google-research/harness2) | Editable multi-file `HarnessTree`, contrastive **Propose–Probe–Compose (PPC)** without gold labels, persistent **Experience Library `R`** | `HarnessTree` (8 components), [`Harness2PPCStrategy`](../../harness_rsi/evolution/harness2.py), `<workspace>/experience_library/` |
| [`stanford-iris-lab/meta-harness`](https://github.com/stanford-iris-lab/meta-harness) | Filesystem-backed trace archive exposing raw candidate code, scores, and execution traces via `list`, `grep`, `read`, `compare` | [`TraceFilesystem`](../../harness_rsi/traces.py), [`MetaHarnessStrategy`](../../harness_rsi/evolution/meta_harness.py) |
| [`A-EVO-Lab/a-evolve`](https://github.com/A-EVO-Lab/a-evolve) | Clean `EvolutionStrategy` / `EvolutionEngine` protocol decoupling persistent evolution workspaces from deployable artifacts | [`EvolutionEngine` & `EvolutionStrategy`](../../harness_rsi/evolution/base.py) |
| [`neosigmaai/auto-harness`](https://github.com/neosigmaai/auto-harness) | 4-Step safety/regression gate + automatic failure mining & suite promotion | [`HarnessGate`](../../harness_rsi/gating.py), [`FailureMiner`](../../harness_rsi/traces.py) |
| [`langchain-ai/deepagents`](https://github.com/langchain-ai/deepagents) | Lean zero-framework runtime, KV-cache-safe static system prompt prefix, turn-aware observation compaction | [`HarnessAgentRuntime`](../../harness_rsi/runtime.py), [`MultiAgentOrchestrator`](../../harness_rsi/orchestrator.py) |
| [`agentskills/agentskills`](https://github.com/agentskills/agentskills) | AAIF open directory `SKILL.md` standard + 3-level progressive disclosure (`catalog` → `SKILL.md` → `references/`) | [`DynamicSkillLoader`](../../harness_rsi/skills.py), [`skills_library/`](../../harness_rsi/skills_library/) |
| [`modelcontextprotocol/python-sdk`](https://github.com/modelcontextprotocol/python-sdk) | MCP Streamable HTTP JSON-RPC 2.0 endpoint (`2025-11-25`) exposing read-only tools & resources | [`backend/mcp.py`](../../harness_rsi/backend/mcp.py) (`POST /mcp`) |
| [`mem0ai/mem0`](https://github.com/mem0ai/mem0) | Native `user_id` tenant isolation filter, multi-signal retrieval scoring, and consolidated user profile memory | [`ThreeTierMemory`](../../harness_rsi/memory.py) |

---

## 3. System Architecture

```mermaid
flowchart TB
    subgraph Client["Clients & Operators"]
        UI["Control Console UI (/) — 4 Tabs"]
        API["OpenAI Clients (/v1/responses, /v1/chat/completions)"]
        MCP["MCP Clients (POST /mcp JSON-RPC 2.0)"]
        CLI["CLI (harness-rsi)"]
    end

    subgraph DataPlane["Data Plane (FastAPI)"]
        Router["TrafficRouter (Stable / Canary / Shadow)"]
        Breaker["Auto-Rollback Circuit Breaker"]
        Orch["MultiAgentOrchestrator (Intent + RAG + Skills + Memory)"]
        Runtime["HarnessAgentRuntime (KV-Cache Safe + Compaction + Guardrails + OTel)"]
        Tools["Read-only Case-Bound SQLite Tools"]
        Providers["Multi-Provider Gateway (Replay / Ollama / OpenAI json_schema)"]
    end

    subgraph ControlPlane["Control Plane (SQLite WAL + Async Worker)"]
        Registry["HarnessRegistry (8-Component SHA-256 Versions & Files)"]
        Worker["EvolutionWorker (Idempotency + SSE Stream)"]
        Miner["FailureMiner + Feedback Queue"]
        Gate["4-Step HarnessGate + Exact-Hash Dedupe + Flip Attribution"]
        TraceFS["TraceFilesystem (Holdout-Isolated + analysis_overview.md)"]
    end

    UI & API & MCP --> Router
    Router --> Orch --> Runtime
    Runtime <--> Tools
    Runtime <--> Providers
    Router -->|Receipts & P0 Telemetry| Breaker
    Breaker -->|Trip: canary_weight=0| Router
    Router --> Miner
    Miner -->|Regression Cases| Worker
    Worker --> Gate
    Gate <--> TraceFS
    Gate -->|Accepted| Registry
    Registry --> Router
    CLI --> Worker
```

---

## 4. 8-Component `HarnessTree` & Runtime Context Engineering

Every harness version is stored canonically across 8 explicit files:
1. `prompts/solver_system.md` — Core analyst system prompt (kept static per version/task for LLM KV prompt caching).
2. `tool_guidance/tools.yaml` — Per-tool usage rules (`count_posts`, `find_evidence`, `read_claims`).
3. `skills/sop.json` — Bounded task workflow SOP validated by `skill.schema.json`.
4. `guardrails/verifiers.yaml` — Declarative runtime verifier toggles (`enforce_denominator_integrity`, `enforce_unknown_bucket_separation`, `enforce_evidence_grounding`, `enforce_claim_type_preservation`, `enforce_coverage_honesty`, `budget_warning_ratio`, `max_invalid_retries`).
5. `context/policy.yaml` — Context compaction & retrieval parameters (`max_observation_chars`, `retrieval_top_k`, `experience_top_k`, `compact_history_after_turns`).
6. `memory/experience_library.jsonl` — Verified `ExperienceEntry` lessons (`cue`, `lesson`, `evidence_trace_id`).
7. `routing/intent_policy.yaml` — 3-way intent weights (`llm_weight`, `embedding_weight`, `pattern_weight`), confidence/compound thresholds, and `escalation_keywords`.
8. `rag/policy.yaml` — Hybrid RAG tuning (`subquery_count`, `dense_weight`, `bm25_weight`, `rrf_k`, `top_k_per_subquery`, `rerank_top_n`).

### Runtime Middleware, Compaction & OpenTelemetry Mechanics
Inside [`HarnessAgentRuntime`](../../harness_rsi/runtime.py):
- **KV-Cache-Safe Prefix**: `messages[0]` is deterministic per `(harness_hash, task_type)`. Dynamic skills, memory summaries, RAG context, and fallback JSON schema hints are injected into `messages[1]` or trailing user messages—never mutating `messages[0]`.
- **Turn-Aware Observation Compaction**: When tool observation turns exceed `compact_history_after_turns`, older `"Tool observation: "` turns are compacted into `[Compacted Tool Observation]` digests preserving tool name, canonical counts, and IDs while keeping recent turns intact.
- **Pre-Final Deterministic Verifier**: Validates evidence grounding AND active declarative guardrails against raw tool outputs before accepting `final`.
- **OpenTelemetry GenAI Attributes**: Every `ExecutionTrace` records `gen_ai.system`, `gen_ai.request.model`, `gen_ai.operation.name`, `gen_ai.agent.name`, `gen_ai.usage.*` (including `cached_input_tokens`), and `harness.*` attributes.

---

## 5. Multi-Agent Orchestration, Hybrid RAG, 3-Tier Memory & AAIF Skills

- **3-Way Intent Router** (`intent.py`): Fuses LLM structured classification (`json_schema` strict mode), character n-gram hash embedding cosine similarity, and keyword pattern matching, supporting compound queries and P0 escalation detection.
- **Hybrid Multi-Query RAG** (`rag.py`): Decomposes compound queries into parallel sub-queries across Qdrant dense vectors and BM25 sparse scores, fuses via RRF, deduplicates by SHA-256 content hash, and reranks with query token overlap.
- **3-Tier Memory** (`memory.py`): Async Redis Working Memory (`harness:wm:{session_id}`) + Qdrant Episodic & User Profile Memory using **native Qdrant `Filter` on `user_id`** (preventing cross-tenant crowding), multi-signal episodic scoring, and deterministic-ID profile consolidation.
- **AAIF `SKILL.md` Progressive Disclosure** (`skills.py`):
  - **Level 1**: Metadata catalog (`GET /api/v1/skills`, `render_catalog()`).
  - **Level 2**: Matched `SKILL.md` body (`GET /api/v1/skills/{id}`, injected via `dynamic_context`).
  - **Level 3**: On-demand reference documents (`GET /api/v1/skills/{id}/references/{ref}` with `.resolve()` + `.is_relative_to()` path traversal guard).

---

## 6. 4-Step Auto-Harness Gate, Decision Manifesto & Holdout Isolation

1. **Step 0 (`boundary_guard`)**: Validates JSON/YAML schemas, numeric bounds on `guardrails`, `context_policy`, `intent_policy`, and `rag_policy`, enforces `allowed_components`, blocks prompt-injection overrides, and rejects memorized case IDs (`SYN-*`) across all text/policy surfaces before any evaluation episodes run. Followed by exact-hash deduplication against already evaluated candidates.
2. **Step 1 (`regression_suite`)**: Runs candidate against all mined failures (`execution_failure`, `human_feedback`, `suite_promotion`). Requires 0 regressions and 0 new P0 errors.
3. **Step 2 (`validation_confirm`)**: Dual-seed (`validation_seed` + `confirm_seed`) paired validation plus AHE **flip attribution** verifying `DecisionManifesto.expected_fixes` vs `flipped_to_pass` / `flipped_to_fail`.
4. **Step 3 (`suite_promotion`)**: Newly fixed non-holdout cases are automatically promoted into the persistent regression suite.

**Strict Holdout Isolation**: `gold-holdout.jsonl` is never loaded during evolution, serving, `TraceFilesystem` archiving, or `FailureMiner` mining. Holdout truth is opened exclusively inside [`evaluate_holdout`](../../harness_rsi/holdout.py) and independently checksummed by [`verify_holdout_run`](../../harness_rsi/holdout.py).

---

## 7. Backend Interview Deep-Dive Q&A

**Q1: How do you prevent an autonomous self-improving agent from overfitting or tampering with its own evaluation?**  
Three layers of isolation: (1) `EvolutionEngine` and `TraceFilesystem` load datasets with `include_holdout_gold=False` and raise `ContractError` if any holdout `case_id` enters traces, regression mining, or suite promotion; (2) Step 0 `boundary_guard` rejects out-of-allowlist edits, out-of-range policy weights, case ID memorization (`SYN-*`), and prompt-injection patterns across prompts, skills, intent/RAG policies, and memory before running evals; (3) `verify_holdout_run` recomputes every grade, `paired.csv` byte stream, and SHA-256 manifest from raw logs.

**Q2: How do you preserve LLM prompt caching while dynamically loading skills, memory, and JSON schemas?**  
System prompts (`messages[0]`) are derived strictly from the immutable `HarnessTree` and `task_type`. Dynamic `SKILL.md` bodies, 3-tier memory digests, and RAG evidence flow through `dynamic_context` in `messages[1]`, and `OpenAICompatibleProvider` uses native `response_format: {"type": "json_schema", "strict": true}` (only appending fallback JSON schema instructions to the trailing user message when an upstream lacks `json_schema` support).

**Q3: How does your backend handle concurrent traffic serving and long-running self-improvement jobs without blocking the FastAPI event loop?**  
`ControlPlaneDB` uses SQLite WAL mode (`busy_timeout=10000`) with a thread-safe `RLock`. `ThreeTierMemory` runs async Redis calls concurrently with `asyncio.to_thread(...)` Qdrant calls using native `user_id` filters. `EvolutionWorker` runs inside an asyncio background loop and dispatches `EvolutionEngine.run(...)` via `asyncio.to_thread(...)`, publishing structured events to SSE subscribers (`/api/v1/evolution/jobs/{job_id}/events`) with `Idempotency-Key` deduplication.

**Q4: How do you safely roll out a newly evolved harness across `/api/v1/diagnose`, `/api/v1/orchestrate`, `/v1/responses`, and `/mcp`?**  
`HarnessRegistry` keeps every version immutable and content-addressed by SHA-256. `TrafficRouter` supports deterministic consistent-hash canary routing (`0–100%` weight by `sticky_key`) and optional shadow execution across all data-plane endpoints. Every canary receipt triggers trailing-window inspection; if `p0_error_rate` or `failure_rate` breaches threshold, the circuit breaker atomically resets `canary_weight = 0`, marks the canary `rolled_back`, logs an immutable `circuit_breaker_events` row, and increments `harness_circuit_breaker_trips_total` in `/metrics`.
