# Marketing-RSI v2: Harness RSI & Production Agent Backend Architecture

## 1. Why Replace LoRA RSI with Harness RSI?

In domain agent systems with deterministic SQL/API tools and strict evidence constraints (like marketing VOC diagnosis), the dominant failure modes are **not** linguistic fluency gaps that require gradient updates on model weights:

1. **SOP & Tool-Use Drift**: Failing to preserve canonical denominators (`wrong_count`) or collapsing unknown versions into `v1` (`wrong_bucket`).
2. **Unconstrained Reasoning / Over-spending**: Bloated context windows and redundant tool calls increasing token spend and P95 latency.
3. **Lack of Runtime Safety Enforcement**: Even fine-tuned LoRA weights have non-zero hallucination rates and require deterministic pre-final verification.

By replacing LoRA RSI (`peft` / `transformers` / GPU training) with **Harness RSI** (keeping model weights frozen and evolving the 6-component execution harness around the model), the system gains:
- **Zero-GPU Iteration**: Optimizes prompts, skills, tool guidance, declarative guardrails, context compaction policies, and experience memory via any model API (OpenAI-compatible, Ollama, or deterministic replay).
- **Content-Addressed Reproducibility**: Every harness version is an immutable SHA-256 snapshot with human-readable unified diffs (`git`-like component diffs) instead of opaque LoRA adapter matrices.
- **Instant Canary & Auto-Rollback**: Production traffic routes deterministically across `stable` and `canary` harnesses with a P0-error & failure-rate circuit breaker—impossible to achieve as cheaply when swapping GPU LoRA weights.

---

## 2. Synthesis of 5 Open-Source Harness RSI Architectures

| Open-Source Reference | Core Mechanism Adopted | Implementation in `harness_rsi` |
|---|---|---|
| [`google-research/harness2`](https://github.com/google-research/harness2) | Editable multi-file `HarnessTree`, contrastive **Propose–Probe–Compose (PPC)** without gold labels, persistent **Experience Library `R`** | `HarnessTree` (6 components), [`Harness2PPCStrategy`](../../harness_rsi/evolution/harness2.py), `<workspace>/experience_library/` |
| [`stanford-iris-lab/meta-harness`](https://github.com/stanford-iris-lab/meta-harness) | Filesystem-backed trace archive exposing raw candidate code, scores, and execution traces via `list`, `grep`, `read`, `compare` | [`TraceFilesystem`](../../harness_rsi/traces.py), [`MetaHarnessStrategy`](../../harness_rsi/evolution/meta_harness.py) |
| [`Human-Agent-Society/reef`](https://github.com/Human-Agent-Society/reef) | Control Plane vs Data Plane separation, OpenAI-compatible gateway with Receipt IDs, canary routing, GEPA Pareto optimization | [`harness_rsi/backend/`](../../harness_rsi/backend/), [`GEPAParetoStrategy`](../../harness_rsi/evolution/gepa.py) |
| [`A-EVO-Lab/a-evolve`](https://github.com/A-EVO-Lab/a-evolve) | Clean `EvolutionStrategy` / `EvolutionEngine` protocol decoupling persistent evolution workspaces from deployable artifacts | [`EvolutionEngine` & `EvolutionStrategy`](../../harness_rsi/evolution/base.py) |
| [`neosigmaai/auto-harness`](https://github.com/neosigmaai/auto-harness) | 4-Step safety/regression gate + automatic failure mining & suite promotion | [`HarnessGate`](../../harness_rsi/gating.py), [`FailureMiner`](../../harness_rsi/traces.py) |

---

## 3. System Architecture

```mermaid
flowchart TB
    subgraph Client["Clients & Operators"]
        UI["Control Console UI (/)"]
        API["OpenAI Client (/v1/chat/completions)"]
        CLI["CLI (harness-rsi)"]
    end

    subgraph DataPlane["Data Plane (FastAPI)"]
        Router["TrafficRouter (Stable / Canary / Shadow)"]
        Breaker["Auto-Rollback Circuit Breaker"]
        Runtime["HarnessAgentRuntime + Guardrail Middleware"]
        Tools["Read-only Case-Bound SQLite Tools"]
        Providers["Multi-Provider Gateway (Replay / Ollama / OpenAI)"]
    end

    subgraph ControlPlane["Control Plane (SQLite WAL + Async Worker)"]
        Registry["HarnessRegistry (SHA-256 Versions & Diffs)"]
        Worker["EvolutionWorker (Idempotency + SSE Stream)"]
        Miner["FailureMiner + Feedback Queue"]
        Gate["4-Step HarnessGate (Boundary -> Regression -> Dual-Seed Val -> Promote)"]
        TraceFS["TraceFilesystem (Holdout-Isolated)"]
    end

    UI & API --> Router
    Router --> Runtime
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

## 4. 6-Component `HarnessTree` & Runtime Guardrails

Every harness version is stored canonically across 6 explicit files:
1. `prompts/solver_system.md` — Core analyst system prompt.
2. `tool_guidance/tools.yaml` — Per-tool usage rules and constraints (`count_posts`, `find_evidence`, `read_claims`).
3. `skills/sop.json` — Bounded task workflow SOP validated by `skill.schema.json`.
4. `guardrails/verifiers.yaml` — Declarative runtime verifier toggles (`enforce_denominator_integrity`, `enforce_unknown_bucket_separation`, `enforce_evidence_grounding`, `enforce_claim_type_preservation`, `enforce_coverage_honesty`, `budget_warning_ratio`, `max_invalid_retries`).
5. `context/policy.yaml` — Context compaction & retrieval parameters (`max_observation_chars`, `retrieval_top_k`, `experience_top_k`, `compact_history_after_turns`).
6. `memory/experience_library.jsonl` — Verified `ExperienceEntry` lessons (`cue`, `lesson`, `evidence_trace_id`) retrieved dynamically per `task_type`.

### Runtime Middleware Mechanics
Inside [`HarnessAgentRuntime`](../../harness_rsi/runtime.py):
- **Budget Warning Hook**: Triggers when `tool_calls / max_tool_calls >= budget_warning_ratio`, nudging the model to conclude cleanly.
- **Pre-Final Deterministic Verifier**: Before accepting a `final` action, verifies evidence grounding AND active declarative guardrails against raw `count_posts` / `read_claims` observations. If a mismatch is detected (e.g., `total_posts` off by 1 or `unknown_count` folded into `v1`), it emits `[Guardrail Rejection: <rule>]` feedback, increments `GuardrailIntervention`, and recovers cleanly on retry without exposing a P0 error to the user.

---

## 5. 4-Step Auto-Harness Gate & Holdout Isolation

1. **Step 0 (`boundary_guard`)**: Validates JSON/YAML schemas, verifies `changed_components` lies within `allowed_components`, blocks prompt-injection overrides, and rejects memorized case IDs (`SYN-*`) or leaked numbers before any evaluation episodes run.
2. **Step 1 (`regression_suite`)**: Runs candidate against all mined failures (`execution_failure`, `human_feedback`, `suite_promotion`). Requires 0 regressions on previously passing cases and 0 new P0 errors.
3. **Step 2 (`validation_confirm`)**: Dual-seed (`validation_seed` + `confirm_seed`) evaluation on the validation split. Candidate passes iff `(pass_gain >= min_pass_gain OR candidate_metrics.dominates(incumbent_metrics))` with 0 new P0 errors and token/latency budgets satisfied.
4. **Step 3 (`suite_promotion`)**: Newly fixed non-holdout cases are automatically promoted into the persistent regression suite.

**Strict Holdout Isolation**: `gold-holdout.jsonl` is never loaded during evolution, serving, `TraceFilesystem` archiving, or `FailureMiner` mining. Holdout truth is opened exclusively inside [`evaluate_holdout`](../../harness_rsi/holdout.py) and independently checksummed by [`verify_holdout_run`](../../harness_rsi/holdout.py).

---

## 6. Backend Interview Deep-Dive Q&A

**Q1: How do you prevent an autonomous self-improving agent from overfitting or tampering with its own evaluation?**  
Three layers of isolation: (1) `EvolutionEngine` and `TraceFilesystem` load datasets with `include_holdout_gold=False` and explicitly raise `ContractError` if any holdout `case_id` enters traces, regression mining, or suite promotion; (2) Step 0 `boundary_guard` rejects out-of-allowlist edits, case ID memorization (`SYN-*`), and prompt-injection patterns before running any evals; (3) `verify_holdout_run` recomputes every grade, `paired.csv` byte stream, and SHA-256 manifest from raw logs.

**Q2: How does your backend handle concurrent traffic serving and long-running self-improvement jobs without blocking the FastAPI event loop?**  
`ControlPlaneDB` uses SQLite WAL mode (`busy_timeout=10000`) with a thread-safe `RLock`. `EvolutionWorker` runs inside an asyncio background loop and dispatches CPU/network-heavy `EvolutionEngine.run(...)` calls via `asyncio.to_thread(...)`, publishing structured events through `loop.call_soon_threadsafe(...)` to SSE subscribers (`/api/v1/evolution/jobs/{job_id}/events`). Job submission supports `Idempotency-Key` deduplication and cooperative cancellation.

**Q3: How do you safely roll out a newly evolved harness in production?**  
`HarnessRegistry` never mutates deployed versions in place—every candidate gets an immutable version ID and SHA-256 hash. `TrafficRouter` supports deterministic consistent-hash canary routing (`0–100%` weight by `sticky_key`) and optional shadow execution. After each canary receipt, the circuit breaker inspects the trailing window (`breaker_min_samples`..`breaker_window`); if `p0_error_rate` or `failure_rate` breaches threshold, it atomically resets `canary_weight = 0`, marks the canary `rolled_back`, logs an immutable `circuit_breaker_events` row, and increments `harness_circuit_breaker_trips_total` in `/metrics`.

**Q4: How do the 3 evolution strategies differ and when do you use each?**  
- **`meta_harness`**: Best when debugging complex multi-step failures; uses `TraceFilesystem` (`grep_traces`, `read_trace`) to inspect raw tool calls and edit `sop_skill`, `tool_guidance`, and `guardrails`.
- **`gepa_pareto`**: Best for production cost/latency optimization; maintains a 4D Pareto frontier `(pass_rate, -p0_rate, -avg_tokens, -p95_ms)` and compresses prompts/observations (`48%+` token reduction in synthetic benchmarks while reaching `30/30`).
- **`harness2_ppc`**: Best in open-world settings without gold labels during probing; runs parallel general/domain branches, evaluates behavioral contrasts (completion, grounding, guardrail recoveries), composes the winner, and persists reusable cues/lessons into Experience Library `R`.
