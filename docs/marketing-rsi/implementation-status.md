# MarketingRSI implementation status

2026-12-08 · Local synthetic prototype

## What runs today

The repository is based on MedicalRSI commit `f3584ea1cd2919add8ae40c7738d25022e74b07a`. The original clinical CLI and MIT license remain. `medicalrsi.marketing` is a separate package with case-bound read-only data tools and workflow components: synthetic fixture generation, dataset and hash validation, SQLite index, Solver action budget, scoring, feedback-driven skill candidate selection, validation confirmation, frozen skill, paired holdout evaluation, transactional resume, and independently recomputed reports. The tool API exposed to the model has three names: `count_posts`, `find_evidence`, and `read_claims`.

An `analyze` command can process a local gold-free batch snapshot and produce evidence IDs and proposed answers marked for human review. It does not publish decisions. The LoRA module can prepare synthetic or authorized reviewed Solver actions, check a local checkpoint, train a PEFT adapter when dependencies and weights are present, verify adapter hashes, and run a four-arm evaluation. Its replay variant simulates adapter behavior solely to test the experiment machinery.

## Checks run on this machine

| Check | Actual result |
|---|---|
| Python and dependencies | Python 3.12.14; `pip check` found no broken requirements. |
| Tests | 11 marketing tests passed, covering fixture bytes, split separation, tool scope and counts, time/claim boundaries, scoring, evidence grounding, complete replay, resume, tamper detection, gold-free analysis, LoRA preparation and four-arm replay. |
| Packaging | Source distribution and wheel built; marketing Python modules, LoRA modules, schemas, baseline skill and prompts appear in the wheel. |
| Synthetic fixture | 20 activities, 60 cases; feedback 18, validation 12, holdout 30. |
| Skill replay | `fixtures → doctor → improve → evaluate → verify` exited 0; frozen skill `v1`; on holdout, human SOP 26/30 and improved skill 30/30. `--resume` preserved case results and the repeated `verify` exited 0. |
| LoRA experiment replay | 60 synthetic training actions and 40 validation actions prepared. A/B/C/D each recorded 30 holdout cases (120 terminal records); passes 26/30, 30/30, 30/30, 30/30. The C/D behavior was scripted, **not a trained LoRA**. Independent verify and resume exited 0. |
| Gold-free analysis | A core-file-only snapshot, with gold and replay removed, produced 60 review-required answers in a test; its integrity verifier passed. |
| Live Ollama Gemma inference | Local `gemma4:26b` completed 18/18 synthetic feedback cases and 30/30 synthetic holdout cases with the baseline skill. Holdout execution totaled about 94 seconds, median 2.95 seconds per case. These were actual model calls, with no LoRA. |

The replay pass counts come from deliberately constructed **engineering replay**. The Gemma counts measure actual inference on synthetic cases only. Neither establishes real marketing accuracy or LoRA benefit.

## Still unverified

- The installed Ollama model is Q4_K_M GGUF for inference. No matching trainable Gemma 4 checkpoint, pinned tokenizer revision or working PyTorch/Transformers/PEFT training environment is available. `lora doctor` reports `ready=false`; no marketing LoRA weights were trained. The current full BF16/FP16 PEFT loader would exceed this machine's 32 GiB GPU memory before training activations. A compatible low-memory training path has not been verified.
- No authorized real marketing data or reviewed trajectory labels were provided. A crawler alone will not provide product aliases, coverage metadata, promotional terms, adjudicated labels or training permission.
- This is an offline CLI prototype. Enterprise login, team permissions, review interface, integrations, monitoring, security review and service targets remain future product work.

## Reproduce or extend

Use the commands in the repository [README](../../README.md) and the [Gemma 4 local report](gemma4-local.md). Generated datasets and run state are ignored by Git. For future crawler data, follow [the marketing data contract](../../data/marketing/README.md); import the core snapshot to `analyze` first, then prepare group-disjoint reviewed cases for evaluation and model training. A real LoRA experiment needs a pinned local base checkpoint, compatible low-memory training dependencies, expert-reviewed action trajectories and a new untouched holdout. Compare base and adapter on the same inference stack.
