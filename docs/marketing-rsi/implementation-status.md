# MarketingRSI implementation status

2026-12-08 · Local synthetic prototype

## What runs today

The repository is based on MedicalRSI commit `f3584ea1cd2919add8ae40c7738d25022e74b07a`. The original clinical CLI and MIT license remain. `medicalrsi.marketing` is a separate package with case-bound read-only data tools and workflow components: synthetic fixture generation, dataset and hash validation, SQLite index, Solver action budget, scoring, feedback-driven skill candidate selection, validation confirmation, frozen skill, paired holdout evaluation, transactional resume, and independently recomputed reports. The tool API exposed to the model has three names: `count_posts`, `find_evidence`, and `read_claims`.

An `analyze` command can process a local gold-free batch snapshot and produce evidence IDs and proposed answers marked for human review. It does not publish decisions. The LoRA module can prepare synthetic or authorized reviewed Solver actions, check a local checkpoint, train a PEFT adapter when dependencies and weights are present, verify adapter hashes, and run a four-arm evaluation. Its replay variant simulates adapter behavior solely to test the experiment machinery.

## Checks run on this machine

| Check | Actual result |
|---|---|
| Python and dependencies | Python 3.12.14; `pip check` found no broken requirements. |
| Tests | 10 marketing tests passed, covering fixture bytes, split separation, tool scope and counts, time/claim boundaries, scoring, complete replay, resume, tamper detection, gold-free analysis, LoRA preparation and four-arm replay. |
| Packaging | Source distribution and wheel built; marketing Python modules, LoRA modules, schemas, baseline skill and prompts appear in the wheel. |
| Synthetic fixture | 20 activities, 60 cases; feedback 18, validation 12, holdout 30. |
| Skill replay | `fixtures → doctor → improve → evaluate → verify` exited 0; frozen skill `v1`; on holdout, human SOP 26/30 and improved skill 30/30. `--resume` preserved case results and the repeated `verify` exited 0. |
| LoRA experiment replay | 60 synthetic training actions and 40 validation actions prepared. A/B/C/D each recorded 30 holdout cases (120 terminal records); passes 26/30, 30/30, 30/30, 30/30. The C/D behavior was scripted, **not a trained LoRA**. Independent verify and resume exited 0. |
| Gold-free analysis | A core-file-only snapshot, with gold and replay removed, produced 60 review-required answers in a test; its integrity verifier passed. |

The pass counts above come from deliberately constructed **engineering replay**. They do not measure an LLM's accuracy, LoRA benefit or real marketing performance.

## Still unverified

- Ollama is not installed on this machine. The local model protocol is implemented but its live response quality, latency and hardware behavior have not been measured.
- No local Qwen checkpoint, pinned tokenizer revision or working PyTorch/Transformers/PEFT training environment was available. `lora doctor` reports `ready=false`; no marketing LoRA weights were trained. An attempt to install training dependencies could not reach the package index from this environment.
- No authorized real marketing data or reviewed trajectory labels were provided. A crawler alone will not provide product aliases, coverage metadata, promotional terms, adjudicated labels or training permission.
- This is an offline CLI prototype. Enterprise login, team permissions, review interface, integrations, monitoring, security review and service targets remain future product work.

## Reproduce or extend

Use the commands in the repository [README](../../README.md). Generated datasets and run state are ignored by Git. For future crawler data, follow [the marketing data contract](../../data/marketing/README.md); import the core snapshot to `analyze` first, then prepare group-disjoint reviewed cases for evaluation and model training. A real LoRA experiment needs a pinned local base checkpoint, training dependencies, expert-reviewed action trajectories and a new untouched holdout. Compare base and adapter on the same PEFT inference stack.
