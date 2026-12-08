# MarketingRSI implementation tasks

2026-12-08. The attached handoff is a design; this file records actual implementation progress.

| Task | Input | Code or artifact | Pass condition | Status |
|---|---|---|---|---|
| Preserve upstream | Fixed commit `f3584ea` | Existing `medicalrsi` CLI, license | Four original commands still parse | Done: CLI help checked |
| Generate synthetic benchmark | Seed, catalog specification | `fixtures.py`, dataset files | 20 groups, 60 cases, byte identical rerun | Done: fixture test and final run |
| Build bounded data tools | Snapshot files | `dataset.py`, `tools.py` | Scope, time, dedupe and counts independently checked | Done: read-only SQL and tests |
| Implement Solver and scoring | Tool results, isolated gold | `solver.py`, `scoring.py` | Structured answers and failure codes | Done: schema, evidence and grade tests |
| Implement improvement and replay | Feedback/validation sets | `backend.py`, `improve.py`, `store.py` | Candidate gate, freeze and resume | Done: replay run and resume checked |
| Implement holdout A/B | Frozen skill and holdout | `evaluate.py`, `report.py` | 60 paired arm records and independent verify | Done: A 26/30, B 30/30, engineering replay only |
| Analyze gold-free snapshots | Core files only | `analyze.py`, CLI | Review-required output and integrity check | Done: gold-free test passed |
| Implement local model path | Ollama endpoint | `backend.py`, CLI | Probe captures model identity; failures explicit | Code complete; actual Ollama unavailable here |
| Implement marketing LoRA path | Reviewed trajectories and model | `lora/`, four-arm evaluator | Adapter identity, training isolation and 120 records | Preparation and 120-record scripted replay checked; actual weights unavailable |
| Package and document | Actual test outputs | README, source package, report | Reproducible commands and clear unverified items | Source and reports being packaged |
