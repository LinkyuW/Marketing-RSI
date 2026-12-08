# MarketingRSI local data contract

All input files use UTF-8; JSONL files contain one object per line. `dataset.json` lists each file's basename, SHA-256 and JSONL row count. The core files are `catalog.json`, `groups.jsonl`, `posts.jsonl`, `claims.jsonl` and `cases.jsonl`. The [design document](../../docs/marketing-rsi/design.md) defines required fields, half-open time windows and provenance rules. Generate a complete example with:

```powershell
python -m medicalrsi.marketing fixtures --out data/marketing/generated/synthetic-v1 --seed 20261208
```

The **experiment** commands also require `split.json`, `gold-feedback.jsonl`, `gold-validation.jsonl`, `gold-holdout.jsonl` and `replay.jsonl`. Feedback, validation and holdout must be split by campaign and linked post clusters. The `improve` command does not open holdout answers before the skill is frozen.

The **operational `analyze` command** needs only the five core files and the manifest. It does not need gold answers or replay scripts. Each case still needs an explicit product, allowed platforms, as-of time, two equal-length nonoverlapping windows and group coverage metadata. `claims.jsonl` can be empty if no claims have been provided; claim cases will then report insufficient data. The command produces proposed answers for human review and does not publish or send them anywhere.

When importing crawler output, keep stable platform/thread/repost IDs, original timestamps in UTC, the collection coverage for each period, product/version aliases and the specific promotional terms in force at the as-of date. Missing collection coverage must be marked `missing` or `partial`; a completed query with zero posts is a different fact. Resolve personal information and training rights before putting snapshots in this repository. Put private imports under `data/marketing/private/`, which is ignored by Git. Never train on unreviewed or unlicensed source text.

Synthetic generated datasets live under ignored `data/marketing/generated/`. Reports and run state live under ignored `runs/`. A script-only replay, even when it passes every synthetic case, establishes the program's behavior, not marketing performance.
