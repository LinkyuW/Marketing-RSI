# MarketingRSI local data contract

All input files use UTF-8; JSONL files contain one object per line. `dataset.json` lists each file's basename, SHA-256 and JSONL row count. The core files are `catalog.json`, `groups.jsonl`, `posts.jsonl`, `claims.jsonl` and `cases.jsonl`. The [design document](../../docs/marketing-rsi/design.md) defines required fields, half-open time windows and provenance rules. Generate a complete example with:

```powershell
python -m medicalrsi.marketing fixtures --out data/marketing/generated/synthetic-v1 --seed 20261208
```

The **experiment** commands also require `split.json`, `gold-feedback.jsonl`, `gold-validation.jsonl`, `gold-holdout.jsonl` and `replay.jsonl`. Feedback, validation and holdout must be split by campaign and linked post clusters. The `improve` command does not open holdout answers before the skill is frozen.

The **operational `analyze` command** needs only the five core files and the manifest. It does not need gold answers or replay scripts. Each case still needs an explicit product, allowed platforms, as-of time, two equal-length nonoverlapping windows and group coverage metadata. `claims.jsonl` can be empty if no claims have been provided; claim cases will then report insufficient data. The command produces proposed answers for human review and does not publish or send them anywhere.

When importing crawler output, keep stable platform/thread/repost IDs, original timestamps in UTC, the collection coverage for each period, product/version aliases and the specific promotional terms in force at the as-of date. Missing collection coverage must be marked `missing` or `partial`; a completed query with zero posts is a different fact. Resolve personal information and training rights before putting snapshots in this repository. Put private imports under `data/marketing/private/`, which is ignored by Git. Never train on unreviewed or unlicensed source text.

Synthetic generated datasets live under ignored `data/marketing/generated/`. Reports and run state live under ignored `runs/`. A script-only replay, even when it passes every synthetic case, establishes the program's behavior, not marketing performance.

## WorkBuddy Xiaohongshu one-day import

The WorkBuddy profile is `configs/workbuddy_xhs.yaml`. It tracks official account `69b82bc0000000003202c526` separately from a keyword search for `WorkBuddy`. Capture each source into one UTF-8 JSONL file. Each line has these fields:

```json
{"note_id":"stable-platform-note-id","published_at_utc":"2026-12-08T04:00:00Z","text":"WorkBuddy 使用体验","is_official":false,"source_url":"https://www.xiaohongshu.com/explore/stable-platform-note-id","engagement":{"likes":3,"comments":1,"collects":0}}
```

`note_id`, `published_at_utc`, `text`, and `is_official` are required. `source_url` and `engagement` are optional. Account rows must set `is_official: true`; search rows must mark official results accurately. Use the real publication timestamp, even when an older post appears in today's search. The URL importer removes query parameters such as `xsec_token` before archiving. Do not copy login cookies, phone numbers, tokens, or raw browser response dumps into the repository.

```powershell
.\.venv\Scripts\python.exe -m medicalrsi.marketing daily ingest --date 2026-12-09 --account path\to\account.jsonl --search path\to\search.jsonl --daily-dir data/marketing/private/workbuddy-xhs
.\.venv\Scripts\python.exe -m medicalrsi.marketing daily snapshot --as-of 2026-12-10 --daily-dir data/marketing/private/workbuddy-xhs --out data/marketing/private/workbuddy-snapshot-20261210
```

`--date` is the local **collection** date in `Asia/Shanghai`. The importer uses the current time as its collection timestamp; pass `--collected-at-utc 2026-12-09T15:00:00Z` when importing an earlier saved export. Omit a source argument only when that source was not collected: its status becomes `missing`, not zero posts. Use `--search-status partial` or `--account-status partial` for an interrupted or limited run. `complete` means the declared collection query finished; it does **not** establish complete Xiaohongshu coverage. Keep the query, sorting, page limit and any access failures with your crawler records.

After 14 consecutive collection dates, the snapshot compares two seven-day publication windows. Repeated notes are counted once by stable ID; official notes are excluded from search VOC even if they appear in both feeds. If a day is missing or partial, the trend tool returns unknown counts rather than reporting a false zero. One day's export is useful as a format and content sample, but it cannot support a seven-day trend.
