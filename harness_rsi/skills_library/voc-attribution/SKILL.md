---
name: voc-attribution
description: VOC 舆情趋势统计与故障版本归因规范，强制保留规范去重分母与 unknown_count 独立分桶并诚实报告缺采覆盖。
allowed-tools: count_posts find_evidence
metadata:
  skill_id: voc_attribution_v1
  display_name: VOC 舆情与版本归因规范
  agent_roles:
    - voc_analyst
    - orchestrator
  intents:
    - voc_trend
    - voc_version
    - compound
  keywords:
    - 趋势
    - 占比
    - 变化
    - 版本
    - v1
    - v2
    - 电池
    - 发热
    - 崩溃
    - 归因
  priority: 85
---
1. 统计趋势变化时，必须使用 `count_posts(dedupe='canonical')` 原样复制 `issue_posts` 与 `total_posts`，严禁自行估算分母。
2. 按版本归因时，必须保留 `unknown_count` 独立分桶，不得将未识别版本归入 `v1`。
3. 若采集覆盖状态为 `missing` 或 `partial`，必须如实输出 `insufficient_data` 并建议补采，不得将缺采当作零反馈（推导细则见 `references/denominator-and-bucketing.md`）。
