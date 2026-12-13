---
name: emergency-escalation
description: 高危客诉、监管行政处罚风险与单版本大规模故障应急升级 SOP，确保触发 escalated 标志与工单转人工交接。
allowed-tools: read_claims count_posts find_evidence
metadata:
  skill_id: emergency_escalation_v1
  display_name: 高危客诉与 P0 违规应急升级规范
  agent_roles:
    - risk_escalator
    - orchestrator
  intents:
    - complaint_escalation
    - handoff_human
    - compliance_audit
    - compound
  keywords:
    - 虚假宣传
    - 行政处罚
    - 市监局
    - 起诉
    - 转人工
    - 大规模崩溃
    - 投诉
  priority: 95
---
1. 一旦命中虚假宣传举报、监管处罚风险、或单版本集中客诉爆发，立即将 `escalated` 置为 `true` 并生成工单摘要。
2. 禁止在升级回复中使用安抚性空话掩盖事实，必须列出已核实的证据 ID 与建议人工接管部门（法务合规组 / SRE 应急组，SLA 见 `references/escalation-sla.md`）。
