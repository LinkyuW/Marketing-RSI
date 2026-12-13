---
name: xhs-compliance
description: 小红书与社媒推广文案合规审校规范，依据《广告法》第九条/第二十八条及平台规范核查绝对化用语与生效条款一致性。
allowed-tools: read_claims find_evidence
metadata:
  skill_id: xhs_compliance_v1
  display_name: 小红书宣发合规审查规范
  agent_roles:
    - compliance_auditor
    - orchestrator
  intents:
    - compliance_audit
    - compound
    - complaint_escalation
  keywords:
    - 小红书
    - 种草
    - 笔记
    - 绝对化
    - 第一
    - 唯一
    - 质保
    - 宣传
    - 文案
    - 违规
  priority: 90
---
1. 严格依据《中华人民共和国广告法》第九条核查“国家级/最高级/最佳/第一/唯一”等绝对化用语。
2. 若涉及质保期、价格或服务承诺，必须同时比对最新生效的 `terms` 条款与 `creative` 宣发口径，禁止把口头承诺当成生效条款。
3. 严禁越权代法务做最终免责背书，所有合规判定必须附带 `claim_id` 或法规条文 ID（完整清单见 `references/ad-law-checklist.md`）。
