---
skill_id: xhs_compliance_v1
name: 小红书宣发合规审查规范
agent_roles: [compliance_auditor, orchestrator]
intents: [compliance_audit, compound, complaint_escalation]
keywords: [小红书, 种草, 笔记, 绝对化, 第一, 唯一, 质保, 宣传, 文案, 违规]
priority: 90
---
1. 严格依据《中华人民共和国广告法》第九条核查“国家级/最高级/最佳/第一/唯一”等绝对化用语。
2. 若涉及质保期、价格或服务承诺，必须同时比对最新生效的 `terms` 条款与 `creative` 宣发口径，禁止把口头承诺当成生效条款。
3. 严禁越权代法务做最终免责背书，所有合规判定必须附带 `claim_id` 或法规条文 ID。
