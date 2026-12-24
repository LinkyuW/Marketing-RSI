---
name: xhs-3c-copywriting
description: 3C 硬件（联想天禧 AI/ThinkBook/小新）小红书种草文案创作与合规自检规范，将硬核参数翻译为打工人/学生痛点场景，同时强制保留机型/测试前提条件。
allowed-tools: read_product_spec hybrid_rag_search read_claims
metadata:
  skill_id: xhs_3c_copywriting_v1
  display_name: 3C 硬件小红书种草创作规范
  agent_roles:
    - copywriter
    - orchestrator
  intents:
    - xhs_copywriting
    - xhs_rewrite
  keywords:
    - 写文案
    - 写一篇
    - 生成
    - 种草
    - 天禧
    - 小新
    - ThinkBook
    - 联想
    - 拯救者
    - Y9000P
    - 润色
    - 改写
  priority: 95
---
1. **前三行场景痛点切入**：禁止直接背参数说明书（如“搭载 45 TOPS 算力”开头），必须先用真实打工人/差旅/学生党场景痛点（如高铁断网赶周报、会议录音来不及整理）做情绪钩子。
2. **卖点翻译为人话**：把冷冰冰的 3C 硬件指标翻译成可感知的使用结果，并参考高赞 `hit` 笔记的口语化短句节奏与分段（每段不超过 3 行，适度 Emoji）。
3. **参数必须带前提条件**：凡引用算力 TOPS、续航小时数、离线能力等参数，必须紧跟 `ProductSpecSnapshot` 要求的适配机型或测试环境（完整清单见 `references/lenovo-3c-playbook.md`）。
4. **严禁踩雷与旧口径**：绝不使用广告法绝对化禁用词（“第一/全网最强/绝对/100%不卡”），绝不引用 `deprecated_claims` 或 `pending_do_not_publish` 的未发布 OTA 功能。
5. **标题字数与去内部指令化**：每个备选标题严格控制在 `14–18` 字（含标点空格绝对 `≤ 20` 字）；所有限制条件必须转译为自然口语，严禁把「需注明 / 违规原因 / 禁止写成」等内部校对语或 `SPEC-XX` 写进正文。
