<h1 align="center">Marketing-RSI v2 · 内容合规审校与 VOC 客诉归因协同 Agent</h1>

<p align="center">
  <a href="LICENSE"><img alt="License MIT" src="https://img.shields.io/badge/License-MIT-586D8A"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-586D8A">
  <img alt="Architecture" src="https://img.shields.io/badge/Architecture-8--Component%20Harness%20RSI-22c55e">
  <img alt="Protocols" src="https://img.shields.io/badge/Protocols-OpenAI%20Responses%20%2B%20MCP%20%2B%20AAIF%20SKILL.md-0284c7">
</p>

<p align="center">
  <strong>不改模型权重，只进化模型外面的“工作系统”：Multi-Agent 协同审校 · Qdrant+BM25 混合 RAG · Redis+Qdrant 三级记忆 · 4 步自动门禁 · 金丝雀灰度与秒级熔断</strong>
</p>

---

## 一句话说清楚：这个项目是干嘛的？

假如你是品牌方的营销/运营/风控负责人，每天最头疼两件事：
1. **发出去的宣传文案别踩雷**：比如小红书种草笔记写了“全网第一、绝对有效”，或者宣传“12 个月只换不修”但商品详情页生效条款只写了“6 个月质保”——一旦被用户截图举报，就是市监局行政处罚。
2. **客诉和社媒舆情别算错账**：比如“最近电池发热吐槽是不是变多了？”“到底是 `v1` 还是 `v2` 固件出的问题？”——普通大模型经常**估算分母算错百分比**、把**未知版本硬塞进 `v1`**，或者明明采集缺数据还瞎编结论。

**Marketing-RSI v2** 就是帮你解决这两件事的**企业级多智能体平台**，并且它自带**自我进化闭环（Harness RSI）**：线上遇到报错或人工纠错后，后台会自动分析执行轨迹、改写自己的工作手册和拦截规则，通过 4 道安全门禁测试并做灰度放量，越用越稳。

---

## 大白话讲懂 Harness：为什么不微调模型（LoRA），而是进化 Harness？

可以把大模型（比如 GPT-4.1 mini、DeepSeek、本地 Gemma 4）想象成一位**聪明但偶尔粗心的新员工**：
- **以前的路线（LoRA 微调，已移除）**：相当于每次员工算错数，都要花十几 GB 显存把员工大脑“重新做手术微调一遍”。算力贵、改了什么说不清、出了幻觉还是拦不住。
- **现在的路线（Harness RSI）**：**模型权重冻结不动**，我们把真正决定靠谱程度的东西，拆成员工手边的 **8 个明文配置文件（8-组件 `HarnessTree`）** + 一套**硬核运行时中间件**。每次出错，系统直接升级这 8 个文件（就像升级工作 SOP 和自动复核脚本），每一版都有 SHA-256 哈希指纹和 `git diff` 级别的可审计记录。

### 8 个可进化组件（`HarnessTree`）分别管什么？

| 组件编号 | 配置文件路径 | 人话解释：它管什么？ |
|---|---|---|
| 1 | `prompts/solver_system.md` | **核心岗位说明书**：告诉 Agent 角色定位、输出 JSON 格式和基本红线（对 KV-Cache 静态前缀友好） |
| 2 | `tool_guidance/tools.yaml` | **工具使用说明**：教模型什么时候该调 `count_posts`、`find_evidence`、`read_claims`，参数怎么传 |
| 3 | `skills/sop.json` | **标准作业流程（SOP）**：结构化核查清单（例如必须做规范去重 `require_denom`、分离未知版本 `separate_unknown`） |
| 4 | `guardrails/verifiers.yaml` | **硬拦截护栏开关**：模型交卷前由代码强校验分母、未知版本桶、证据引用，错了直接打回重写，不放行给用户 |
| 5 | `context/policy.yaml` | **上下文压缩策略**：限制单次工具返回字数，超过轮次自动折叠历史工具输出，防 Context 爆炸和降智 |
| 6 | `memory/experience_library.jsonl` | **错题本 / 经验库 `R`**：存下从历史踩坑中总结出的“什么信号 → 该注意什么”经验条目 |
| 7 | `routing/intent_policy.yaml` | **意图路由权重**：调控三路意图打分（LLM / 向量 / 规则）权重与高危投诉人工升级关键词 |
| 8 | `rag/policy.yaml` | **混合检索策略**：控制多角度拆分子查询数量、Qdrant 向量权重 vs BM25 关键词权重、RRF 融合参数 |

---

## 整个项目的前后端与 Harness 全景架构

项目采用**前后端一体单进程启动（FastAPI + 原生静态 Console，无 Node 打包负担）**，外接 **Redis（工作记忆）** 和 **Qdrant（情景/画像/知识库向量检索）**；离线或测试环境自带 `fakeredis`、`Qdrant(":memory:")` 和确定性 `ReplayProvider`，**零 GPU、零外部依赖即可跑通全链路**。

```mermaid
flowchart TB
    subgraph FE["前端工作台（Zero-Build 静态 Console：index.html + app.js + app.css）"]
        T1["Tab 1 · 合规与 VOC 协同对话<br/>发起提问 / 查看回执与证据 / 4D Judge 评分 / 人工纠错"]
        T2["Tab 2 · 8-组件注册表 & Skills<br/>版本列表 / 组件 Diff / AAIF SKILL.md 3 级查看"]
        T3["Tab 3 · 后台自我进化 (SSE)<br/>选策略启动任务 / 实时事件流 / Holdout 盲测复算"]
        T4["Tab 4 · 灰度路由 · 熔断 · 回归集<br/>流量滑块 / 一键回滚 / 失败挖掘与纠错审核"]
    end

    subgraph GW["FastAPI 网关层（harness_rsi/backend/app.py + mcp.py）"]
        API_BIZ["业务接口：/api/v1/orchestrate · /diagnose · /chat"]
        API_OAI["OpenAI 兼容接口：/v1/responses · /v1/chat/completions"]
        API_MCP["MCP 标准协议：POST /mcp（JSON-RPC 2.0 工具与资源）"]
        API_CTL["控制面接口：/harnesses · /routing · /evolution/jobs · /feedback · /skills"]
    end

    subgraph DP["后端数据面（接业务请求、拿证据、写记忆、控灰度）"]
        RTR["TrafficRouter + 熔断器<br/>按 sticky_key 确定性分流 Stable / Canary / Shadow"]
        ORCH["MultiAgentOrchestrator<br/>三路意图识别 → 主/辅 Subagent 并行协同"]
        MEM["3-Tier Memory<br/>Redis 短期对话 + Qdrant 原生 user_id 过滤情景/画像"]
        RAG["Hybrid RAG<br/>多查询拆解 → Qdrant 向量 + BM25 → RRF 融合去重"]
        SKL["AAIF SKILL.md 加载器<br/>Level 1 目录 → Level 2 指令 → Level 3 参考细则"]
        RT["HarnessAgentRuntime<br/>KV-Cache 静态前缀 + 超轮折叠 + 确定性护栏中间件 + OTel 追踪"]
    end

    subgraph CP["后端控制面（异步自我进化、安全门禁与版本发布）"]
        DB["SQLite WAL 控制面库<br/>回执 Receipts · 反馈 · 回归集 · 版本 · 任务状态"]
        FM["FailureMiner 失败挖掘机<br/>失败回执 + 已采纳人工纠错 → 回归测试集"]
        EW["EvolutionWorker (asyncio + SSE)<br/>Meta-Harness / GEPA Pareto / Harness2 PPC"]
        GATE["4-Step HarnessGate<br/>Step0 边界防注入 → Step1 回归集 → Step2 双种子验证 → Step3 晋升"]
        HOLD["Holdout 严格隔离盲测<br/>gold-holdout.jsonl 独立配对 A/B + SHA-256 防篡改复算"]
    end

    FE --> GW
    API_BIZ & API_OAI & API_MCP --> RTR
    API_CTL --> DB & EW & RTR
    RTR --> ORCH
    RTR -->|每次 Canary 回执检测| DB
    ORCH <--> MEM & RAG & SKL
    ORCH --> RT
    RT -->|写入回执/Trace/OTel| DB
    DB -->|P0 / 失败超阈值| RTR
    DB --> FM --> EW --> GATE
    GATE -->|通过则注册新 SHA-256 版本| DB
    GATE -.->|严禁加载 Holdout 真值| HOLD
```

---

## 讲清楚前后端是怎么协同跑起来的

### 1. 前端（`harness_rsi/backend/static/`）

前端故意保持轻量可控，由 FastAPI 直接托管 `index.html`、`app.css`、`app.js`（所有动态 HTML 渲染已做 XSS 转义），按 **4 个职责清晰的 Tab** 组织：
- **Tab 1 · VOC Agent & 回执**：输入真实业务问题（例如“小红书文案写绝对第一合规吗？最近哪个版本电池投诉最多？”），调用 `POST /api/v1/orchestrate`；页面会展示路由出的意图、并行调度的 Subagent、注入的 `SKILL.md`、三级记忆命中数、引用证据 ID 和**唯一回执 ID（`X-Harness-Receipt-Id`）**。用户还可以点 **4 维 Judge 评测**（`POST /api/v1/judge/evaluate`）打分，或直接针对该回执提交人工纠错（`POST /api/v1/feedback`）。
- **Tab 2 · Harness 注册表 & Diff + AAIF Skills**：查看 `v0`、`v1` 等不可变版本状态与 SHA-256 哈希，对比任意两版 **8 个组件** 的 `unified_diff`（`GET /api/v1/harnesses/{v1}/diff/{v2}`），一键全量上线；下方可直接点击每个 **AAIF `SKILL.md` 技能卡片** 逐级展开 Level 2 指令和 Level 3 参考手册，并查看 `POST /mcp` 与 `/v1/responses` 协议接入状态。
- **Tab 3 · 演化任务（SSE）**：选择进化策略（`meta_harness` / `gepa_pareto` / `harness2_ppc`）和基线版本，提交异步进化任务（支持 `Idempotency-Key` 防重提交），通过 `EventSource` 实时接收 `candidate_proposed` / `candidate_accepted` / `candidate_rejected` 进度流，结束后可触发隔离 Holdout 盲测复算（`POST /api/v1/evolution/jobs/{job_id}/evaluate-holdout`）。
- **Tab 4 · 灰度路由 · 熔断 · 回归集**：拖动滑块设置 Canary 灰度流量比例（0–100%）或 Shadow 影子对照（`PUT /api/v1/routing`）；一旦线上 Canary 触发 P0 错误或失败率超标，自动熔断记录会立刻显示在这里；右侧可一键把失败回执和已审批的人工纠错挖掘进持久化回归测试集（`POST /api/v1/regression-suite/mine`）。

### 2. 后端内部两条核心链路

**链路 A：一次用户合规 + VOC 复合提问是怎么处理的？（数据面）**
1. **灰度分流**：`TrafficRouter` 按 `sticky_key` 哈希决定这次请求走 `stable` 还是 `canary` 版本的 8-组件 Harness。
2. **意图识别**：`IntentRouter` 融合 LLM Few-shot（45%）、字符/词元向量相似度（30%）和关键词规则（25%）打分，识别出这是复合问题（`compliance_audit` + `voc_version`）。
3. **加载记忆与技能**：异步并发读取 Redis 中的近期对话（Working Memory）和 Qdrant 中按 **`user_id` 原生过滤** 的历史情景与巩固后的用户画像（Episodic & Profile Memory）；`DynamicSkillLoader` 按 **Level 1 目录 → Level 2 正文** 挑出匹配技能，放到动态 `context`（**不污染 `system prompt` 前缀，保住大模型 KV Prompt Cache**）。
4. **多路并行协同**：`compliance_auditor` 跑混合 RAG（多查询拆解 → Qdrant 稠密向量 + BM25 稀疏检索 → RRF 融合去重）并调 `read_claims` 核对宣传与生效条款；`voc_analyst` 调 `count_posts` / `find_evidence` 统计版本故障。
5. **运行时护栏与记录**：`HarnessAgentRuntime` 在多轮交互超阈值时自动折叠旧工具输出，并在 `final` 交卷前强制用代码核验分母、未知版本桶和证据 ID。结果生成 `Receipt ID` 存入 SQLite WAL；如果是 `canary` 流量，还会立刻触发滑窗熔断检查。

**链路 B：后台是如何“自己进化自己”的？（控制面）**
1. **采集失败证据**：`FailureMiner` 把线上报错回执和人工审核通过的纠错转成回归用例；`TraceFilesystem` 把每轮轨迹写成结构化文件 + 分层摘要 `analysis_overview.md`。
2. **提出修改与假说（AHE 决策声明）**：`EvolutionWorker` 在后台线程池里执行选定策略（`Meta-Harness` 像工程师一样 `grep` 报错轨迹；`GEPA Pareto` 联合优化准确率与 Token 成本；`Harness2 PPC` 无金标对照探测并沉淀经验库 `R`）。每次改动都附带 `prior_attempts`（避免重复踩坑）和可证伪的 `DecisionManifesto`（证据、根因、预期修复、回归风险）。
3. **4 道安全门禁（`HarnessGate`）**：
   - **Step 0 (`boundary_guard`)**：先做静态体检——禁止修改白名单外组件、禁止把测试集 ID（`SYN-*`）或提示词注入写进 Harness、校验所有路由/RAG 数值边界；同一哈希的重复候选直接去重跳过。
   - **Step 1 (`regression_suite`)**：必须跑通全部历史错题回归集，**零退步、零新 P0**。
   - **Step 2 (`validation_confirm`)**：用两个不同随机种子在验证集上配对复核，并验证是否满足 AHE **翻转归因**（预期修好的题确实 `fail → pass`）。
   - **Step 3 (`suite_promotion`)**：把这次新修好的题自动晋升进永久回归集，防止未来倒退。
4. **严格 Holdout 盲测**：整个进化过程和 `TraceFilesystem` **物理禁止读取 `gold-holdout.jsonl`**；只有最终发布前才由 `evaluate_holdout` / `verify_holdout_run` 打开盲测集做双盲 A/B 并做 SHA-256 防篡改校验。

---

## 对标 2026 热门 GitHub Agent 实践：我们吸收了什么、清理了什么？

本项目深度对标 2026 年 GitHub 上最受关注的 Agent 与 Harness 工程项目，落地的核心机制如下：

| 对标的 2026 热门 GitHub 仓库 | 核心工程实践 | 本项目的落地实现 |
|---|---|---|
| [**Human-Agent-Society/reef**](https://github.com/Human-Agent-Society/reef) | 控制面/数据面分离、Receipt 回执、OpenAI **Responses API**、文件树导出、GEPA Pareto | [`harness_rsi/backend/`](harness_rsi/backend/) · `POST /v1/responses` · `GET /api/v1/harnesses/{v}/files` · [`gepa.py`](harness_rsi/evolution/gepa.py) |
| [**china-qijizhifeng/agentic-harness-engineering**](https://github.com/china-qijizhifeng/agentic-harness-engineering) | AHE 三层可观测性：分层轨迹摘要、`DecisionManifesto`、下轮**翻转归因（Flip Attribution）** | [`traces.py`](harness_rsi/traces.py) (`analysis_overview.md`) · [`models.py`](harness_rsi/models.py) (`DecisionManifesto`) · [`evolution/base.py`](harness_rsi/evolution/base.py) |
| [**stanford-iris-lab/meta-harness**](https://github.com/stanford-iris-lab/meta-harness) | 基于文件系统的 Trace Archive（`list`/`grep`/`read`/`compare`）与祖先分支诊断 | [`traces.py`](harness_rsi/traces.py) · [`meta_harness.py`](harness_rsi/evolution/meta_harness.py) |
| [**google-research/harness2**](https://github.com/google-research/harness2) | 无金标对照式 Propose–Probe–Compose 与持久化经验库 `R` | [`harness2.py`](harness_rsi/evolution/harness2.py) (`meta.json` 独立索引持久化) |
| [**A-EVO-Lab/a-evolve**](https://github.com/A-EVO-Lab/a-evolve) | 可插拔 `EvolutionStrategy` / `EvolutionEngine` 协议解耦工作区与不可变发布件 | [`evolution/base.py`](harness_rsi/evolution/base.py) |
| [**neosigmaai/auto-harness**](https://github.com/neosigmaai/auto-harness) | 4-Step 回归安全门禁 + 线上失败挖掘机 + 自动用例晋升 | [`gating.py`](harness_rsi/gating.py) · [`FailureMiner`](harness_rsi/traces.py) |
| [**langchain-ai/deepagents**](https://github.com/langchain-ai/deepagents) | 精简 Harness 原则、KV-Cache 静态系统前缀不漂移、超轮工具观察压缩 | [`runtime.py`](harness_rsi/runtime.py) · [`orchestrator.py`](harness_rsi/orchestrator.py) |
| [**agentskills/agentskills**](https://github.com/agentskills/agentskills) | Linux 基金会 AAIF 开放目录标准 `SKILL.md` + **三级渐进式披露** | [`skills.py`](harness_rsi/skills.py) · [`skills_library/`](harness_rsi/skills_library/) |
| [**modelcontextprotocol/python-sdk**](https://github.com/modelcontextprotocol/python-sdk) | MCP JSON-RPC 2.0（`2025-11-25` 规范）暴露只读工具与技能/配置资源 | [`backend/mcp.py`](harness_rsi/backend/mcp.py) (`POST /mcp`) |
| [**mem0ai/mem0**](https://github.com/mem0ai/mem0) | 原生按 `user_id` 租户过滤、多信号融合检索与同维度用户画像合并 | [`memory.py`](harness_rsi/memory.py) |

### 本次审计查明并修正的过时设计 / 工程隐患

1. **清理幽灵依赖与陈旧默认配置**：移除了 `pyproject.toml` 中声明却从未导入的框架包，避免“伪框架依赖”；默认 OpenAI 模型从上代小模型升级为 `gpt-4.1-mini`（并同步单价与严格 `json_schema` Structured Outputs 校验，遇到不兼容上游自动降级回 `json_object`）。
2. **修复破坏 LLM KV Prompt Cache 的设计**：过去 `orchestrator.py` 每轮用 `model_copy` 往静态 `solver_prompt` 后拼接动态技能、`providers.py` 往 `messages[0]` 追加 Schema，导致命中不了前缀缓存。现在统一将动态技能、记忆摘要和 Schema 提示后移至用户消息侧，并在 `ExecutionTrace` 与 `/metrics` 记录 `cached_prompt_tokens` 与 OpenTelemetry `gen_ai.*` 语义属性。
3. **补齐超长轮次上下文压缩与 Qdrant 租户隔离**：在 `runtime.py` 真正落地 `compact_history_after_turns`（超过轮次阈值时将旧工具返回折叠成保留 ID 与计数的摘要）；在 `memory.py` 改用 Qdrant 原生 `Filter(must=[FieldCondition(key="user_id", ...)])` 替代“全表召回后再过滤”的跨租户挤出隐患，并按 `(user_id, primary_intent)` 合并更新用户画像。
4. **修复多处逻辑与文档一致性 Bug**：统一将旧版组件数表述与界面文案全面对齐为 **8-组件 `HarnessTree`**；修复 `Harness2` `INDEX.md` 覆盖历史行指标的 Bug 与 `db.py` 空字典结果判断 Bug；把 `/api/v1/orchestrate` 接入真实 `status`、`p0_error` 上报与金丝雀熔断器。

---

## 代码目录导航（人话版）

```text
Marketing-RSI/
├── AGENTS.md                        # 给编码 Agent 看的仓库规范与 Holdout 隔离边界
├── harness_rsi/                     # v2 核心代码包
│   ├── models.py                    # 8-组件 HarnessTree、DecisionManifesto、ExecutionTrace 数据模型
│   ├── seed.py                      # v0 初始基线 Harness 构建器
│   ├── runtime.py                   # 单 Case 执行循环：静态前缀 + 上下文压缩 + 确定性护栏 + OTel 属性
│   ├── intent.py                    # 三路融合意图路由（LLM + 哈希向量 + 关键词规则）
│   ├── rag.py                       # Qdrant 稠密向量 + BM25 稀疏检索 + RRF 融合 + 哈希去重
│   ├── memory.py                    # Redis 短期记忆 + Qdrant 原生过滤情景/画像记忆
│   ├── skills.py & skills_library/  # AAIF SKILL.md 目录标准加载器与 3 级渐进式披露
│   ├── orchestrator.py              # 多智能体并行协同（合规审校 / VOC 归因 / 高危人工升级）
│   ├── judge.py                     # 4 维度 LLM-as-Judge 质量评分器
│   ├── providers.py                 # 统一模型网关：Replay（离线确定性）/ Ollama / OpenAI Structured Outputs
│   ├── traces.py                    # TraceFilesystem 轨迹文件系统（含 analysis_overview.md）与 FailureMiner
│   ├── gating.py                    # 4-Step Auto-Harness 安全与回归门禁
│   ├── holdout.py                   # 独立盲测评估与 SHA-256 防篡改复算验证
│   ├── cli.py                       # `harness-rsi` 命令行入口
│   ├── evolution/                   # 3 种可插拔进化策略（meta_harness / gepa_pareto / harness2_ppc）
│   └── backend/                     # FastAPI 控制面 & 数据面、MCP、SQLite WAL、Prometheus 指标、前端 Console
├── medicalrsi/                      # 保留的原医疗 RSI 模块及营销基准数据/工具/评分契约
├── configs/harness_rsi.yaml         # 模型、预算、门禁与熔断器默认配置
├── docker-compose.yml               # Redis + Qdrant + harness-server 一键容器编排
└── tests/                           # 完整单元与端到端测试（marketing + harness_rsi）
```

---

## 核心 API 速查表

| 分层 | 接口 | 说明 |
|---|---|---|
| **Multi-Agent & Skills** | `POST /api/v1/orchestrate` · `GET /api/v1/skills` · `GET /api/v1/skills/{id}` · `GET .../references/{ref}` · `GET /api/v1/memory/{session_id}` | 三路意图路由 + 混合 RAG + AAIF Skills 3 级渐进式披露 + 三级记忆 + 金丝雀熔断 |
| **标准 AI 协议网关** | `POST /v1/responses` · `POST /v1/chat/completions` · `POST /mcp` | OpenAI Responses API、Chat Completions 兼容网关、MCP JSON-RPC 2.0（Tools & Resources） |
| **数据面诊断 & 评测** | `POST /api/v1/diagnose` · `POST /api/v1/chat` · `POST /api/v1/judge/evaluate` | 返回 `X-Harness-Receipt-Id`、`X-Harness-Version`、`X-Harness-Route-Bucket` 及 4D 评分 |
| **8-组件注册表** | `GET /api/v1/harnesses` · `GET .../files` · `GET .../{v1}/diff/{v2}` · `POST /promote` · `POST /rollback` | SHA-256 不可变版本管理、明文文件树导出、组件级 Diff、原子上下线与回滚 |
| **灰度路由与熔断** | `GET/PUT /api/v1/routing` · `GET /api/v1/circuit-breaker/events` | 确定性灰度分流、Shadow 对照、P0/失败率超阈值自动熔断 |
| **演化闭环与挖掘** | `POST /api/v1/evolution/jobs` (`Idempotency-Key`) · `GET /.../events` · `POST /.../evaluate-holdout` · `POST /api/v1/feedback` · `POST /api/v1/regression-suite/mine` | 异步演化任务、SSE 实时日志、隔离 Holdout 盲测、人工纠错审核与失败样本挖掘 |
| **健康检查与观测** | `GET /healthz` · `GET /readyz` · `GET /metrics` | 探针（含 8-组件 / Skills / MCP 状态）与 Prometheus 指标（含 `harness_cached_tokens_total`） |

---

## 3 分钟快速跑起来

### 1. 创建环境并安装依赖（Python 3.12，推荐 `uv` 或原生 `venv`）

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[marketing,backend,dev]"
# 若未安装 uv，可用：python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[marketing,backend,dev]"
```

### 2. 零 API Key 跑通完整离线 CLI 闭环

```bash
# 1. 生成 20 组 60 题合成 VOC 数据集并导出 v0 基线 8-组件 Harness
harness-rsi init-demo --dataset data/harness_demo/synthetic-v1 --workspace runs/harness_demo/v0_harness

# 2. 运行任意一种进化策略（meta_harness / gepa_pareto / harness2_ppc）
harness-rsi evolve --strategy gepa_pareto --dataset data/harness_demo/synthetic-v1 --out runs/harness_demo/gepa_run --provider replay

# 3. 打开隔离 Holdout 集做配对 A/B 评测，并执行防篡改复算校验
harness-rsi evaluate --run-dir runs/harness_demo/gepa_run --dataset data/harness_demo/synthetic-v1 --provider replay
harness-rsi verify --run-dir runs/harness_demo/gepa_run --dataset data/harness_demo/synthetic-v1

# 4. 查看 v0 与演化后 Harness 的 8-组件 Diff
harness-rsi diff --left runs/harness_demo/v0_harness --right runs/harness_demo/gepa_run/frozen_harness
```

### 3. 启动前后端控制台（以及接入真实大模型 / Docker）

```bash
# 离线演示模式（自动启用 fakeredis + Qdrant 内存库 + ReplayProvider）
harness-server --host 127.0.0.1 --port 8000 --provider replay

# 如需连接真实 OpenAI 兼容模型（OpenAI gpt-4.1-mini / DeepSeek / vLLM）：
# export HARNESS_LLM_BASE_URL="https://api.openai.com/v1"
# export HARNESS_LLM_API_KEY="sk-..."
# export HARNESS_LLM_MODEL="gpt-4.1-mini"
# harness-server --host 127.0.0.1 --port 8000 --provider openai

# 或使用 Docker Compose 一键拉起 Redis + Qdrant + harness-server：
# docker compose up --build
```

启动后访问 `http://127.0.0.1:8000/` 即可打开 **Harness RSI Control Console**。

---

## 本地离线实测结果（Deterministic Replay）

在合成 VOC 基准（20 组 60 题：Feedback 18 / Validation 12 / Holdout 30）上，开启确定性回放验证工程链路：

| 进化策略 | Holdout 基线 (v0) | Holdout 进化后 | 失败题数 / P0 错误 | Token 变化 | 机制验证重点 |
|---|---:|---:|---:|---:|---|
| `meta_harness` | 26/30 (86.7%) | **30/30 (100%)** | 4 → **0** / P0: 0 → **0** | +2.53% | 通过 `TraceFilesystem` + `analysis_overview.md` 定位 `wrong_count` / `wrong_bucket` 并启用护栏 |
| `gepa_pareto` | 26/30 (86.7%) | **30/30 (100%)** | 4 → **0** / P0: 0 → **0** | **-48.61%** | 4 维 Pareto 前沿联合优化准确率与上下文压缩 |
| `harness2_ppc` | 26/30 (86.7%) | **30/30 (100%)** | 4 → **0** / P0: 0 → **0** | +5.09% | 无金标对照分支探测 + 写入持久化经验库 `R`（2 条经验） |

> [!NOTE]
> 以上数字由离线 `ReplayProvider` 确定性回放测得，用于验证 8-组件演化引擎、4-Step 门禁与 SHA-256 防篡改复算链路；接入真实业务数据集与 LLM API 后请重新执行 `evaluate` 与 `verify`。

---

## 代码检查与测试

```bash
ruff check harness_rsi tests/harness_rsi
pytest tests/marketing tests/harness_rsi -v
```
