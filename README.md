<h1 align="center">Marketing-RSI</h1>

<p align="center">
  <a href="LICENSE"><img alt="License MIT" src="https://img.shields.io/badge/License-MIT-586D8A"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-586D8A">
  <img alt="Harness" src="https://img.shields.io/badge/Architecture-8--Component%20Harness%20RSI-22c55e">
  <img alt="Protocols" src="https://img.shields.io/badge/Protocols-OpenAI%20Responses%20%2B%20MCP%20%2B%20AAIF%20SKILL.md-0284c7">
</p>

<p align="center">
  <strong>面向营销内容创作、广告合规审校与社媒 VOC 归因的多智能体 Harness 工程框架</strong><br/>
  将提示词、工具约束、作业流程、确定性护栏、上下文压缩策略、经验库、路由策略与检索参数解耦为可版本化演进的 8-组件 <code>HarnessTree</code>，结合实时产品快照、评论区舆情挖掘与安全门禁实现闭环自进化。
</p>

---

## 目录

- [核心能力](#核心能力)
- [系统架构](#系统架构)
- [8-组件 HarnessTree 结构](#8-组件-harnesstree-结构)
- [关键工作流](#关键工作流)
- [目录结构](#目录结构)
- [核心接口速览](#核心接口速览)
- [快速开始](#快速开始)
- [代码检查与测试](#代码检查与测试)

---

## 核心能力

### 1. 3C 硬件小红书文案生成与实时规格防漂移
- **飞书/长文规格快照（`ProductSpecSnapshot`）**：按行与章节解析非结构化产品文档为带版本号（`revision`）与审批状态的规格快照，明确区分 `approved`（可引用参数及必备生效条件）、`pending_do_not_publish`（未发布功能，禁止提前承诺）与 `deprecated_claims`（已下线/禁用口径），并自动剥离 `（违规原因：…）` / `（需注明…）` 等内部校对语与来源 URL 行。
- **变更差异与漂移测试挖掘（`SpecDiff`）**：产品文档迭代后自动对比新旧版本差异，生成 `spec_drift` 回归测试用例并热更新 Qdrant + BM25 索引，避免旧话术残留或参数前提条件丢失。
- **创作与确定性护栏闭环（`CopywritingEngine`）**：静态前缀与分析型 `solver_prompt` 解耦（仅保留文案职责与按 `product_id` 隔离的经验记忆），对 RAG 证据与 `snapshot`/`VOC`/`Hit` 做去重瘦身；输出前校验广告法绝对词（放行「第一次/第一步」等序数词）、过期口径、未上线功能、必备前提、`internal_meta_leak`（防校对语泄漏）与 `≤ 20` 字标题上限，未通过时自动附带违规明细触发重写并记录 `GuardrailIntervention`。
- **历史笔记冷启动导入**：支持通过 CSV / JSON 导入历史 `Hit`（爆款）与 `Flop`（低互动）笔记及人工归因诊断，`Hit` 样本进入混合 RAG 风格参考库，`Hit vs Flop` 配对用于偏好评测锚点。

### 2. 绑定产品的评论区 & 搜索 VOC 挖掘
- **产品监控配置（`ProductWatchlist`）**：为指定 `product_id` 绑定官方号、监测笔记列表、搜索关键词、Cron 周期与连接器类型（内置离线仿真连接器与本地 Playwright / MediaCrawler 导出文件适配器）。
- **脱敏清洗与降噪**：接入快照时自动剥离 `xsec_token` 等会话跟踪参数，按内容 SHA-256 去重，过滤纯表情/刷屏、抽奖/获奖公告、闲置二手帖及无产品实质内容的纯明星应援评论。
- **舆情洞察与负反馈回流（`CommentVOCMiner`）**：精准聚类 3C 硬件与 AI PC 痛点（品控故障与售后保修、SKU 选配与显卡屏幕、涨价溢价与国补价差、风扇噪音与散热、电源重量与便携取舍、机型适配、能量值额度等）为 `LiveVOCInsight`；按点赞数与多样性上限挖掘高热“打脸/翻车反馈”（`backfire_claims`）自动沉淀为 `voc_backfire` 回归用例。

### 3. 内容合规审校与社媒 VOC 归因
- **三路意图识别（`IntentRouter`）**：融合结构化 LLM 分类、字符 n-gram 哈希向量相似度与规则关键词匹配，支持复合意图并行调度（例如同一请求内并行完成合规审校 + VOC 版本归因）及 P0 高危事件转人工升级。
- **确定性分析与只读工具**：针对社媒趋势（`trend`）、版本归因（`version`）和条款一致性（`claim`）提供只读 SQLite 工具（`count_posts` / `find_evidence` / `read_claims`），在 `final` 提交前强制校验证据 ID 真实性、分母规范去重与 `unknown` 版本桶分离。
- **混合检索与三级记忆**：
  - `HybridRAGEngine`：多查询拆解 → Qdrant 稠密向量 + BM25 稀疏检索并行召回 → RRF 融合 → SHA-256 去重 → 词元重排。
  - `ThreeTierMemory`：异步 Redis 短期会话记忆 + Qdrant 按 `user_id` 原生 `Filter` 隔离的情景记忆与去重合并用户画像。

### 4. Harness 闭环自进化与多维安全门禁
- **2 种可插拔进化策略**：
  - `copywriting_evo`：面向 3C 文案创作，仅按 `product_id` 隔离向 `experience_memory` 提炼可复用的写作风格、反 Flop 与人工审稿偏好条目（不改动全局 `sop_skill` / `rag_policy` / `context_policy`），由 **硬合规红线（100% 通过）+ 位置交换双盲 Pairwise Judge** 把关。
  - `harness2_ppc`：无金标对照式 Propose–Probe–Compose 探测，并跨轮持久化经验库 `R`。
- **可证伪决策声明与严格 Holdout 隔离**：每次候选变更附带 `DecisionManifesto` 并做下轮翻转归因（Flip Attribution）；演化与在线服务物理屏蔽 `gold-holdout.jsonl`，仅在独立离线 `evaluate` / `verify` 阶段执行配对 A/B 与 SHA-256 防篡改复算。

### 5. 生产级协议网关、KV-Cache 优化与灰度治理
- **多模型后端与 DeepSeek 预设**：原生支持 OpenAI 兼容协议（内置 DeepSeek `configs/deepseek.yaml` 与 `gpt-4.1-mini` 配置）、Ollama 本地模型及零外部依赖 `ReplayProvider`；严格 `json_schema` 结构化输出优先并在不兼容上游自动降级 `json_object`。
- **KV-Cache 静态前缀与上下文压缩**：`messages[0]` 严格由不可变 `HarnessTree` 生成（文案链路已与分析型 `solver_prompt` 解耦），每轮动态技能、记忆、实时产品快照与 VOC 痛点统一经 `dynamic_context` 在用户侧注入，避免前缀缓存失效；工具观察超过 `compact_history_after_turns` 时自动折叠历史轮次并记录 `cached_prompt_tokens` 与 OpenTelemetry `gen_ai.*` 属性。
- **标准协议与控制面控制台**：暴露 `POST /v1/responses`（OpenAI Responses API）、`POST /v1/chat/completions`、`POST /mcp`（MCP JSON-RPC 2.0 `2025-11-25`）、AAIF `SKILL.md` 三级渐进式披露接口、SQLite WAL 持久化、一致性哈希金丝雀灰度路由、自动熔断回滚、Prometheus `/metrics` 及内置 4-Tab Web 控制台。

---

## 系统架构

```mermaid
flowchart TB
    subgraph Clients["接入层 (Web Console · OpenAI SDK · MCP Client · CLI)"]
        UI["4-Tab Control Console (HTML/JS)"]
        OAI["/v1/responses & /v1/chat/completions"]
        MCP["POST /mcp (JSON-RPC 2.0)"]
        CLI["harness-rsi CLI"]
    end

    subgraph DataPlane["数据面 (FastAPI + Multi-Agent + Runtime)"]
        RTR["TrafficRouter + 熔断器<br/>Sticky Hash: Stable / Canary / Shadow"]
        INT["3-Way IntentRouter<br/>创作 · 改写 · 合规 · VOC · 转人工"]
        ORCH["MultiAgentOrchestrator"]
        CW["CopywritingEngine<br/>结构化草稿 + 3C 护栏重写闭环"]
        RT["HarnessAgentRuntime<br/>KV-Cache 静态前缀 + 超轮折叠 + OTel"]
        CTX["上下文与检索底座<br/>Hybrid RAG (Qdrant+BM25) · 3-Tier Memory · AAIF SKILL.md"]
    end

    subgraph Knowledge["产品知识与 VOC 采集"]
        SPEC["ProductSpecSnapshot & SpecDiff<br/>飞书长文抽取 · 历史 Hit/Flop 导入"]
        VOC["ProductWatchlist & CommentVOCMiner<br/>去重脱敏 · 痛点聚类 · 打脸负反馈"]
    end

    subgraph ControlPlane["控制面 (SQLite WAL + Async Worker)"]
        DB["ControlPlaneDB<br/>版本 · 回执 · 反馈 · 回归集 · 产品/VOC"]
        REG["HarnessRegistry<br/>8-组件 SHA-256 不可变版本 & Diff"]
        EW["EvolutionWorker (asyncio + SSE)<br/>copywriting_evo / harness2_ppc"]
        GATE["Safety Gate<br/>Step0 边界校验 · 硬合规/回归集 · 双种子/Pairwise Judge"]
        HOLD["Holdout Verifier<br/>隔离盲测 A/B + Bootstrap CI + SHA-256 校验"]
    end

    Clients --> RTR --> INT --> ORCH
    ORCH <--> CTX
    ORCH --> CW & RT
    SPEC & VOC --> CTX & DB
    CW & RT -->|Receipts / Traces / P0| DB
    DB -->|Canary 异常率超阈值| RTR
    DB --> EW --> GATE --> REG --> RTR
    CLI --> EW & HOLD
```

---

## 8-组件 `HarnessTree` 结构

每版 Harness 以不可变 SHA-256 快照存储在以下 8 个规范文件中，支持组件级 `unified_diff` 与白名单边界校验：

| # | 文件路径 | 职责说明 |
|---|---|---|
| 1 | `prompts/solver_system.md` | 核心系统提示词与输出契约（保持 KV-Cache 静态前缀稳定） |
| 2 | `tool_guidance/tools.yaml` | 工具调用约束与参数规范（`count_posts` / `find_evidence` / `read_claims`） |
| 3 | `skills/sop.json` | JSON Schema 校验的结构化作业流程与写作/核查约束（`sop_skill`） |
| 4 | `guardrails/verifiers.yaml` | 运行时确定性护栏开关（前提条件保护、分母去重、证据绑定、最大重试次数） |
| 5 | `context/policy.yaml` | 观察字符上限、检索 Top-K 及超轮上下文折叠阈值（`compact_history_after_turns`） |
| 6 | `memory/experience_library.jsonl` | 经门禁验证的 `ExperienceEntry` 经验库 `R`（`cue` → `lesson` + 证据追溯） |
| 7 | `routing/intent_policy.yaml` | 三路意图融合权重、复合意图阈值与高危升级关键词 |
| 8 | `rag/policy.yaml` | 多查询拆解数、稠密向量 / BM25 权重、RRF 参数与重排截断数 |

---

## 关键工作流

### 在线服务链路（创作 / 审校 / 归因）
1. **灰度分流**：`TrafficRouter` 按 `sticky_key` 将请求路由至 `stable` 或 `canary` 版本（可选 `shadow` 旁路镜像）。
2. **上下文装配**：`IntentRouter` 识别请求意图；若为小红书创作或改写，并发加载最新 `ProductSpecSnapshot`（含 `approved` 参数与 `deprecated_claims`）、混合 RAG 召回的 `Hit` 参考与法规文档、`LiveVOCInsight` 近期评论痛点、AAIF `SKILL.md` 及三级记忆。
3. **护栏校验与重写**：`CopywritingEngine` 或 `HarnessAgentRuntime` 在输出前执行确定性规则校验（违禁绝对词、过期口径、未上线功能、必备机型/测试前提、标题与标签格式、证据引用真实性），不通过则附具体错误原因自动重试修正。
4. **回执审计与自动熔断**：每次请求生成唯一 `X-Harness-Receipt-Id` 写入 SQLite WAL；`canary` 流量一旦在滑动窗口内触发 P0 错误或失败率超阈值，熔断器自动将 `canary_weight` 重置为 `0` 并切回 `stable`。

### 离线自进化链路（反馈 / 评论 / 文档变更驱动）
1. **失败与反馈挖掘**：收集两类信号——产品文档改版产出的 `spec_drift` 用例、评论区采集挖掘的 `voc_backfire` 负反馈，以及控制面人工审核通过的 `feedback` 与线上失败回执。
2. **候选生成与决策声明**：`EvolutionWorker` 在后台线程池运行选定策略，生成 `HarnessPatch` 与 `DecisionManifesto`，先经 Step 0 静态安全扫描（白名单组件、防提示词注入、防数据泄漏、策略数值边界检查）及哈希去重。
3. **安全门禁与灰度发布**：
   - 分析/诊断任务走 4-Step 门禁（回归集零退步 → 双种子验证 + AHE 翻转归因 → 自动晋升回归集）；
   - 3C 文案创作（`copywriting_evo`）走双层门禁（100% 通过硬合规/参数护栏 → 位置交换双盲 Pairwise Judge 胜出）。
   门禁通过后注册新版本，并支持自动全量或按比例灰度放量。

---

## 目录结构

```text
Marketing-RSI/
├── AGENTS.md                        # 仓库开发约束（Holdout 隔离、KV-Cache 前缀、AAIF Skills 规范）
├── configs/
│   ├── harness_rsi.yaml             # 默认运行配置（Ollama / OpenAI gpt-4.1-mini / 门禁与熔断阈值）
│   └── deepseek.yaml                # DeepSeek OpenAI-compatible 预设配置
├── harness_rsi/
│   ├── models.py                    # 8-组件 HarnessTree、DecisionManifesto、ExecutionTrace 模型
│   ├── seed.py                      # v0 基线 Harness 构建器
│   ├── products.py                  # ProductSpecSnapshot、飞书长文解析器、SpecDiff、历史笔记导入
│   ├── voc_crawler.py               # ProductWatchlist、URL 脱敏清洗、CommentVOCMiner、连接器
│   ├── copywriting.py               # 3C 小红书 CopywritingEngine 与确定性合规/条件重写护栏
│   ├── runtime.py                   # 单 Case 运行时循环、超轮上下文折叠、确定性核验与 OTel 属性
│   ├── intent.py                    # 三路融合意图识别器（含创作/改写/合规/VOC/升级）
│   ├── rag.py                       # Qdrant + BM25 混合 RAG（支持产品文档/Hit笔记/VOC 热索引）
│   ├── memory.py                    # Redis 短期记忆 + Qdrant 原生租户过滤情景与画像记忆
│   ├── skills.py & skills_library/  # AAIF SKILL.md 加载器（3 级披露）与 4 个内置技能包
│   ├── orchestrator.py              # MultiAgentOrchestrator（创作/审校/VOC/升级编排）
│   ├── judge.py                     # 4D LLM-as-Judge 与位置交换双盲 Pairwise 裁判
│   ├── providers.py                 # Replay / Ollama / OpenAI-compatible (DeepSeek/OpenAI/vLLM) 网关
│   ├── traces.py                    # TraceFilesystem（含 analysis_overview.md）与 FailureMiner
│   ├── gating.py                    # Step 0-3 门禁与 3C 创作双层门禁
│   ├── holdout.py                   # 隔离 Holdout 配对 A/B 评估与 SHA-256 防篡改校验
│   ├── evolution/                   # copywriting_evo (产品级经验提炼) / harness2_ppc
│   └── backend/                     # FastAPI 控制面与数据面、MCP 服务、SQLite WAL、Prometheus、Web Console
├── medicalrsi/                      # 底层营销基准数据集生成器、只读 SQLite 工具与客观评分契约
├── data/
│   ├── legion_y9000p/               # 联想拯救者 Y9000P 2026 规格文档、369 条 VOC、11 篇 Hit/Flop 笔记与校验脚本
│   └── tianxi_ai/                   # 联想天禧 AI 4.5 规格文档、175 条 VOC、10 篇 Hit/Flop 笔记与校验脚本
├── docs/architecture/               # 架构参考与设计细节说明
├── docker-compose.yml               # Redis + Qdrant + harness-server 容器编排
└── tests/                           # marketing 契约测试 + harness_rsi 单元与端到端测试
```

---

## 核心接口速览

| 模块 | HTTP / RPC 接口 | 用途 |
|---|---|---|
| **3C 产品与规格快照** | `GET/POST /api/v1/products` · `GET/POST /api/v1/products/{id}/spec` | 注册产品；上传飞书长文生成快照、计算 `SpecDiff`、挖掘 `spec_drift` 用例并热更新 RAG |
| **历史笔记与 VOC 监控** | `POST /api/v1/products/{id}/notes/import` · `GET/PUT .../watchlist` · `POST .../snapshots/ingest` · `POST .../watchlist/run` · `GET .../voc-insights` | 批量导入 Hit/Flop CSV/JSON；配置产品监控规则；推送或拉取清洗后的评论/搜索快照并挖掘痛点与打脸样本 |
| **文案创作 & 协同编排** | `POST /api/v1/copywrite` · `POST /api/v1/orchestrate` | 小红书 3C 文案生成与自动护栏重写；多智能体复合问答与高危升级 |
| **质量评测** | `POST /api/v1/judge/evaluate` · `POST /api/v1/judge/pairwise` | 单条回执 4D 评分；两版文案位置交换 Pairwise 盲测对比 |
| **标准 AI 协议网关** | `POST /v1/responses` · `POST /v1/chat/completions` · `POST /mcp` | OpenAI Responses / Chat Completions 兼容接口；MCP Streamable HTTP (`2025-11-25`) |
| **Harness 注册与演化** | `GET /api/v1/harnesses` · `GET .../files` · `GET .../{v1}/diff/{v2}` · `POST /promote` · `POST /rollback` · `POST /api/v1/evolution/jobs` (`SSE`) | SHA-256 不可变版本管理、文件树导出、组件 Diff、异步进化与 Holdout 复算 |
| **灰度路由、反馈与观测** | `GET/PUT /api/v1/routing` · `GET /api/v1/circuit-breaker/events` · `POST /api/v1/feedback` · `GET /api/v1/skills` · `GET /readyz` · `GET /metrics` | 一致性哈希灰度配置、熔断审计、人工纠错审核、AAIF Skills 3 级查看与 Prometheus 指标 |

---

## 快速开始

### 1. 安装依赖（Python 3.12）

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[marketing,backend,dev]"
```

> 若未安装 `uv`，可使用标准 `python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[marketing,backend,dev]"`。

### 2. 启动控制台（离线 Replay 模式 vs DeepSeek 实测模式）

```bash
# 模式 A：零外部依赖离线演示（fakeredis + Qdrant 内存库 + ReplayProvider，内置联想天禧 AI 示例产品与笔记）
harness-server --host 127.0.0.1 --port 8000 --provider replay

# 模式 B：接入 DeepSeek OpenAI 兼容接口
export DEEPSEEK_API_KEY="sk-your-deepseek-key"
harness-server --config configs/deepseek.yaml --provider openai --host 127.0.0.1 --port 8000

# 模式 C：接入任意 OpenAI 兼容服务（OpenAI / vLLM / OneAPI）
export HARNESS_LLM_BASE_URL="https://api.openai.com/v1"
export HARNESS_LLM_API_KEY="sk-..."
export HARNESS_LLM_MODEL="gpt-4.1-mini"
harness-server --config configs/harness_rsi.yaml --provider openai --host 127.0.0.1 --port 8000
```

启动后访问 `http://127.0.0.1:8000/` 打开 Web 控制台。

### 3. 使用 Docker Compose 部署

```bash
export HARNESS_LLM_API_KEY="sk-..."
export HARNESS_LLM_BASE_URL="https://api.deepseek.com/v1"
export HARNESS_LLM_MODEL="deepseek-chat"
docker compose up --build
```

### 4. 示例数据集（脱敏小红书 VOC & Hit/Flop 样本）

仓库内置两组已完成 URL 脱敏（剥离 `xsec_token` 等追踪参数）的产品实测数据，可直接用于回归测试或导入本地控制台：

- `data/legion_y9000p/`：联想拯救者 Y9000P 2026 规格文档（`legion_y9000p_feishu_spec.md`）、369 条 VOC（`y9000p_xhs_voc.jsonl`）、11 篇 Hit/Flop 笔记（`y9000p_xhs_hit_flop_notes.jsonl`）与采集校验脚本。
- `data/tianxi_ai/`：联想天禧 AI 4.5 规格文档（`tianxi_ai_4.5_feishu_spec.md`）、175 条 VOC（`xhs_nov_2026_voc.jsonl`）、10 篇 Hit/Flop 笔记（`xhs_nov_2026_hit_flop_notes.jsonl`）与采集校验脚本。

```bash
python data/legion_y9000p/local_xhs_bundle_y9000p.py validate \
  --voc data/legion_y9000p/y9000p_xhs_voc.jsonl \
  --notes data/legion_y9000p/y9000p_xhs_hit_flop_notes.jsonl
```

### 5. CLI 离线演化与 Holdout 防篡改验证

```bash
# 生成合成 VOC 基准数据集与 v0 基线 8-组件工作区
harness-rsi init-demo --dataset data/harness_demo/synthetic-v1 --workspace runs/harness_demo/v0_harness

# 运行离线进化（默认 harness2_ppc）
harness-rsi evolve --strategy harness2_ppc --dataset data/harness_demo/synthetic-v1 --out runs/harness_demo/h2_run --provider replay

# 隔离 Holdout 配对 A/B 评估与 SHA-256 复算校验
harness-rsi evaluate --run-dir runs/harness_demo/h2_run --dataset data/harness_demo/synthetic-v1 --provider replay
harness-rsi verify --run-dir runs/harness_demo/h2_run --dataset data/harness_demo/synthetic-v1

# 查看组件级 unified diff
harness-rsi diff --left runs/harness_demo/v0_harness --right runs/harness_demo/h2_run/frozen_harness
```

---

## 代码检查与测试

```bash
ruff check harness_rsi tests/harness_rsi
pytest tests/marketing tests/harness_rsi -v
```

当前离线回归套件全部 38 项测试通过（覆盖 `tests/marketing/` 契约与指标评分测试，`tests/harness_rsi/` 覆盖 3C 文案解耦前缀与护栏重写、飞书长文解析防校对语泄漏与 `SpecDiff`、真实数据集评论/搜索 VOC 降噪与痛点/反噬挖掘、产品级隔离经验库、`copywriting_evo` 与 `harness2_ppc`、无偏置 Pairwise Judge、8-组件门禁、Holdout 隔离防篡改、AAIF Skills、KV-Cache 静态前缀与 MCP/Responses API）。
