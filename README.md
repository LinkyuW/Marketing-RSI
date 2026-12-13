<h1 align="center">Marketing-RSI v2 · 内容合规审校与 VOC 客诉归因协同 Agent</h1>

<p align="center">
  <a href="LICENSE"><img alt="License MIT" src="https://img.shields.io/badge/License-MIT-586D8A"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-586D8A">
  <img alt="Stack" src="https://img.shields.io/badge/Stack-FastAPI%20%2B%20Qdrant%20%2B%20Redis%20%2B%20PydanticAI-0284c7">
  <img alt="Zero LoRA" src="https://img.shields.io/badge/RSI-8--Component%20Harness%20(Zero%20LoRA)-22c55e">
</p>

<p align="center">
  <strong>企业级内容合规审校 &amp; VOC 归因 Multi-Agent · 8-组件可演化 Harness · Qdrant+BM25 混合 RAG · Redis 三级记忆 · 4D LLM-as-Judge</strong>
</p>

Marketing-RSI v2 已全面升级为面向高合规要求场景的 **内容合规审校与 VOC 客诉归因协同 Agent 平台**。系统彻底移除了过时技术栈（营销 LoRA/PEFT、`setuptools`、`ThreadingHTTPServer`、`requests`），替换为 2026 年主流开源技术栈（**`Hatchling` + `FastAPI` + `Pydantic AI` + `Qdrant` + `BM25` + `Redis Async` + `SSE-Starlette`**），并将三路意图路由、混合 RAG 策略、动态 Skills、确定性护栏与 4 维 LLM-as-Judge 统一纳入 **8-组件 Harness RSI** 闭环演化体系。

> [!NOTE]
> 项目起源于 [MedicalRSI](https://github.com/REAL-Lab-NU/MedicalRSI)（保留原医疗模块与 MIT 协议），并融合了 2026 年 5 个前沿开源 Harness RSI 项目的核心工程架构。

---

## 融合的 GitHub 开源 Harness RSI 架构

| 借鉴的开源项目 | 采纳的核心架构思想 | 本项目落地模块 |
|---|---|---|
| [**google-research/harness2**](https://github.com/google-research/harness2) | 可编辑多文件 `HarnessTree`、无金标对比式 **Propose–Probe–Compose (PPC)** 递归、持久化 **Experience Library `R`** | [`harness_rsi/models.py`](harness_rsi/models.py) · [`harness_rsi/evolution/harness2.py`](harness_rsi/evolution/harness2.py) |
| [**stanford-iris-lab/meta-harness**](https://github.com/stanford-iris-lab/meta-harness) | 基于文件系统的 **Trace Archive**（暴露原始代码、分数与全量执行轨迹 `list` / `grep` / `read` / `compare`）与祖先分支诊断 | [`harness_rsi/traces.py`](harness_rsi/traces.py) · [`harness_rsi/evolution/meta_harness.py`](harness_rsi/evolution/meta_harness.py) |
| [**Human-Agent-Society/reef**](https://github.com/Human-Agent-Society/reef) | **控制面 / 数据面分离**、OpenAI 兼容网关 + **Receipt ID**、不可变版本注册表、**金丝雀路由**、**GEPA Pareto** 多目标优化 | [`harness_rsi/backend/`](harness_rsi/backend/) · [`harness_rsi/evolution/gepa.py`](harness_rsi/evolution/gepa.py) |
| [**A-EVO-Lab/a-evolve**](https://github.com/A-EVO-Lab/a-evolve) | 可插拔 `EvolutionStrategy` / `EvolutionEngine` 协议，将持久化演化工作区与不可变发布产物解耦 | [`harness_rsi/evolution/base.py`](harness_rsi/evolution/base.py) |
| [**neosigmaai/auto-harness**](https://github.com/neosigmaai/auto-harness) | **4-Step 回归与安全门禁**（边界守卫 → 回归集 → 双随机种子验证 → 自动晋升）与线上 **Failure Miner** | [`harness_rsi/gating.py`](harness_rsi/gating.py) · [`FailureMiner`](harness_rsi/traces.py) |

---

## 为什么放弃 LoRA RSI 转向 Harness RSI？

| 维度 | LoRA RSI（已移除） | Harness RSI（本项目方案） |
|---|---|---|
| **优化对象** | GPU 上微调 3B/9B 模型权重 | 冻结基座模型，演化 6-组件 Harness（Prompt/SOP/Guardrails/Context/Memory） |
| **算力门槛** | 依赖 CUDA 显存（16GB+）与本地 checkpoint | **零 GPU**，兼容任意 API（OpenAI/DeepSeek/vLLM）、Ollama 或离线回放 |
| **可审计性与 Diff** | 权重黑盒，难以解释改了什么 | SHA-256 不可变版本 + 组件级 `unified_diff` + 结构化 Gate Report |
| **运行时兜底** | 模型仍可能产生计数漂移或证据幻觉 | 确定性 **Guardrail Middleware** 在线拦截 `wrong_count` / `wrong_bucket` 并自动重试恢复 |
| **线上发布安全性** | 切换适配器开销大，难做细粒度灰度 | 毫秒级 **Canary 流量切分 + P0 自动熔断回滚** |

---

## 系统架构

```mermaid
flowchart LR
    C["Chat / OpenAI Gateway<br/>(/v1/chat/completions, /api/v1/diagnose)"] --> R["TrafficRouter<br/>Stable / Canary / Shadow"]
    R -->|X-Harness-Receipt-Id| RT["HarnessAgentRuntime<br/>6-Component Tree + Guardrail Middleware"]
    RT <-->|只读 SQL| DB["Case-Bound SQLite Tools"]
    RT <-->|LLM Gateway| LLM["Replay / Ollama / OpenAI"]
    R -->|P0 & Failure Telemetry| CB["Auto-Rollback Circuit Breaker"]
    CB -->|canary_weight -> 0| R
    R -->|Receipts & Feedback| FM["FailureMiner & Regression Suite"]
    FM --> EW["Async EvolutionWorker (SSE)"]
    EW -->|"Meta-Harness / GEPA / Harness2 PPC"| G["4-Step HarnessGate"]
    G <-->|Holdout-Isolated| TF["TraceFilesystem"]
    G -->|Accepted SHA-256| REG["HarnessRegistry (Promote / Rollback)"]
    REG --> R
```

更完整的模块设计与后端面试 System Design 问答见 [架构与面试设计文档](docs/architecture/harness-rsi-architecture.md)。

---

## 快速开始

### 1. 安装依赖（Python 3.12）

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[marketing,backend,dev]"
```

### 2. CLI 端到端运行（零 API Key 离线可复现）

```bash
# 1. 生成 20 组 60 题合成 VOC 数据集并导出 v0 基线 Harness
harness-rsi init-demo --dataset data/harness_demo/synthetic-v1 --workspace runs/harness_demo/v0_harness

# 2. 运行任意一种 Harness RSI 演化策略（meta_harness / gepa_pareto / harness2_ppc）
harness-rsi evolve --strategy gepa_pareto --dataset data/harness_demo/synthetic-v1 --out runs/harness_demo/gepa_run --provider replay

# 3. 打开隔离 Holdout 集做配对 A/B 评测，并执行防篡改复算校验
harness-rsi evaluate --run-dir runs/harness_demo/gepa_run --dataset data/harness_demo/synthetic-v1 --provider replay
harness-rsi verify --run-dir runs/harness_demo/gepa_run --dataset data/harness_demo/synthetic-v1

# 4. 查看 v0 与演化后 Harness 的 6 组件 Diff
harness-rsi diff --left runs/harness_demo/v0_harness --right runs/harness_demo/gepa_run/frozen_harness
```

### 3. 启动 FastAPI 后端与 Control Console

```bash
harness-server --host 127.0.0.1 --port 8000 --provider replay
# 如需连接外部 OpenAI 兼容模型（如 DeepSeek / vLLM / OpenAI）：
# export HARNESS_LLM_BASE_URL="https://api.openai.com/v1"
# export HARNESS_LLM_API_KEY="sk-..."
# export HARNESS_LLM_MODEL="gpt-4o-mini"
# harness-server --host 127.0.0.1 --port 8000 --provider openai
```

启动后访问 `http://127.0.0.1:8000/` 打开 **Harness RSI Control Console**（包含内容合规审校与 VOC 客诉归因协同、8-组件注册表与 Diff、SSE-Starlette 实时演化流、4D LLM-as-Judge 评测、金丝雀灰度与自动熔断面板）。

---

## 核心 API 概览

| 分层 | 接口 | 说明 |
|---|---|---|
| **Multi-Agent & RAG** | `POST /api/v1/orchestrate` · `GET /api/v1/skills` · `GET /api/v1/memory/{session_id}` | 三路意图路由 + Qdrant/BM25 RRF 混合检索 + 主辅并行编排 + 动态 Skills 注入 + Redis/Qdrant 三级记忆 |
| **Judge & Dual-Track Eval** | `POST /api/v1/judge/evaluate` | 4 维度 LLM-as-Judge（相关性/准确性/完整性/有用性）+ 确定性评分双轨评测 |
| **Data Plane** | `POST /api/v1/diagnose` · `POST /api/v1/chat` · `POST /v1/chat/completions` | 返回 `X-Harness-Receipt-Id`、`X-Harness-Version`、`X-Harness-Route-Bucket` |
| **Registry (8-Component)** | `GET /api/v1/harnesses` · `GET /api/v1/harnesses/{v1}/diff/{v2}` · `POST /promote` · `POST /rollback` | SHA-256 不可变版本管理（含 `intent_policy`、`rag_policy`）、组件 Diff、原子上下线与回滚 |
| **Routing & Safety** | `GET/PUT /api/v1/routing` · `GET /api/v1/circuit-breaker/events` | 确定性灰度分流、Shadow 对照、P0/失败率超阈值自动熔断 |
| **Evolution & SSE** | `POST /api/v1/evolution/jobs` (`Idempotency-Key`) · `GET /.../events` · `POST /.../evaluate-holdout` | 异步演化任务队列、幂等防重提交、`sse-starlette` 流式日志与 Holdout 评测 |
| **Feedback & Mining** | `POST /api/v1/feedback` · `POST /.../review` · `POST /api/v1/regression-suite/mine` | 人工纠错审核与失败挖掘自动写入回归测试集 |
| **Observability** | `GET /healthz` · `GET /readyz` · `GET /metrics` | 健康探针与 Prometheus 指标导出 |

## 2026 现代化技术栈

- **Build & Runtime**: Python 3.12 · `hatchling` · FastAPI · Pydantic AI (`pydantic-ai-slim`) · `httpx` · `sse-starlette`
- **Hybrid RAG & Memory**: `qdrant-client` (Dense Vector) + `rank-bm25` (Sparse BM25 + RRF + SHA-256 Hash Dedupe) · `redis.asyncio` (Working Memory) + Qdrant (Episodic & User Profile)
- **Containerization**: `docker-compose.yml` (`redis:7-alpine` + `qdrant/qdrant:latest` + `harness-server`)

---

## 本地实测结果（Deterministic Replay）

在合成 VOC 基准（20 组 60 题：Feedback 18 / Validation 12 / Holdout 30）上：

| 策略 / 组件 | Holdout Arm A (v0) | Holdout Arm B (Evolved) | 失败题数 / P0 错误 | Token 变化 | 说明 |
|---|---:|---:|---:|---:|---|
| `meta_harness` | 26/30 (86.7%) | **30/30 (100%)** | 4 → **0** / P0: 0 → **0** | +2.53% | 通过 `TraceFilesystem` 定位 `wrong_count`/`wrong_bucket` 并启用护栏 |
| `gepa_pareto` | 26/30 (86.7%) | **30/30 (100%)** | 4 → **0** / P0: 0 → **0** | **-48.61%** | Pareto 前沿联合优化准确率与上下文压缩（`max_observation_chars` + 精简 Prompt） |
| `harness2_ppc` | 26/30 (86.7%) | **30/30 (100%)** | 4 → **0** / P0: 0 → **0** | +5.09% | 并行分支 Propose–Probe–Compose + 写入 Experience Library `R`（2 条经验） |

> 注：以上为离线 `ReplayProvider` 确定性验证，用于检验工程架构、4-Step 门禁与不可变复算链路；接入真实业务数据集与 LLM API 后需重新运行 `evaluate` 与 `verify`。

---

## 测试与质量检查

```bash
ruff check harness_rsi tests/harness_rsi
pytest tests/marketing tests/harness_rsi -v
```
