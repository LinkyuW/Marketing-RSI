<p align="center">
  <img src="docs/marketing-rsi/assets/hero.svg" width="100%" alt="MarketingRSI — from launch conversations to evidence-backed decisions">
</p>

<p align="center">
  <a href="#快速开始"><img alt="Quick start" src="https://img.shields.io/badge/Quick%20Start-Run%20locally-46BFAE?style=for-the-badge"></a>
  <a href="#本机验证结果"><img alt="Synthetic benchmark" src="https://img.shields.io/badge/Gemma%204-30%2F30%20synthetic-6D90D8?style=for-the-badge"></a>
  <a href="#营销-lora"><img alt="LoRA status" src="https://img.shields.io/badge/LoRA-Pipeline%20only-8B83CF?style=for-the-badge"></a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License MIT" src="https://img.shields.io/badge/License-MIT-586D8A"></a>
  <a href="https://github.com/REAL-Lab-NU/MedicalRSI"><img alt="Built on MedicalRSI" src="https://img.shields.io/badge/Built%20on-MedicalRSI-586D8A"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-586D8A">
  <img alt="Local inference with Ollama" src="https://img.shields.io/badge/Inference-Ollama%20local-586D8A">
</p>

<p align="center"><strong>新品上市 VOC 诊断 Agent · 可追溯证据 · 工作流技能迭代 · 可选营销 LoRA</strong></p>

MarketingRSI 将社媒讨论和宣传条款整理为可复核的运营建议。模型负责按案例调用工具、组织结论；计数和数据范围由本地只读工具控制，每条建议保留证据 ID，最终由人审核。项目基于 [MedicalRSI](https://github.com/REAL-Lab-NU/MedicalRSI) 的 Solver / Improver 思路实现独立营销流程，原有医疗代码和许可证保留。

> [!IMPORTANT]
> 当前交付是**离线工程原型**。下文的模型成绩来自合成数据；尚无真实营销数据验证、训练完成的营销 LoRA 或企业生产部署。

## 一眼看懂

| 输入 | 系统完成的事 | 输出 |
|---|---|---|
| 带时间、平台、产品、版本和来源信息的帖子；创意文案与生效条款 | 限定案例范围、去重计数、比较趋势、核对版本与条款、引用证据 | 结构化诊断、证据 ID、需人工审核的建议 |
| 失败案例与独立验证组 | Improver 生成候选工作流技能，Solver 复验后冻结版本 | 可复算的技能 A/B 报告 |
| 用户对具体回答的纠错 | 本地保存原回答与依据，人工区分技能、数据和工具问题 | 已确认的技能问题进入下一次离线改进实验 |
| 经授权且复核的逐回合目标动作 | 可选 PEFT 适配器训练与四臂对照流程 | 适配器身份、训练记录及 A/B/C/D 评测；**当前尚无真实权重** |

## 架构

```mermaid
flowchart LR
    A[产品目录 / 帖子 / 宣传条款] --> B[快照契约与来源校验]
    B --> C[(本地只读索引)]
    D[案例范围与工作流技能] --> E[Solver · Ollama Gemma 4]
    C -->|count_posts / find_evidence / read_claims| E
    E --> F[结构化结论 + 证据 ID]
    F --> G[独立评分或人工复核]
    G --> H[反馈与候选技能]
    H -->|验证并冻结| D
    I[经授权、已复核的训练动作] -.-> J[可选营销 LoRA]
    J -.->|训练完成后四臂对照| E
```

- **数据边界**：案例锁定产品、平台、时间窗和采集覆盖；工具只接受固定参数，不开放任意 SQL 或写操作。
- **证据边界**：最终答案不能引用未读取的帖子或条款；缺失覆盖与“确实零帖”分别处理。
- **评测边界**：按活动和同源文本簇分组，反馈、验证、留出分离；技术失败也计入分母，报告可独立复算。
- **人的边界**：批量分析输出标记“需人工审核”，不自动发布或投放。

更完整的模块说明见[技术方案](docs/marketing-rsi/design.md)和[实现状态](docs/marketing-rsi/implementation-status.md)。

## 本机验证结果

| 验证类型 | 数据与后端 | 结果 | 说明 |
|---|---|---:|---|
| 实际模型推理 | Ollama `gemma4:26b`，18 道合成反馈题 | 18/18 | 用于调通工具协议与输出格式 |
| 实际模型推理 | 同一模型，10 个独立活动组的 30 道合成留出题 | **30/30** | 趋势、版本、条款各 10 道；累计约 94 秒，中位每题约 2.95 秒 |
| 自动测试 | Python 测试 | **18/18** | 覆盖数据契约、只读范围、证据约束、续跑、复算、WorkBuddy 导入、纠错闭环及实验流程 |
| 技能 A/B 工程回放 | 30 道合成留出题，预设脚本后端 | 26/30 → 30/30 | 验证技能选择和配对评测流程，**不是模型提升** |
| LoRA 四臂工程回放 | A/B/C/D 各 30 条，预设脚本后端 | 120 条终态 | 验证记录与复算，**C/D 没有加载训练权重** |

逐题记录：[Gemma 4 反馈题](docs/marketing-rsi/evidence/gemma4-feedback-20261208.json) · [Gemma 4 留出题](docs/marketing-rsi/evidence/gemma4-holdout-20261208.json)。记录包含模型 digest、数据与源码摘要、工具轨迹和逐题结果。本机模型摘要为 `08ae7ec1744bd7f451c4a530afb39d2673ad9d07a8369b8a33a3613b41212a68`。

合成题验证的是程序和模型在已知口径上的表现，不能推断真实社媒文本的识别率、业务收益或 LoRA 收益。真实数据需要另建此前未查看答案的活动留出组。

## 快速开始

需要 Python 3.12。以下以 PowerShell 为例，在仓库根目录运行；没有 Ollama 时可先用回放检查流程。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[marketing,marketing-dev]"
.\.venv\Scripts\python.exe -m medicalrsi.marketing fixtures --out data/marketing/generated/synthetic-v1 --seed 20261208
.\.venv\Scripts\python.exe -m medicalrsi.marketing doctor --config configs/marketing_voc.yaml --dataset data/marketing/generated/synthetic-v1 --backend replay
.\.venv\Scripts\python.exe -m pytest tests/marketing -q
```

用本地 Gemma 4 跑真实模型探针：

```powershell
.\.venv\Scripts\python.exe -m medicalrsi.marketing doctor --config configs/marketing_voc.yaml --dataset data/marketing/generated/synthetic-v1 --backend ollama --probe-case SYN-20261208-G01-claim
```

Ollama 应运行在配置中的 `http://127.0.0.1:11434`，且已安装 `gemma4:26b`；尚未安装时可在可用的 Ollama 命令行运行 `ollama pull gemma4:26b`。模型较大，首次加载可能比上面的热启动耗时长。

对批量快照生成需人工审核的建议：

```powershell
.\.venv\Scripts\python.exe -m medicalrsi.marketing analyze --config configs/marketing_voc.yaml --dataset data/marketing/generated/synthetic-v1 --backend ollama --run-id gemma4-demo
```

完整的技能 `improve → evaluate → verify` 命令和数据格式见[运行说明](docs/marketing-rsi/gemma4-local.md)与[数据契约](data/marketing/README.md)。

## WorkBuddy · 小红书样例

`configs/workbuddy_xhs.yaml` 将产品固定为 WorkBuddy，官方账号固定为 [`69b82bc0000000003202c526`](https://www.xiaohongshu.com/user/profile/69b82bc0000000003202c526)，搜索词固定为 `WorkBuddy`。账号笔记用于官方内容归档；搜索结果中的官方笔记会排除，不进入用户反馈分母。每日文件按**采集日期**归档，旧笔记再次出现时按笔记 ID 去重。

先用合成数据检查完整流程，不需要小红书账号：

```powershell
.\.venv\Scripts\python.exe -m medicalrsi.marketing daily sample --daily-dir data/marketing/generated/workbuddy-chat-example-v2 --as-of 2026-12-09
.\.venv\Scripts\python.exe -m medicalrsi.marketing daily snapshot --daily-dir data/marketing/generated/workbuddy-chat-example-v2 --as-of 2026-12-09 --out data/marketing/generated/workbuddy-chat-demo-v2
.\.venv\Scripts\python.exe -m medicalrsi.marketing analyze --config configs/marketing_voc.yaml --dataset data/marketing/generated/workbuddy-chat-demo-v2 --backend replay --run-id workbuddy-example
.\.venv\Scripts\python.exe -m medicalrsi.marketing daily report --snapshot data/marketing/generated/workbuddy-chat-demo-v2 --run-dir runs/marketing-analysis/workbuddy-example --out data/marketing/generated/workbuddy-report.md
```

真实采集工具导出两份 JSONL 后，用 `daily ingest` 存入 Git 忽略的 `data/marketing/private/`；字段与命令见[数据契约](data/marketing/README.md)。一次采集只形成样例，**不能推断 7 天趋势或全站口碑**。搜索页的排序、翻页与返回上限必须随采集记录复核；真实文本和登录状态不会提交到仓库。当前仓库提供采集后的导入、去重、快照和日报链路，尚未提供经过真实页面验证的自动爬虫。

## WorkBuddy 聊天界面

Windows 上可以双击 `start_chat.cmd`，或在仓库目录运行：

```powershell
.\.venv\Scripts\python.exe -m medicalrsi.marketing.web
```

程序会打开 `http://127.0.0.1:8765/`。首次启动会自动生成**合成演示**的 WorkBuddy 快照（28 条笔记），可在页面中提问、查看来源笔记与智能体的数据工具调用，并在本机 Ollama `gemma4:26b` 和 Qwen2.5-3B 基础模型间切换。Gemma 4 可以运行原有的多步 Solver；Qwen 基础模型用于开放问答，趋势数值由只读工具核算。浏览器会在本机保存对话历史，侧栏可删除对话。页面只绑定 `127.0.0.1`，不会发布或上传快照。

有经过验证的真实快照时，可用 `--dataset <快照目录>` 启动。完成营销 LoRA 训练后，增加 `--adapter-run-id <训练 run-id>`，界面才会出现该适配器选项。示例数据的回答不能代表 WorkBuddy 的真实口碑。

### 用户纠错接入 RSI

每条回答下方可点“纠正这条回答”，填写问题和核对后的结论。侧栏“纠错与复核”会显示原回答、引用笔记与工具过程；复核人需要明确归因为**技能、数据或工具**。只有已确认的结构化智能体回答且归因为技能的问题，才会进入离线 Improver。数据和工具问题保留在本地待修队列，不会被误当作提示词问题。原回答与纠错保存在 Git 忽略的 `data/marketing/private/chat-feedback.sqlite`；更换存储位置时，聊天服务使用 `--feedback-db`，下方命令也指向同一文件。

确认至少一条技能纠错后，在仓库目录运行以下命令。先按“快速开始”生成独立的合成基准；`reviewed-demo` 是示例 run ID，每次输入变化都应换一个新 ID。

```powershell
.\.venv\Scripts\python.exe -m medicalrsi.marketing improve --config configs/marketing_voc.yaml --dataset data/marketing/generated/synthetic-v1 --backend replay --run-id reviewed-demo --reviewed-feedback-db data/marketing/private/chat-feedback.sqlite
.\.venv\Scripts\python.exe -m medicalrsi.marketing evaluate --config configs/marketing_voc.yaml --dataset data/marketing/generated/synthetic-v1 --backend replay --run-id reviewed-demo
.\.venv\Scripts\python.exe -m medicalrsi.marketing verify --config configs/marketing_voc.yaml --dataset data/marketing/generated/synthetic-v1 --run-id reviewed-demo --expect-backend replay
.\.venv\Scripts\python.exe -m medicalrsi.marketing.web --skill-run-id reviewed-demo
```

实验会把选中的纠错固定在 `runs/marketing/reviewed-demo/reviewed_feedback.jsonl`，并校验摘要；新增纠错不会改变已经冻结的实验。单次按当前配置最多选 8 条已确认、尚未用于实验的技能纠错，实际送进 Improver 的记录会在复核列表显示 run ID；剩余记录可用新的 run ID 再跑一批。最后一条启动命令仅在留出评测优于基线、证据错误和运行故障没有增加，且报告复验通过时才加载新技能。页面会显示版本及“工程回放”标识。若要测真实本地模型，将前三条命令中的 `replay` 改为 `ollama` 并使用新的 run ID；仍需用独立真实业务样本验证，不能把合成回放当成 WorkBuddy 效果或自动训练 LoRA。

## 营销 LoRA

项目保留了营销专用适配器的数据准备、PEFT 训练代码、哈希登记及四臂评测入口；营销适配器不会复用医疗任务权重。默认训练基座已配置为 `Qwen/Qwen2.5-3B-Instruct` 的固定修订 `aa8e72537993ba99e69dfaafa59ed015b17504d1`，本地权重目录为 `models/qwen2.5-3b-instruct`，该目录不提交到 Git。**当前没有已训练的营销 LoRA。** Ollama `gemma4:26b` 仍只用于原有推理试验。

Qwen2.5-3B-Instruct 的权重采用 **Qwen Research License**，默认只允许非商业研究和评估；企业商用需要向阿里云另行申请许可。下载模型时请保留随权重提供的 `LICENSE`。

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[marketing,marketing-train]"
.\.venv\Scripts\python.exe -m pip install "torch==2.11.0+cu130" --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\hf.exe download Qwen/Qwen2.5-3B-Instruct --revision aa8e72537993ba99e69dfaafa59ed015b17504d1 --local-dir models/qwen2.5-3b-instruct
.\.venv\Scripts\python.exe -m medicalrsi.marketing lora doctor --config configs/marketing_lora.yaml
```

在仓库目录中运行以下命令，可用上文生成的 `synthetic-v1` 数据做一次工程试跑；每次训练应使用新的 `--run-id`。本机已验证 CUDA 13.0、BF16 和一条 1262 token 合成样本的 LoRA 参数更新。

```powershell
.\.venv\Scripts\python.exe -m medicalrsi.marketing lora prepare --source data/marketing/generated/synthetic-v1 --out data/marketing/generated/lora-prepared-demo
.\.venv\Scripts\python.exe -m medicalrsi.marketing lora train --config configs/marketing_lora.yaml --train-data data/marketing/generated/lora-prepared-demo --run-id qwen-synthetic-demo
.\.venv\Scripts\python.exe -m medicalrsi.marketing lora verify --config configs/marketing_lora.yaml --run-id qwen-synthetic-demo
```

适配器输出在 `runs/marketing-lora/qwen-synthetic-demo/adapter/`。合成轨迹只适合工程试验；真实 WorkBuddy 训练需要获授权、脱敏且经人工复核的逐回合目标动作，仅有爬虫帖子不能直接作为监督微调标签。训练后，基础模型与适配器还应在同一推理栈、同一工具和同一留出组上做 A/B/C/D 对照。详见[本机实现状态](docs/marketing-rsi/implementation-status.md)和[数据契约](data/marketing/README.md)。

## 项目结构

```text
medicalrsi/marketing/       营销数据、工具、Solver、评分、技能与分析流程
medicalrsi/marketing/lora/  营销适配器数据准备、训练和对照评测
medicalrsi/marketing/web/   本地聊天界面与只读问答服务
configs/marketing_*.yaml   本地 Gemma 推理与 Qwen LoRA 试验配置
data/marketing/README.md   爬虫快照需要遵守的数据契约
docs/marketing-rsi/        需求、架构、企业落地评估与本机验证记录
tests/marketing/           营销流程的自动测试
medicalrsi/envs/           MedicalRSI 原有医疗环境，保持独立
```

## 距离企业使用

当前适合本机演示和受控数据试验。进入企业试点仍需真实且获授权的数据、业务人员复核、对新活动的独立评测、审核界面和责任流程；生产使用还需权限、审计、监控、升级回滚及安全与隐私审查。[企业落地差距评估](docs/marketing-rsi/enterprise-readiness.md)列出了阶段门槛。

## 来源与许可证

本项目基于 [REAL-Lab-NU/MedicalRSI](https://github.com/REAL-Lab-NU/MedicalRSI) 的 `f3584ea1cd2919add8ae40c7738d25022e74b07a` 提交扩展；保留上游医疗代码、原有许可证及第三方数据许可说明。MedicalRSI 对应论文：[arXiv:2611.26806](https://arxiv.org/abs/2611.26806)。项目主体使用 [MIT License](LICENSE)；第三方基准与医疗数据遵守各自条款。
