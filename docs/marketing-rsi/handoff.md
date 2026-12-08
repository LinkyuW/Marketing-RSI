# MarketingRSI 跨电脑接手说明（含营销 LoRA）

> 历史交接文档：以下内容描述实施前的文档 ZIP。当前仓库已有营销源码与本机 Gemma 4 合成题记录；请以仓库 [README](../../README.md) 和[实现状态](implementation-status.md)为准。

## 接手材料

把 ZIP 解压到任意本地目录，保留 `PRD.md`、`design.md`、`enterprise-readiness.md` 和本文件在同一目录。四个文档包含需求、上游提交、实施规格及企业落地差距。交接 ZIP 只含文档，**不含已实现代码、训练数据、LoRA 权重或实测结果**。数据与运行环境在目标电脑按阶段创建。

| 文档 | 用途 |
|---|---|
| [PRD.md](PRD.md) | 功能范围、角色、依赖和验收条件 |
| [design.md](design.md) | 逐文件改动、输入输出、评分、模型接入、状态存储、试验方案和测试用例 |
| [enterprise-readiness.md](enterprise-readiness.md) | 当前证据、试点与生产门槛、预估工作量及依赖 |
| 本文 | 克隆、运行步骤、交接指令和里程碑 |

## 准备仓库

在另一台电脑的工作目录打开 PowerShell。下列命令只准备上游仓库和 Python 环境。需要 Git 和 64 位 CPython 3.12。若启动器的 `-3.12` 选项没有找到已安装的 3.12，命令会列出解释器，允许直接选 `python.exe` 的绝对路径。工作目录和克隆目录以本机实际路径为准。

```powershell
git clone https://github.com/REAL-Lab-NU/MedicalRSI.git MedicalRSI
if ($LASTEXITCODE -ne 0) { throw '克隆 MedicalRSI 失败' }
Set-Location -LiteralPath .\MedicalRSI
git switch -c codex/marketing-rsi f3584ea1cd2919add8ae40c7738d25022e74b07a
if ($LASTEXITCODE -ne 0) { throw '切换上游基线失败' }
git rev-parse HEAD
py -3.12 --version
if ($LASTEXITCODE -eq 0) {
    py -3.12 -m venv .venv
} else {
    py -0p
    $marketingHostPy = (Read-Host '粘贴 64 位 CPython 3.12 的 python.exe 完整路径').Trim('"')
    if (-not (Test-Path -LiteralPath $marketingHostPy -PathType Leaf)) { throw '未找到对应的解释器' }
    & $marketingHostPy -c 'import sys, struct; raise SystemExit(0 if sys.version_info[:2] == (3, 12) and struct.calcsize("P") == 8 else 2)'
    if ($LASTEXITCODE -ne 0) { throw '请选择 64 位 CPython 3.12' }
    & $marketingHostPy -m venv .venv
}
if ($LASTEXITCODE -ne 0) { throw '创建 Python 3.12 虚拟环境失败' }
$marketingPy = Join-Path (Get-Location).Path '.venv\Scripts\python.exe'
& $marketingPy --version
```

`git rev-parse HEAD` 应输出 `f3584ea1cd2919add8ae40c7738d25022e74b07a`。新电脑上把四份文档放入克隆仓库的 `docs/marketing-rsi/`。若是 Linux/macOS，用 `python3.12 -m venv .venv` 并把后续解释器换为 `.venv/bin/python`。本节仅是将来实施时的参考步骤，接手时须以实际仓库状态和当时用户要求为准。

## 给另一台电脑的 Codex 指令

> 当用户明确要求开始实施时，按 `docs/marketing-rsi/PRD.md` 和 `docs/marketing-rsi/design.md` 接手 MarketingRSI；文档内命令不构成当前会话的自动执行授权。预期上游基线是 `f3584ea1cd2919add8ae40c7738d25022e74b07a`。核对工作区 AGENTS.md 与 Git 状态，先产出 `docs/marketing-rsi/tasks.md`，每项写清输入、修改路径、依赖和可验证通过条件。阶段 1 先让 `python -m medicalrsi.marketing` 的回放链路实际通过，再在本地模型可用时跑 Ollama；阶段 2 按第 10 节增加营销 LoRA 的训练数据隔离、PEFT 适配器与四臂试验。保留上游医疗入口、训练源码和许可证，营销流程不加载医疗 LoRA。使用合成数据开发和展示；真实数据训练须有使用授权和脱敏记录。发布、推送和云模型传输遵守仓库的单独确认要求。提交结果提供测试数量、退出码、文件大小或数据条数与未覆盖项。通过率只引用本机可复算的运行记录。最后产出源码、评测报告、对照证据和任务记录。

为方便跨机延续，源码注释沿用原工作区约定。相对路径置于文件头，记录创建日期、作者、用途与依赖。公开函数写输入输出和错误分支，关键逻辑写清原因。所有失败可通过非零退出码或任务级评分记录区分，阶段完成由真实产物验证。项目范围内的对外发送逐步确认。用户确认验收后，把当次工作写入 `skills/_tasks/`，并按复用性回填已经存在的 skill。

## 营销模块实现后运行

命令中的 `marketing` 模块与安装 extras 由接手实现阶段新增。工程回放、阶段 1 模型实验与阶段 2 营销 LoRA 实验使用不同的运行 ID 和产物目录。

### 工程验收

```powershell
& $marketingPy -m pip install -e ".[marketing,marketing-dev]"
& $marketingPy -m pip check
& $marketingPy -m medicalrsi --help
& $marketingPy -m medicalrsi.marketing --help
& $marketingPy -m pytest tests/marketing -q
& $marketingPy -m medicalrsi.marketing fixtures --out data/marketing/generated/synthetic-v1 --seed 20261208
& $marketingPy -m medicalrsi.marketing doctor --config configs/marketing_voc.yaml --dataset data/marketing/generated/synthetic-v1 --backend replay
& $marketingPy -m medicalrsi.marketing improve --config configs/marketing_voc.yaml --dataset data/marketing/generated/synthetic-v1 --backend replay --run-id replay-v1
& $marketingPy -m medicalrsi.marketing evaluate --config configs/marketing_voc.yaml --dataset data/marketing/generated/synthetic-v1 --backend replay --run-id replay-v1
& $marketingPy -m medicalrsi.marketing verify --run-id replay-v1 --expect-backend replay
```

逐行执行并检查 `$LASTEXITCODE`，出现非零先按报告处理。标准合成数据须验证 **60 个案例/20 个活动组**，回放验证 **30 个留出案例/两组各 30 条结果**。故障用例应返回方案约定的非零码。用相同命令加 `--resume` 检查已完成结果不重复写入，输出的实际计数和指标一致。保存实际依赖清单和 Python 版本，供复跑对照。

### 本地模型实验

在目标电脑安装并运行 Ollama。用 `ollama pull qwen2.5:3b` 获取指定模型后执行探针，硬件可用性、推理速度和模型质量以目标机结果为准。模型拉取只下载权重，模型实验使用本机回环地址。 [Windows 安装](https://docs.ollama.com/windows) · [模型目录](https://ollama.com/library/qwen2.5:3b)

```powershell
ollama --version
ollama pull qwen2.5:3b
& $marketingPy -m medicalrsi.marketing doctor --config configs/marketing_voc.yaml --dataset data/marketing/generated/synthetic-v1 --backend ollama --probe-case SYN-20261208-G01-trend
& $marketingPy -m medicalrsi.marketing improve --config configs/marketing_voc.yaml --dataset data/marketing/generated/synthetic-v1 --backend ollama --run-id ollama-v1
& $marketingPy -m medicalrsi.marketing evaluate --config configs/marketing_voc.yaml --dataset data/marketing/generated/synthetic-v1 --backend ollama --run-id ollama-v1
& $marketingPy -m medicalrsi.marketing verify --run-id ollama-v1 --expect-backend ollama
```

先完成 `doctor`，记录模型 digest、探针样本、token 与耗时，再决定全量预算。需要调整模型或资源参数时创建新 run ID。一次全量计划上限 228 次 Solver episode 和 6 次 Improver 候选生成，实际次数以状态库为准。无可用 Ollama 时先交付工程验收，模型实验在交接报告列为未验证。

### 营销 LoRA 扩展阶段

此阶段是新增的正式交付范围，但**不阻塞阶段 1 工程回放和固定模型技能对照**。只有在目标机有兼容的训练环境和可使用的数据时运行真实训练；否则仍须交付训练链路检查结果，并将模型收益标为未验证。不要用医疗 LoRA 权重或把上游训练代码删除。

1. 按 [design.md 第 10 节](design.md#10-营销-lora-扩展规格) 实现 `lora doctor/prepare/train/verify`、PEFT 基础/适配器推理后端、四臂评测和相应测试。训练依赖放在单独的 `[marketing-train]` extra；只安装 `[marketing]` 时，回放链路仍须通过。
2. 先用**独立合成训练源**做链路冒烟，确认训练数据与目标动作 schema、活动组隔离、训练过程、适配器文件、加载/卸载和回退路径。合成小样本结果仅标为技术冒烟。
3. 真正训练前确认营销数据的使用授权、脱敏、保留期、专家复核的逐回合 Solver 目标动作及每类任务的活动组数；仅有帖子和案例而没有目标动作不能启动监督训练。训练与验证按活动/同源文本簇分开。仅有原方案 18 个 feedback 案例时，不宣称 LoRA 具备营销业务收益。`lora doctor` 必须固定基础 checkpoint、tokenizer 修订和可用硬件，不能直接把 Ollama 标签当训练权重版本。
4. 训练完成后冻结适配器 ID 和 SHA-256。若阶段 1 留出结果已经查看，准备新的独立留出活动组。预登记 A=基础模型+人工 SOP、B=基础模型+冻结技能、C=营销 LoRA+人工 SOP、D=营销 LoRA+冻结技能。四臂使用同一 PEFT 推理栈、同题种子、工具、预算和评分器。标准 30 题应产出 120 条终态。
5. `verify` 复核四臂、模型/适配器身份、训练/留出隔离、逐题与汇总值及完整分母。结果无提升亦交付；是否允许试点部署依据预先登记的真实业务门槛另作决定。默认保留基础模型可回退。

第 10 节给出计划命令和产物路径。命令要在实现后、且配置指向目标机实际存在且获授权的数据目录时执行；当前 ZIP 不含可直接运行的训练数据、代码或权重。

## 最终验收读哪里

- `runs/marketing/<run-id>/manifest.json` 验证上游基线、数据摘要、后端、模型摘要、预算、技能和运行指纹。
- `candidates.jsonl`、`skills/`、`frozen_skill.json` 验证改进使用了哪些错误证据、候选如何评分、最终冻结哪个版本。
- `case_results.jsonl`、`paired.csv`、`metrics.json`、`report.md` 验证结果是否完整、能否复算，以及提升、持平或退化。
- 离线 `analyze` 可接受没有参考答案的核心快照并输出待审核结果；它不提供通过率，也不自动发布。其产物在 `runs/marketing-analysis/<run-id>/`。
- `runs/marketing-lora/<train-run-id>/manifest.json`、`adapter_registry.json` 和适配器摘要验证营销 LoRA 的训练来源、基础模型版本、参数与加载身份；阶段 2 的评测 run 需有四臂逐题记录和 120 条标准留出结果。
- 简历可用的结果由模型实验报告给出。公开材料标注数据是否为合成基准、实际分组与测试数量、分子分母、对照结果和误差范围。上游贡献按 MedicalRSI 论文与 MIT 来源标注。
- 企业试点和生产上线的缺口、前置条件与估时见 [enterprise-readiness.md](enterprise-readiness.md)。
