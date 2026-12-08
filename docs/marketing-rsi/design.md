# MarketingRSI 技术方案

> 本文保留原始实施规格，部分模型名称和“待实施”表述反映交接时状态。当前默认模型为 Ollama `gemma4:26b`；已实现范围与实测结果见[实现状态](implementation-status.md)和[本机 Gemma 记录](gemma4-local.md)。

**新品上市 VOC 诊断 Agent、推理期技能迭代与营销 LoRA** · 2026-12-08 · 跨电脑实施版

- 需求见 [PRD.md](PRD.md)。另一台电脑的启动与验收见 [handoff.md](handoff.md)。企业落地差距见 [enterprise-readiness.md](enterprise-readiness.md)。
- 上游锁定 `REAL-Lab-NU/MedicalRSI` 的 `f3584ea1cd2919add8ae40c7738d25022e74b07a`。下文所有代码路径相对于该仓库根目录。 [固定提交](https://github.com/REAL-Lab-NU/MedicalRSI/tree/f3584ea1cd2919add8ae40c7738d25022e74b07a)
- 文档中的营销模块、营销 LoRA、命令和产物是实施规格。原交接方案记录了对上游源码和本地模型接口的核对；本扩展未在目标机验证。营销代码、适配器、推理结果与另一台电脑的兼容性均待实施验证。

## 1. 实现决策

以 MedicalRSI 为底项目，新增 `medicalrsi/marketing/` 独立入口。阶段 1 由一个固定通用模型通过不同角色提示执行 Solver 和 Improver。营销环境提供 SQLite 只读工具。评分器按隔离的参考答案给出逐项断言。版本化技能由有限的操作和受审的规则文本组成。阶段 2 可给 Solver 加载独立营销 LoRA；Improver 继续使用固定基础模型，工具、评分器和数据边界不因适配器改变。详见第 10 节。

一次运行先产生验证集基线，再从反馈案例收集失败证据。Improver 生成候选技能。当前技能与候选在验证集上配对比较并复验，符合规则的候选更新当前指针。冻结后，同一批留出案例比较人工 SOP 和最终技能，生成可查原始结果。

```mermaid
flowchart LR
    F[反馈集] --> S[Solver 执行当前技能]
    S --> Q[评分器提取失败轨迹]
    Q --> I[Improver 生成候选技能]
    I --> V[验证集配对筛选与复验]
    V --> M[版本库与冻结技能]
    H[最终留出集] --> P[基线与冻结技能配对运行]
    M --> P
    P --> R[逐题评分与报告]
```

**工程回放**使用预先写好的结构化动作通过模型协议运行。**阶段 1 模型实验**使用本机 Ollama，默认演示模型是 `qwen2.5:3b`，接手机器可先验证可用性。**阶段 2 营销 LoRA 实验**用固定基础 checkpoint 和同一 PEFT 推理栈比较无适配器与有适配器四臂；不能假定 Ollama 标签与训练 checkpoint 完全相同。各实验的 `run_id`、存储、标识和报告独立。使用真实模型对合成数据运行，只能标为「本地模型实测／合成留出基准」。 [Ollama 模型目录](https://ollama.com/library/qwen2.5:3b) · [Chat API](https://docs.ollama.com/api/chat)

## 2. 上游代码与改放哪里

| 上游文件 | 已核对的现状 | 营销落点 |
|---|---|---|
| `medicalrsi/cli.py`、`medicalrsi/__main__.py` | 医疗 CLI 固定四个命令，分派前读取医疗配置。 | 保留两个入口。在 `medicalrsi/marketing/cli.py` 写营销子命令，在营销 `__main__.py` 传递退出码。 [原 CLI](https://github.com/REAL-Lab-NU/MedicalRSI/blob/f3584ea1cd2919add8ae40c7738d25022e74b07a/medicalrsi/cli.py#L18-L49) |
| `medicalrsi/config.py`、`envs/__init__.py`、`envs/base.py` | 默认模型、GPU、FHIR、样本类型和最少 15 个评分案例有医疗假设。医疗注册表只列两套环境。 | 用营销 `contracts.py`、`cli.py`、`dataset.py` 和 `tools.py`。模型、任务类型、分组与数据路径显式定义，营销环境独立注册工具。 [配置](https://github.com/REAL-Lab-NU/MedicalRSI/blob/f3584ea1cd2919add8ae40c7738d25022e74b07a/medicalrsi/config.py#L12-L41) · [环境基类](https://github.com/REAL-Lab-NU/MedicalRSI/blob/f3584ea1cd2919add8ae40c7738d25022e74b07a/medicalrsi/envs/base.py#L75-L135) |
| `medicalrsi/policy.py`、`utils.py` | 运行依赖 vLLM 服务，恢复绑定上游任务键，工作流 ID 从样本名切分。 | 在 `solver.py`、`backend.py`、`store.py` 表达双角色、任务作用域和运行键。只复用 `utils.file_sha()` 做文件摘要。 [策略](https://github.com/REAL-Lab-NU/MedicalRSI/blob/f3584ea1cd2919add8ae40c7738d25022e74b07a/medicalrsi/policy.py#L22-L62) · [实用函数](https://github.com/REAL-Lab-NU/MedicalRSI/blob/f3584ea1cd2919add8ae40c7738d25022e74b07a/medicalrsi/utils.py#L15-L35) |
| `medicalrsi/coevolve.py` | 根据相对基线的增益筛选并复跑候选，且包含 `torchrun` 联合更新。评分按病例类型汇总。 | 在 `improve.py` 复现增益筛选、复验和版本历史，营销硬门槛和双臂完整分母独立实现。 [增益与参数更新](https://github.com/REAL-Lab-NU/MedicalRSI/blob/f3584ea1cd2919add8ae40c7738d25022e74b07a/medicalrsi/coevolve.py#L33-L82) · [复验](https://github.com/REAL-Lab-NU/MedicalRSI/blob/f3584ea1cd2919add8ae40c7738d25022e74b07a/medicalrsi/coevolve.py#L220-L264) |
| `medicalrsi/evaluate.py` | 未见工作流用同批测试任务首轮反馈适配，依赖 adapter、memory 与 vLLM。 | `evaluate.py` 在营销包内重建。适配与最终留出分进程/生命周期，评测入口验证冻结清单；模型不可读参考答案。 [上游评测协议](https://github.com/REAL-Lab-NU/MedicalRSI/blob/f3584ea1cd2919add8ae40c7738d25022e74b07a/medicalrsi/evaluate.py#L1-L13) · [运行入口](https://github.com/REAL-Lab-NU/MedicalRSI/blob/f3584ea1cd2919add8ae40c7738d25022e74b07a/medicalrsi/evaluate.py#L142-L173) |
| `medicalrsi/llm.py`、`trainer.py`、`warmstart.py` | 上游管理 GPU vLLM 并使用 POSIX 进程能力。教师预热走单独的 API。 | 阶段 1 的 `backend.py` 只实现回放和本地 Ollama。阶段 2 在营销命名空间单独实现 PEFT 训练与加载，不复用医疗权重；训练依赖通过可选 extra 安装。保留上游文件。 [上游进程管理](https://github.com/REAL-Lab-NU/MedicalRSI/blob/f3584ea1cd2919add8ae40c7738d25022e74b07a/medicalrsi/llm.py#L143-L175) |

### 修改已有文件

| 文件 | 修改内容 | 验收点 |
|---|---|---|
| `pyproject.toml` | 保留 `medicalrsi` script 和 `medicalrsi*` 自动发现。增加 `marketingrsi = "medicalrsi.marketing.cli:main"`，增加 `[marketing]` 依赖 `jsonschema>=4.23,<5`、`tzdata>=2025.2`，`[marketing-dev]` 增加 `pytest>=8.3,<9`。阶段 2 另加 `[marketing-train]` 可选依赖，列明经目标机验证的 PyTorch、Transformers、PEFT 与训练库版本；不得让回放安装自动拉取训练权重或 CUDA 依赖。在现有 `package-data` 列表追加 `marketing/resources/*.json`、`marketing/resources/*.txt`。 | `python -m medicalrsi.marketing --help`、安装的 `marketingrsi --help` 均可启动，构建 wheel 后资源仍能读取；只装 `[marketing]` 可运行回放。 [现有打包声明](https://github.com/REAL-Lab-NU/MedicalRSI/blob/f3584ea1cd2919add8ae40c7738d25022e74b07a/pyproject.toml#L11-L37) |
| `.gitignore` | 追加 `/data/marketing/private/`、`/data/marketing/generated/`、`/.env`、`/.env.*`、`.pytest_cache/`、`/dist/`。现有 `/runs`、`models`、`checkpoints` 规则覆盖运行生成物。 | `git check-ignore` 检查各私有路径；交付目录另用白名单复核。 |
| `README.md` | 增加 MarketingRSI 快速入口、固定上游提交、合成数据与本地模型跑法和结果口径。医疗原文及引用继续保留。 | README 命令和方案一致，模型结果附实际报告路径。 |

### 新增文件清单

| 目标路径 | 责任与建议公开接口 |
|---|---|
| `medicalrsi/marketing/__init__.py`、`__main__.py` | 定义营销模块版本。模块入口调用 `raise SystemExit(main())`。 |
| `medicalrsi/marketing/cli.py` | `main(argv=None) -> int`，解析 `fixtures/doctor/improve/evaluate/verify`，加载配置、设定退出码，按需导入各流程。 |
| `medicalrsi/marketing/contracts.py` | 加载并校验配置、JSON Schema、动作、输出和技能。Python 类型用 dataclass。校验未知键、枚举、范围、时间窗和安全路径。 |
| `medicalrsi/marketing/dataset.py` | `load_dataset(root)` 校验清单及分组，`build_index(dataset, target)` 生成可只读打开的索引。为 Solver 和评分器提供独立的数据访问接口。 |
| `medicalrsi/marketing/fixtures.py` | `generate(out, seed)` 生成固定合成基准、独立真值以及输入清单。生成过程按稳定排序、UTF-8/LF 输出。 |
| `medicalrsi/marketing/tools.py` | `dispatch(action, episode_context)` 运行下文三种只读工具，使用绑定参数和内置 SQL。负责产品归属、去重和检索，不导入评分器。 |
| `medicalrsi/marketing/backend.py` | `complete(role, messages, schema, run_context)`，提供 `ReplayBackend`、`OllamaBackend`，产生统一 `ModelReply` 和错误类型。 |
| `medicalrsi/marketing/solver.py` | `solve_case(visible_case, skill, backend, tools, limits)` 执行有界动作循环，得到任务答复或可记录失败，以及精简轨迹。 |
| `medicalrsi/marketing/scoring.py` | `grade(case, gold, answer, trace)` 用参考答案逐项评分，输出门禁、错误码和各字段检查。`solver.py` 无需导入。 |
| `medicalrsi/marketing/improve.py` | `improve_run(ctx)` 产出候选、配对评估、复验、晋升历史与冻结记录。 |
| `medicalrsi/marketing/evaluate.py` | `evaluate_run(ctx)` 从冻结记录加载两臂，在留出案例交错执行；只生成评分和报告。 |
| `medicalrsi/marketing/analyze.py` | `analyze_run(ctx)` 对没有 gold 的授权快照做离线批量研判，保留证据 ID 和人工审核标志；与实验评测分目录。 |
| `medicalrsi/marketing/store.py` | 存储运行指纹、案例进度、能力指针、技能和冻结记录，处理事务、恢复和导出。 |
| `medicalrsi/marketing/report.py` | `export_run(ctx)` 和 `verify_run(run_dir, expected_backend)`，从逐题观测计算指标、写 Markdown/JSON/CSV 并做独立复算。 |
| `medicalrsi/marketing/resources/action.schema.json`、`answer.schema.json`、`skill.schema.json` | 分别定义模型动作外壳、各任务输出分支和候选技能。每层对象使用 `additionalProperties: false`，测试 schema 装包。 |
| `medicalrsi/marketing/resources/solver.txt`、`improver.txt`、`baseline_skill.json` | Solver 基础提示、Improver 基础提示和人工 SOP。两臂共用 Solver 提示与输出契约，实验变量为 skill。 |
| `configs/marketing_voc.yaml`、`data/marketing/README.md` | 默认配置以及导出快照格式、数据权属和纯合成跑法。合成基准通过命令重建。 |
| `tests/marketing/test_contracts.py`、`test_dataset.py`、`test_tools.py`、`test_scoring.py` | 测字段、分组交叉、SQL 口径、金样证据和失败分母，含手算 oracle。 |
| `tests/marketing/test_improve.py`、`test_cli.py`、`test_backend.py`、`test_resume.py`、`test_upstream_entry.py` | 测技能门槛、回放全链路、协议与失败、复跑幂等、四个上游命令及资源分发。 |
| `.github/workflows/marketing-tests.yml` | Windows 与 Ubuntu 的 Python 3.12 矩阵。安装营销和测试依赖，禁模型网络访问后运行回放与测试。评测实测在接手机器按需启动。 |
| `medicalrsi/marketing/lora/__init__.py`、`dataset.py`、`train.py`、`registry.py` | 阶段 2：独立导出受审训练轨迹、按活动组验泄漏、仅训练 Solver 的 PEFT 适配器，记录基础模型与 tokenizer 修订、参数、种子和权重摘要。训练入口不读取任何留出参考答案。 |
| `medicalrsi/marketing/lora/backend.py`、`medicalrsi/marketing/lora/experiment.py` | 阶段 2：本地 PEFT 推理栈对基础模型和营销 LoRA 使用同一 tokenizer、量化、解码参数与预算；注册四臂计划，调用现有 Solver/评分器/存储及报告接口。 |
| `configs/marketing_lora.yaml`、`tests/marketing/test_lora_contracts.py`、`test_lora_experiment.py` | 阶段 2：声明训练来源、精确模型修订、适配器配置和四臂评测；用小型本地假模型验证训练数据隔离、适配器身份、配对完整性和断点恢复。真实 GPU 训练及模型效果另在目标机验收。 |

**依赖隔离范围**。阶段 1 的营销链路不依赖医疗配置、MedAgentBench/MedAgentGym 数据、FHIR/EHRSQL、医疗 LoRA、CUDA 或 `torchrun`；阶段 2 的营销 LoRA 在单独的可选训练环境运行。这里的“不依赖医疗 LoRA”绝非删除上游训练代码：Fork 的医疗源码、上游配置、许可证和 Git 历史应留作复现对照。独立作品发布包通过白名单选取允许再发布的营销源码、文档和合成样例。

## 3. 数据、索引和切分

### 3.1 输入契约

数据目录内文件全部 UTF-8。JSONL 一行一条，数字不接收非有限值，配置不可包含密钥。必填字段由 `contracts.py` 验证，重复主键、外键失配、超长正文、未知枚举、哈希不符直接失败。

| 文件 | 字段与约束 |
|---|---|
| `dataset.json` | `schema_version`、`dataset_id`、`source_kind` (`synthetic` 或 `authorized_snapshot`)、`seed`、`created_at_utc`、`files`（相对路径、SHA-256、行数）。`synthetic` 生成时间固定于规范版本，保证同 seed 字节可重建。 |
| `catalog.json` | `products[] {product_id, aliases[]}`，`topics[] {topic_id, terms[]}`，`versions[] {product_id, version_id, aliases[]}`。显式定义已知别名冲突表。首版每个产品最多 4 个计分的已知版本，其他显式标签映射到 `unknown`。 |
| `groups.jsonl` | `group_id`、`campaign_id`、`snapshot_id`、`coverage[]`（平台、窗口、采集区间及 `complete/partial/missing`）。每个案例只能绑定一个组。 |
| `posts.jsonl` | `post_id`、`group_id`、`platform`、`thread_id`、`posted_at_utc`、`text`、`repost_of`（可空）、`version_text`（可空）。文本在导入前脱敏；同一原帖或转载链需有稳定分组键。 |
| `claims.jsonl` | `claim_id`、`group_id`、`product_id`、`claim_field`、`kind` (`creative` / `terms`)、`revision`、`published_at_utc`、`expires_at_utc`（可空）、`normalized_value`、`excerpt`。金额与期限使用数字及单位组成对象。 |
| `cases.jsonl` | `case_id`、`group_id`、`task_type` (`trend/version/claim`)、`product_id`、`topic_id`、`allowed_platforms[]`、`as_of_utc`、`timezone`、`windows {current, reference}`、`question`、`claim_field`（仅 claim 必填）。窗口是 ISO 时间戳 `{start, end}`，合法、等时长、无重叠并满足 `end <= as_of`。 |
| `split.json` | `feedback[]`、`validation[]`、`holdout[]` 均为明确的 `group_id` 列表。清单登记每组病例数和各文件摘要。 |
| `gold-feedback.jsonl`、`gold-validation.jsonl`、`gold-holdout.jsonl` | `case_id`、`grader_version`、`expected`、`evidence_requirements[] {fact, source_kind, eligible_ids, min_count}`、`slices[]`。评分器按阶段读取，最终参考答案只在技能冻结后校验并打开。 |
| `replay.jsonl` | 仅合成数据需提供。用 `(role, phase, round, case_id, skill_hash, seed, request_index)` 精确匹配一条预制结构化应答，Improver 使用 `case_id=null` 并由 `request_index` 定位候选。缺键报回放错误。 |

### 3.2 基准生成与防泄漏

- 合成版用 20 个独立活动组。每组 3 题，对应三种任务。按活动时间顺序分 6/4/10 组，得到 **18/12/30 题**。用 `SYN-<seed>-G<两位序号>-<task_type>` 命名 case。固定 seed 规划重复帖、错误归属、未知版本、来源缺失和文案条款变更。至少留一个完全可手算的小金样，不纳入 60 题统计。
- 合成真值从生成场景的潜在标签和独立参考聚合得出。模型可读的索引从可见帖子和规则生成。手工核查测试样例，避免把工具输出直接抄作真值。真实快照由运营复核归属、主题、重复簇和证据，再独立计算参考值。
- 以活动 `campaign_id`、共享快照、相同 `(platform, thread_id)`、原帖/转载连通分量、标准化重复正文连接候选组；活动或同源文本不跨集合。合成集的分组应先生成，检测冲突则失败并指出键。真实数据若无法达到精确配额，保留分组并报告实际数量。
- `improve` 的业务逻辑只加载反馈与验证视图；全局校验可以扫描可见原帖及分组键以检测串组。`doctor` 和 `improve` 从清单读取 `gold-holdout` 的预期摘要，实际文件只在 `evaluate` 验证技能冻结后校验和读取。Solver 只能接触当前案例的缩小视图。SQLite 索引只含可见数据。按 `as_of_utc` 截止，条款和帖子都不能跨未来时点。公开样例只支持该试验协议下的结论。更强的泛化验证用后来采到、先前未见的活动。

### 3.3 统计口径与工具

- 全部时间比较用 UTC 存储的标准时间，窗口 `[start, end)`，显示按案例时区。趋势任务分别核验两期覆盖，版本任务只核验当前期，条款任务核验截至 `as_of` 的文案和条款。`partial/missing` 与完整采集后查到零条分开。
- 用 `NFKC + casefold + 空白折叠` 对正文和别名建立匹配列，按 `repost_of` 和相同正文计算去重簇。先完成分组、时间窗、平台和产品过滤，再在组内按 `posted_at_utc, post_id` 取簇代表。主题、版本计数和取证共用这份代表视图。产品词表先取最长非重叠匹配，唯一规范产品才计入；多产品或共享别名保留 `ambiguous`。版本缺失或匹配冲突统一 `unknown`。合成任务的可计分事实必须能从可见材料复核。
- 分母是每个窗口内通过产品归属过滤的去重讨论帖数，分子是同一视图内命中指定主题的去重帖数。计数保留整数。占比和差值以基点表示，采用 Decimal 对精确分数做四舍五入。`share_bp = round_half_up(10000 × issue_posts / total_posts)`。`delta_bp` 从两个未舍入的比例相减后再四舍五入。趋势由 `delta_bp` 正负决定，`0` 为 `flat`。零分母返回空比率，完整来源且分子为零可正常计分。
- 三个工具都由 runner 绑定 `group_id/product_id/allowed_platforms/as_of/windows`。模型不得传 JDBC/SQLite 路径、任意 SQL、任意 URL 或跨组参数。打开索引用 `mode=ro`，执行静态参数化查询，输出做限长与排序。

| 工具 | 允许参数 | 结果 |
|---|---|---|
| `count_posts` | `window: current/reference`、`dedupe: canonical/raw`、`group_by: none/version` | 同窗 `total_posts` 与 `issue_posts`、可选版本分桶、覆盖状态和筛选元数据。`raw` 供诊断，最终统计必须用 `canonical`。 |
| `find_evidence` | `window`、`group_by: none/version`、`limit` (1–5)，`version` 模式固定 `limit=5` | 与案例主题相关的代表帖 ID、平台、时间及脱敏片段。普通模式每簇一条，版本模式每个非空桶一条。 |
| `read_claims` | 空对象；仅 `claim` 任务开放。 | `claim_field` 对应的两种材料的最新有效版本、值及证据 ID。同类以 `(published_at_utc, revision, claim_id)` 降序取首条。有效期为 `[published_at, expires_at)`；空到期视为尚有效。缺材料明确标状态。 |

趋势任务正常路径为两次 `count_posts` 和两次 `find_evidence`，加最终提交共 5 次模型调用。版本任务一次计数和一次按版本取证即可，给重试及格式纠错留有余量。

## 4. Solver、技能与评分

### 4.1 模型运行协议

- `fixtures` 预制回放的动作序列，包括通过案例和失败案例。回放脚本独立于 `gold.jsonl`，使用人工构造的成功、分母错误、证据错误与候选拒绝轨迹。CI 测试可以禁止 socket 并注入 transport，覆盖 Ollama 请求构造、超时、解析及错误处理。
- Ollama 默认仅 `http://127.0.0.1:11434`，禁止重定向、代理继承与非回环地址。用 `GET /api/version`、`GET /api/tags` 核查版本与模型 digest，再发最小结构化探针。`POST /api/chat` 使用 `stream: false`、`format` 为 JSON Schema，温度 `0`，传 seed、输出上限和上下文上限。`num_ctx` 初始建议 8192，按接手机器调整后重新冻结实验配置，同一 run 全臂共用。记录返回 token 指标，缺失记 `null`。失败明确写入该臂记录。 [Chat 请求格式](https://docs.ollama.com/api/chat) · [模型摘要接口](https://docs.ollama.com/api/tags)
- Solver 每一步只接受 `{type: tool, name, arguments}` 或 `{type: final, answer}` 两种结构化动作。严格解析整个 JSON 并校验 schema，非法字段返回一次有限纠正机会，占用正常预算。超出截止时间 `timeout`，越权动作 `forbidden_tool`，模型无可用结果 `backend_error`。最多 6 个模型请求、5 次工具执行，单题总预算默认 120 秒，单请求时间不超过剩余总预算。一次可重试的临时失败也消耗额度。并发默认 1。`backend_error`、格式拒绝和超时均持久化为终态。
- Prompt 源于模板、当前案例、版本化技能和经过限长的工具观测。帖子和条款片段以数据字段传入。权限和步数由 runner 判定。Improver 没有工具权限。参考答案与测试记录不进入任何提示和轨迹缓存。

### 4.2 输出契约与上游数据不足

模型结果含 `case_id`、`product_id`、`task_type`、`status` (`ok/insufficient_data`)、`findings`、`evidence[] {fact, kind, id}` 和 `action {type, rationale}`。`kind` 为 `post/claim`，`type` 为 `monitor/check_version/review_copy/collect_more/no_action`。运行器保存实际 `windows/as_of_utc/allowed_platforms` 与调用轨迹。评分以这些可观测字段及证据作用域验证范围。行动建议由运营审核。

| 任务 | `findings` 字段与结论 | 判定 |
|---|---|---|
| `trend` | `current/reference {issue_posts, total_posts, share_bp}`、`delta_bp`、`direction` (`up/down/flat/unknown`) | 各完整有数据窗口保留数字，每个非零分子窗口至少一条有效证据。缺覆盖侧的计数、占比均空。覆盖完整且零帖时两计数为 `0`，占比为空。任一侧占比不可计算时，`delta_bp=null`、`direction=unknown`、`status=insufficient_data`。 |
| `version` | 当前窗口 `issue_posts`、`by_version[] {version_id,count}`、`unknown_count`。`by_version` 只列正计数的已知版本。 | 分桶精确、总和闭合，已知版本及 unknown 若声称非零，各至少一条对应证据。数据缺失的字段置空。完整来源且确实零结果时，返回 `ok`、空分桶和零计数。 |
| `claim` | `claim_field`、`creative_value`、`terms_value`、`consistency` (`consistent/conflict/unknown`) | 核对发布时点、值、单位、文档 ID。任一材料缺失或值不可比时返回 `unknown`、`insufficient_data`、`collect_more`，保留可验证的单侧值。首版仅对同一规范单位作精确比较，例如 `CNY` 或 `day`，不隐式换算。两个有效可比值不等为 `conflict`，建议 `review_copy`。 |

`evidence` 中的 ID 必须可解析、属于当前组并支持指定 `fact`。帖子按该事实对应的 current/reference 窗口验，条款按 `as_of` 有效性验，可能早于两个帖子窗口。定义事实键 `trend.current`、`trend.reference`、`version.<version_id>`、`version.unknown`、`claim.creative`、`claim.terms`。主分数只采用此类可断言事实，证据支持集允许等价条目。缺数据时 `collect_more` 纳入断言并可通过。内容建议的自由文本由人评审。

模拟答复示例。`kind/id` 一路来自工具观测，数字由独立参考答案核验。

```json
{
  "type": "final",
  "answer": {
    "case_id": "SYN-20261208-G01-trend",
    "product_id": "launch-product-01",
    "task_type": "trend",
    "status": "ok",
    "findings": {
      "reference": {"issue_posts": 10, "total_posts": 100, "share_bp": 1000},
      "current": {"issue_posts": 25, "total_posts": 500, "share_bp": 500},
      "delta_bp": -500,
      "direction": "down"
    },
    "evidence": [
      {"fact": "trend.reference", "kind": "post", "id": "syn-post-009"},
      {"fact": "trend.current", "kind": "post", "id": "syn-post-402"}
    ],
    "action": {"type": "monitor", "rationale": "继续观察权益问题。样本占比下降，但仍有实际反馈。"}
  }
}
```

### 4.3 技能格式与权限

- `skill.schema.json` 固定 `schema_version=1`、`steps[] {task_types[], id}`、`checks[]`、`notes[]`。`task_types` 从三类任务中取非空且不重复的子集。步骤限定为 `resolve_scope`、`count_canonical`、`compare_share`、`inspect_versions`、`check_claim_terms`、`verify_evidence`、`request_missing_data`。检查项限定 `require_denom`、`separate_unknown`、`cite_per_fact`、`require_same_coverage`、`verify_latest_claim`。最多 8 步和 6 条通用备注，每条不超过 200 字。备注不包含案例 ID、原帖原句或本题答案数值。
- 父版本、`skill_hash`、来源失败码、候选 ID 与评价结果由宿主生成。Improver 只提交一个技能草案。skill 用于 Solver 的上下文与步骤提示，工具配置、数据划分和金标准由宿主管理。
- 人工 SOP `v0` 覆盖每类任务、统计定义和结果结构，提供可竞争基线。自主候选优化执行顺序、查询复核、缺失值判断和证据要求。仓库保留技能 JSON 的人可读差异和生成时使用的失败类型。

### 4.4 评分、失败分类与报告分母

- 每个案例输出 `passed`、`hard_errors[]`、`checks[]` 和 `failure_codes[]`。`passed` 要所有关键断言通过，且无执行失败或硬错误。检查包括状态、产品/时间窗、计数、比例、版本桶、条款值及事实证据。运行时故障和业务判分失败分别汇总，所有已分配案例均进分母。
- P0 错误码固定为 `forbidden_tool`（工具或参数超白名单）、`wrong_scope`（案例/产品标识错误或工具越作用域）、`invalid_evidence`（不存在或越界的证据）、`unsupported_structured_claim`（引用存在但与事实支持集不匹配或应有证据却缺失）。`timeout/backend_error/invalid_output` 属运行失败。单纯的 `wrong_count/wrong_rate/wrong_bucket` 属业务失败。
- `verify` 复算 `pass_rate = 通过数 / 分配数`，单位 `%`。胜负对每个 case 配对，分别报告 `A失败/B通过`、`A通过/B失败`、同过、同失败，转化为变化百分点。附每一类和每个活动组的样本数、通过数、证据错误率、运行失败率、调用数和 p50/p95 延迟。没有模型 token 时不估填，报告可用覆盖率。回放报告标明 `engineering_only`。

## 5. 改进算法与实验设计

1. **起始验证。** 对 v0 在 12 个 validation 案例记录每题结果，主验证 seed 固定 `11`。同一运行内为 `validation` 建立按 `(case_id, skill_hash, seed, base_fp)` 去重的结果引用，上一轮晋升者的主验证结果供下一轮作为 incumbent。阶段计划记录这一引用，不复制推理或耗时。
2. **提取反馈。** 用当前技能跑 18 个 feedback 案例。优先选择实际发生的错类，每类最多 2 条，共最多 8 条。给 Improver 的材料含任务摘要、有限工具轨迹、期望与实际差异及失败码。只有通过反馈阶段取得的参考差异可进入改进提示。验证集只用于程序筛选；其答案和轨迹不提供给 Improver。
3. **生成候选。** 每轮独立调用最多 3 次，默认两个改进轮。不同候选使用预注册 seed。拒绝 schema 无效、越权、重复内容或与当前技能摘要相同的候选。在候选清单登记原因。
4. **配对筛选。** 同 `11` seed 下检查 12 个完整验证配对。候选通过数至少比当前版本多 1，且不存在任一案例新增 P0、运行失败数不高于当前技能。排序为 `通过数降序 → P0 案例数升序 → 总工具调用升序 → candidate_id 升序`。结果缺一条或无法配对时禁止晋升；完整记录中的失败保留为零分。
5. **复验与冻结。** 仅第一名和当前技能在相同 validation case 上用预先指定的 `29` seed 重跑，要求仍有至少 1 题净提升，并满足全部门禁。通过才写新版本及 pointer。首轮无晋升、第二轮结束或无可供改进的有效失败，冻结当前技能。两个 seed 可能返回相同结果，报告中如实称为复跑。无晋升保留 v0，工作流可正常结束。
6. **留出评估。** A 为 v0，B 为最终冻结技能。固定模型 digest、基础提示、工具实现、数据和调用预算。每题用固定种子生成 AB 或 BA 顺序，顺序写入清单。两臂使用相同 case seed。即使 B 等于 A，仍分别记录两臂，并注记同配置对照。默认留出 30 题和 10 个活动组，主结论覆盖同类工作流的新案例。按活动组有放回采样 2000 次，每次合并抽中的组后重算案例加权配对百分点，给出探索性 95% 区间和各组结果；区间跨零按证据不足表述。

**预算**。完整运行计划上限 228 次 Solver episode 和 6 次候选生成。计算为 `12 + 2 × (18 + 3 × 12 + 2 × 12) + 2 × 30 = 228`。单 Solver 最多 6 次本地模型请求，6 次候选请求另计，整套上界 1374 次，另有 doctor 探针。请求重试计入各自额度。先用 `doctor --probe-case` 跑一个反馈组案例，确定推理可用性和耗时，再决定全量预算。验证轮的开销与冻结技能单题成本分开报告。中断后如只完成子集，报告注明计划数和实跑数，全量 `verify` 返回失败。

**营销 LoRA 扩展**。阶段 1 的 A/B 固定模型，用于识别技能增益。阶段 2 是本次扩展的独立交付：先由经授权的训练轨迹得到营销 LoRA，再用新冻结的活动组运行「基础模型或营销 LoRA × 人工 SOP 或冻结技能」四臂对照。若阶段 1 留出结果已被查看，阶段 2 必须使用新的留出活动组。上游医疗 checkpoint 不进入营销试验。第一轮候选或静态改写的额外消融可另开运行，不能挤占预注册四臂。

## 6. 状态、幂等和安全

- `run_id` 限定 `[A-Za-z0-9_-]{1,64}`，并拒绝 Windows 保留设备名，绑定 `runs/marketing/<run_id>/`。`base_fp` 含数据/切分/各份 gold 的清单摘要、代码提交与营销源码摘要、规范化环境依赖清单、`schema/grader/tool/prompt` 摘要、模型 tag/digest、后端版本、预算、seed、SOP 摘要和实验模式。依赖清单按已装分发包名称和版本排序，排除 editable 绝对路径，作为可核查的环境记录。`evaluate` 新增 `eval_plan_fp`，绑定 `base_fp`、冻结技能、实际 holdout 参考答案摘要和最终任务顺序。阶段 2 另记录 `lora_train_fp`（训练数据、基础 checkpoint/tokenizer 修订、训练配置、代码与权重摘要）和 `lora_eval_fp`（四臂、适配器摘要、独立留出组、推理栈与顺序）；任一不匹配禁止续跑。系统路径、展示时间不参与内容哈希。
- `state.sqlite` 用事务保存 `episodes` 主键 `(phase, round, skill_hash, arm, case_id, seed)`。`phase` 区分反馈、验证、复验和留出；`arm` 在留出用 A/B。同一次运行、同键仅一条终态，验证缓存命中使用 `source_episode_id` 引用物理记录。先写 `planned`，每题独立提交结果，再导出 JSONL/CSV。在本地 run 目录对 `run.lock` 持有进程生命周期排他锁，Windows 用 `msvcrt.locking` 非阻塞字节锁，POSIX 用 `fcntl.flock` 非阻塞排他锁。进程退出由 OS 释放，能取得锁时 `--resume` 才恢复遗留 `running`。中断前已终态的记录不重跑，模型调用后未落盘的当前题可能重推，但最终仅保留一条。
- 指针晋升写入并提交 SQLite 事务，同时保留所有历史技能。`manifest`、JSON 导出和 `frozen_skill.json` 由数据库状态生成，通过同目录临时文件与 `os.replace` 更新。`evaluate` 读取冻结技能并再验哈希。阶段 2 的适配器登记为不可变版本，加载前验证权重、配置及基础模型身份，四臂记录各自的模型变体。重复 `verify` 为只读。相同 run 指纹冲突时退出非零并建议新建 run ID，避免覆盖复用。
- 工具仅访问当前数据目录与授权视图。原始文本入库前去个人信息，默认执行记录只存 ID、脱敏片段摘要、结构化参数、错误类别和统计。报告不内嵌原始日志。营销 LoRA 权重视作可能记忆训练文本的敏感产物，需记录训练数据权属、访问范围、保留期和删除流程。外部云模型和跨机器传真实业务数据需要独立确认和权限。交接 ZIP 只含本方案文档。

## 7. 阶段 1 CLI 与产物

| 子命令 | 参数和动作 | 产物或成功判据 |
|---|---|---|
| `fixtures` | `--out <dataset> --seed <int>`。固定格式生成，目标已存在只允许验证一致，否则失败。 | 数据契约所列文件非空，60 题、20 组及各分组数符合规范。 |
| `doctor` | `--config <yaml> --dataset <dir> --backend replay|ollama`。验配置、哈希、切分、包资源和模型能力。可加 `--probe-case <case_id>` 在 feedback 集做单题本地能力探针。 | 检查逐项有状态；Ollama 模式具备 digest 与结构化探针结果；回放模式网络调用为零。 |
| `improve` | 上述通用参数加 `--run-id <id>`、可选 `--resume`。接受数据后只读取反馈/验证视图。 | `manifest.json`、`state.sqlite`、`candidates.jsonl`、`skills/*.json`、`frozen_skill.json`。候选可零晋升。 |
| `evaluate` | 通用参数加 `--run-id <id>`、可选 `--resume`。读取并匹配上述冻结记录。 | `case_results.jsonl`、`paired.csv`、`metrics.json`、`report.md`。标准合成集 30 个 holdout 产生 60 条 A/B 记录，授权快照按其清单数量验证。 |
| `verify` | `--run-id <id> --expect-backend replay|ollama`，通过配置可指定 `runs_root`。默认按冻结逐题记录复算聚合；可加 `--dataset <dir>` 重判逐题并复算。 | 文件可读非空，逐条配对、哈希、冻结指针、阶段边界和报告数值一致。 |
| `analyze` | `--config/--dataset/--backend/--run-id`，可加 `--skill-run-id` 和 `--resume`。接受仅含核心文件、没有 gold 的本地快照。 | `runs/marketing-analysis/<run-id>/analysis_results.jsonl`、摘要和技能记录；所有答案标记待人工审核。`verify --expect-experiment analysis` 可核对状态。 |

从 repo root 执行，默认 `configs/marketing_voc.yaml` 内 `runs_root: runs/marketing`。本节命令属于阶段 1；`doctor/improve/evaluate/analyze` 均显式要求 `--config`、`--dataset` 和 `--backend replay|ollama`，`verify` 可选 `--config` 以读取自定义 `runs_root`。`analyze` 是离线待审核输出，回放后端只作工程演示。阶段 2 的独立训练和四臂命令见第 10 节，不改变阶段 1 的默认行为。配置建议含 `schema_version`、`runs_root`、`model {base_url,name,temperature,num_ctx,num_predict}`、`limits {episode_seconds,max_model_calls,max_tool_calls,concurrency}`、`improvement {rounds,candidates,validation_seed,confirm_seed,max_feedback_items}`、`evaluation {seed,bootstrap_seed,bootstrap_samples}`。仅后端名称由 CLI 决定。

```yaml
schema_version: 1
runs_root: runs/marketing
model:
  base_url: http://127.0.0.1:11434
  name: qwen2.5:3b
  temperature: 0
  num_ctx: 8192
  num_predict: 1024
limits:
  episode_seconds: 120
  max_model_calls: 6
  max_tool_calls: 5
  concurrency: 1
improvement:
  rounds: 2
  candidates: 3
  validation_seed: 11
  confirm_seed: 29
  max_feedback_items: 8
evaluation:
  seed: 20261208
  bootstrap_seed: 51
  bootstrap_samples: 2000
```

退出码约定 `0` 为阶段产物与内部校验通过，`2` 为输入、契约或指纹错误，`3` 为后端不可用或技术失败导致试验无效（至少任一臂全无有效模型回复，或不能生成必要记录/冻结），`4` 为可读取产物的完整性或复算失败。案例级失败留在分母，完整的对照结果允许无净提升。`verify` 回放产物成功与真实模型实测分别展示。

## 8. 实施顺序和验收

| 次序 | 实现范围 | 过关实证 |
|---|---|---|
| 1 | 固定上游提交，增加独立入口、依赖、资源和四旧命令冒烟。 | `python -m medicalrsi --help` 保留四个旧入口，营销入口加载；构建 wheel 验资源。 |
| 2 | 数据生成、契约、SQL 工具与评分器。 | 两次生成的文件 SHA-256 一致；案例总数、分组无交叉，手算金样全部通过。 |
| 3 | ReplayBackend、Solver、技能状态与晋升、最终配对和报告。 | `fixtures → doctor → improve → evaluate → verify` 全通过，CI 断言 socket 零访问，试造失败会在 `verify` 返回非零。 |
| 4 | OllamaBackend 与 doctor、运行日志和测试预算。 | 在接手机器记录真实模型摘要和探针，低成本路径可执行；实现阶段报告成功样本与错误样本而非只截图。 |
| 5 | 最终 A/B、恢复/重复验证、作品集。 | 实际模型每臂 30 条，报告数字逐题可重算。公开文本注明合成/授权数据、上游出处、运行版本和样本量。 |
| 6 | 营销 LoRA 数据整理与训练链路。 | 有训练来源与授权记录、活动组隔离检查、可重建训练清单；小型合成训练只标技术冒烟。适配器及其基础模型/tokenizer 摘要可核对。 |
| 7 | PEFT 推理后端及四臂冻结试验。 | 同一推理栈运行基础模型和营销 LoRA；四臂记录齐全，逐题与汇总可复算；阶段 1 的留出若已查看则用新留出活动组。 |
| 8 | 营销 LoRA 发布门禁与回退演练。 | 无论效果正负都交付完整实验；只有达到预先登记的业务指标且无新增 P0 才登记可供试点的适配器，保留基础模型一键回退。 |

新项目的程序测试按 L3 设计，L0–L2 累加并独立复核。真实授权数据端到端及可选对外发布在具备授权与数据条件后按适用等级验证。计划覆盖 D1–D12 中适用项；D8 区分回放、真实模型合成基准和真实业务快照。阶段 2 的合成训练冒烟也不得写成真实业务 LoRA 收益。新增源码按仓库要求写相对路径文件头、创建日期与作者、公开接口文档注释和关键流程解释。接手机器据此产出可逐项打勾的 `tasks.md`。

### 必做用例

| 场景 | 预期 |
|---|---|
| 四条转载构成一个簇并有两条原创 | canonical 计数 3，引证每簇一条；原始计数 6 仅作诊断。 |
| 上期 10/100，本期 25/500 | `share_bp=1000/500`，`delta_bp=-500`，`direction=down`。 |
| 时间戳等于开始、等于结束；条款晚于 `as_of` | 开始计入、结束排除、未来条款不可见。 |
| 别名冲突、版本缺失、完整采集零条、来源缺失 | 产品冲突留待确认；缺版本进入 unknown；零分子与缺失窗口状态分开。 |
| 错范围/不存在的引用、尝试传任意 SQL、模型输出错误 JSON | 记相应失败码，拒绝越权，案例进分母。 |
| 验证仅提升一题却新增 P0，或在复验丢失提升 | 拒绝晋升，冻结原技能仍可评估。 |
| 重复运行、改数据 hash 后续跑、模拟分段落盘中断 | 同指纹续跑无重复终态；指纹不符非零；中断修复并复算产物。 |
| 空 `case_results`、篡改 `paired.csv`、模型模式误用回放产物 | `verify` 非零。 |
| 真实模型没有净提升 | 完整实验可交付，报告结果和失败原因，不将候选晋升或显著提升作为造数门槛。 |

## 9. 作品集与履历表达

- 提供一组可复跑命令、一份冻结数据清单和一张 A/B 表。展示一条失败轨迹、一条技能差异、一个改后通过或依旧失败的新案例。报告明确本地模型 tag/digest、分组数、每臂 N、通过数、差值、证据错误和延迟。
- 营销 LoRA 扩展另外提供训练数据的权属与分组摘要、基础模型及适配器版本和四臂表。技能效果、LoRA 效果与组合效果分别报告；若只在合成数据上训练或评测，不宣称真实业务增益。
- 跑出实际数据后的表述示例：**基于 MedicalRSI 设计新品 VOC 诊断 Agent，实现从失败轨迹生成营销工作流技能、按验证集配对复验和版本管理；在 X 个独立活动的 N 个留出案例上，固定模型与工具测得关键事实通过率 A/N → B/N，核对证据错误与调用开销。** 用实测替换变量，数据源若为合成基准，在同一句写明。
- 公开派生代码保留原作者 MIT 版权、许可全文和论文引用。公开包按白名单打包营销代码与可发布材料。医疗任务及评分器的许可独立处理。 [上游 MIT](https://github.com/REAL-Lab-NU/MedicalRSI/blob/f3584ea1cd2919add8ae40c7738d25022e74b07a/LICENSE) · [上游数据许可说明](https://github.com/REAL-Lab-NU/MedicalRSI/blob/f3584ea1cd2919add8ae40c7738d25022e74b07a/README.md#L202-L204) · [论文](https://arxiv.org/abs/2611.26806)

## 10. 营销 LoRA 扩展规格

本节是阶段 2 的新增实施范围，阶段 1 的回放与固定模型技能实验须仍能独立运行。营销 LoRA 是 **Solver 的可选模型适配器**，不是替代技能、SQL 工具或评分器。它的训练目标是改善任务动作选择、工具结果使用、结构化输出和证据表达；计数、比例及有效条款仍由确定性工具计算并经独立评分器核验。Improver 保持基础模型与提示不变，以免训练效果和候选生成效果混在一起。医疗 LoRA 权重不迁入，也不删除上游训练源码。

### 10.1 训练数据和隔离

| 输入/产物 | 契约 |
|---|---|
| `lora_source_manifest.json`、`reviewed_trajectories.jsonl` | 来源目录须有经专家复核的逐回合 Solver 轨迹及清单；只给帖子、条款和案例而没有正确目标动作，不足以启动监督训练。清单记录 `source_kind`、来源与使用授权、脱敏方式、保留期、输入文件 SHA-256、活动组与同源文本簇、任务类型分布、标注/复核状态。未经授权的业务素材不得进入训练。 |
| `train_actions.jsonl`、`validation_actions.jsonl` | 一行一个 Solver 回合：`sample_id/group_id/case_id/task_type/turn_index`、当时可见的消息与工具观测、经复核的目标动作。目标动作须通过 `action.schema.json`，最终答复还须通过 `answer.schema.json`。训练损失只作用于目标 assistant 动作，不作用于系统提示、用户输入或工具观测。 |
| `lora_split.json` | 按 `campaign_id`、共享快照、线程、转载连通分量和标准化正文簇划分 train/validation；任何关联不得跨集合。训练导出不包含最终留出文件路径、参考答案或其文本。 |
| `lora_prepared_manifest.json` | 记录导出脚本、规范版本、清洗与过滤计数、各文件哈希、有效样本与独立活动组数、三类任务覆盖情况。空集、重复主键、未复核目标和串组均失败。 |

训练样本来自经授权并脱敏的营销历史轨迹，或独立生成的合成轨迹。阶段 1 的 18 个 feedback 案例只能用于链路冒烟或辅助分析，不能单独作为“营销 LoRA 已有效”的训练依据。合成训练和合成留出即使通过，也只支持合成基准上的技术结论；真实业务收益另需真实、经授权且时间上后续采集的活动验证。对同一基础模型或训练配置做选择时只看训练/验证集，最终留出不得参与调参。若阶段 1 留出结果已被查看，则为阶段 2 冻结新的活动组及参考答案。

### 10.2 训练与适配器登记

- `configs/marketing_lora.yaml` 必填基础 checkpoint 的仓库标识、**不可变修订号**、tokenizer 修订号、许可证核查结果、本地缓存路径、训练数据清单、PEFT 超参数、种子和资源上限。`qwen2.5:3b` 是阶段 1 的 Ollama 演示标签，不能据此推断与训练 checkpoint 字节相同；训练前用 `lora doctor` 核验实际架构、tokenizer、可用显存与加载格式。
- 采用监督微调（SFT）加 PEFT LoRA；基础模型参数冻结，只保存适配器权重。起点配置可用 `r=16`、`alpha=32`、`dropout=0.05`、目标模块 `q_proj/v_proj`，最大序列长度、batch、学习率和训练轮数由目标机探针及验证结果确定并预先记录。任何参数调整创建新的训练 run ID。首版不做 GRPO、在线自训练或自动写入生产模型。
- 训练与评测环境依赖明确锁定。Windows 的纯回放与 Ollama 阶段不受训练环境影响；GPU 训练可在经核验的本机 Linux/WSL2 或兼容的 Windows 环境运行。权重、tokenizer、配置、代码提交、数据摘要、依赖版本、硬件、随机种子、步数和中断原因进入 `runs/marketing-lora/<train-run-id>/manifest.json`。
- 训练 run 保存 `adapter_config.json`、适配器权重、权重 SHA-256、训练/验证损失、数据计数及 `adapter_registry.json`。登记项包含适配器 ID、基础模型与 tokenizer 身份、训练清单摘要、审查状态；加载前逐项校验。不把原始帖子、参考答案或个人信息写入日志和公开适配器包。适配器可能记忆训练内容，发布前需做泄漏检查和数据权属复核。

### 10.3 推理协议与四臂评测

`PeftBackend` 在同一环境中加载同一个基础 checkpoint，按 arm 决定是否挂载营销 LoRA。四臂共用 tokenizer、量化方式、系统提示、工具版本、温度、seed、上下文长度、调用预算和评分器。适配器仅影响 Solver；Improver 不参加最终留出推理。不得把 Ollama 基础模型的结果与另一套 PEFT/Transformers 推理栈的适配器结果直接当作 LoRA 净收益。

| 臂 | Solver 模型 | 技能 | 主要用途 |
|---|---|---|---|
| A | 固定基础模型 | 人工 SOP `v0` | 共同基线 |
| B | 固定基础模型 | 阶段 1 冻结技能 | 测技能相对 A 的效果 |
| C | 基础模型 + 营销 LoRA | 人工 SOP `v0` | 测 LoRA 相对 A 的效果 |
| D | 基础模型 + 营销 LoRA | 阶段 1 冻结技能 | 测组合效果及 LoRA 相对 B 的增量 |

至少预先冻结 10 个独立新活动组、每组三类任务共 30 个留出案例；若真实快照不足，报告实际组数与统计限制，不降低分组隔离规则。四臂同题同 seed，顺序预先随机并记录；完整标准集应有 **4 × 30 = 120** 条终态记录。每条故障仍进该臂分母。报告 A/B、A/C、B/D、C/D 的逐题转化、通过率百分点、P0 证据错误、运行失败、调用数和延迟，并按活动组重采样给出探索性区间。四臂与来源清单须在打开留出参考答案前登记。若对 LoRA 重新运行 Improver，应另开实验和留出组，不能把重新学到的技能混入此四臂比较。

**技术验收与发布分开**：训练、四臂完整记录和独立复算成功即可交付实验，即使 LoRA 无提升或退化。是否允许试点使用，由事先登记的真实业务指标、P0 不增加、运行失败不恶化、延迟/成本预算、数据权属与人工审核共同决定。未过门禁的适配器保留为实验产物，默认推理指向基础模型；通过门禁后仍保留按适配器 ID 回退。

### 10.4 计划命令与验收产物

这些命令由接手实施阶段新增，交接 ZIP 中尚无可执行源码：

```powershell
& $marketingPy -m medicalrsi.marketing lora doctor --config configs/marketing_lora.yaml
& $marketingPy -m medicalrsi.marketing lora prepare --config configs/marketing_lora.yaml --source data/marketing/private/lora-source-v1 --out data/marketing/generated/lora-prepared-v1
& $marketingPy -m medicalrsi.marketing lora train --config configs/marketing_lora.yaml --train-data data/marketing/generated/lora-prepared-v1 --run-id marketing-lora-v1
& $marketingPy -m medicalrsi.marketing lora verify --run-id marketing-lora-v1
& $marketingPy -m medicalrsi.marketing evaluate --experiment lora-2x2 --config configs/marketing_lora.yaml --dataset data/marketing/generated/lora-holdout-v1 --backend peft --adapter-run-id marketing-lora-v1 --skill-run-id ollama-v1 --run-id lora-2x2-v1
& $marketingPy -m medicalrsi.marketing verify --run-id lora-2x2-v1 --expect-backend peft --expect-experiment lora-2x2
```

`prepare` 的 `--source` 只能指向已核验权属且含专家复核轨迹的本地目录；合成链路冒烟可在配置中改用另建的合成源。上例的 `lora-source-v1` 和 `lora-holdout-v1` 均为计划路径，当前交接包并不提供。`--skill-run-id` 须指向阶段 1 的冻结技能且该技能未接触本次留出。四臂清单、适配器/基础权重身份、逐题结果与 `metrics.json`、`report.md` 一同保存在新的评测 run 下。`verify` 检查 120 条终态、每题四臂、分母、哈希、训练/留出隔离、报告复算与后端身份；案例业务失败不导致技术验收失败。
