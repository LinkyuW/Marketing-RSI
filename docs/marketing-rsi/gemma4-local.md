# 本机 Ollama Gemma 4 试验

2026-12-08 · 仅使用合成数据

## 已验证的推理

项目的 Ollama 默认模型已设为 `gemma4:26b`。本机 Ollama `0.40.21` 返回的模型摘要为 `08ae7ec1744bd7f451c4a530afb39d2673ad9d07a8369b8a33a3613b41212a68`；模型格式是 Q4_K_M 量化的 GGUF，参数量约 25.2B。Solver 通过本机 Ollama API 调用模型、读取范围受限的只读工具，再输出带证据的结构化建议。输出关闭思考模式，以便取得 JSON 正文；提示词写明基点计算和原样复制条款值；最终答案会拒绝引用未读过的证据。

在 `synthetic-20261208-v1` 上，18 道反馈题通过 18 道，30 道留出题通过 30 道。留出题涵盖趋势、版本、条款各 10 道；30 道累计模型执行时间约 94 秒，中位每题约 2.95 秒，最长约 5.88 秒。这是**真实 Gemma 推理在合成题上的结果**，不是脚本回放，也不能代表真实帖子上的准确率。原始逐题记录和模型摘要另存于交付目录的 `gemma4-local-probe-20261208.json` 与 `gemma4-synthetic-holdout-20261208.json`。

从仓库根目录运行一题：

```powershell
python -m pip install -e ".[marketing]"
python -m medicalrsi.marketing fixtures --out data/marketing/generated/synthetic-v1 --seed 20261208
python -m medicalrsi.marketing doctor --config configs/marketing_voc.yaml --dataset data/marketing/generated/synthetic-v1 --backend ollama --probe-case SYN-20261208-G01-claim
```

需先在 Ollama 中安装并启动 `gemma4:26b`，服务地址为配置中的 `http://127.0.0.1:11434`。命令会核对模型是否存在，并打印这一题的状态、调用次数、耗时与评分。

## LoRA 目前的边界

以下是 2026-12-08 对 Gemma 4 的检查记录；营销 LoRA 的默认训练基座后来改为 Qwen2.5-3B-Instruct，当前状态见[实现记录](implementation-status.md)。

本机 Ollama 的 `gemma4:26b` 是推理用 GGUF，不能直接交给当前的 Transformers/PEFT 训练器。当时配置下，`lora doctor` 的结果为 `ready=false`：没有匹配的可训练模型权重和固定修订号，当时的 Python 环境也没有 PyTorch、Transformers、PEFT。现有训练代码会以 BF16/FP16 加载整个基础模型；25.2B 参数的 BF16 权重本身约需 47 GiB，超过本机约 32 GiB 显存，尚未计入训练激活值。因此**没有训练出营销 LoRA，也没有证明这台机器能训练此模型**。

若继续以 Gemma 4 为基础训练，需要先取得与 Ollama 模型架构、分词器匹配且允许微调的可训练 checkpoint，固定版本；再采用经过 Gemma 4 MoE 兼容性验证的低显存 QLoRA 或其他训练方案，安装依赖并测实际显存。训练数据需是获授权、人工复核过的营销轨迹；合成数据只适合工程试验。训练完成后，还要验证适配器能否在目标推理栈加载，并把基础模型与适配器在同一推理栈上比较。当前四臂回放只是实验流程验证。
