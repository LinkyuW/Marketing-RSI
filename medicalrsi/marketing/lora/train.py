"""Train and register a local marketing Solver adapter with PEFT LoRA."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

import yaml

from medicalrsi.marketing.contracts import ContractError, digest, file_sha, read_json, validate_run_id, write_json
from medicalrsi.marketing.lora.prepare import load_prepared


def load_lora_config(path: str | Path) -> dict[str, Any]:
    """Load the optional training configuration without importing GPU libraries."""
    try:
        config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ContractError(f"invalid LoRA config: {exc}") from exc
    if not isinstance(config, dict) or set(config) != {"schema_version", "runs_root", "evaluation_runs_root", "base_model", "training", "inference"} or config["schema_version"] != 1:
        raise ContractError("invalid LoRA config sections")
    base = config["base_model"]
    if not isinstance(base, dict) or set(base) != {"id", "revision", "local_path", "tokenizer_revision"}:
        raise ContractError("invalid base_model config")
    if not isinstance(config["training"], dict) or not isinstance(config["inference"], dict):
        raise ContractError("training and inference must be objects")
    training = config["training"]
    for key in ("seed", "rank", "alpha", "max_seq_length", "epochs", "max_steps", "gradient_accumulation"):
        if type(training.get(key)) is not int or training[key] < (0 if key == "seed" else 1):
            raise ContractError(f"training.{key} must be a positive integer")
    if not isinstance(training.get("dropout"), (int, float)) or not 0 <= training["dropout"] < 1:
        raise ContractError("training.dropout must be between 0 and 1")
    if not isinstance(training.get("learning_rate"), (int, float)) or training["learning_rate"] <= 0:
        raise ContractError("training.learning_rate must be positive")
    if not isinstance(training.get("target_modules"), list) or not training["target_modules"] or any(not isinstance(item, str) or not item for item in training["target_modules"]):
        raise ContractError("training.target_modules must be nonempty")
    if type(training.get("require_cuda")) is not bool:
        raise ContractError("training.require_cuda must be boolean")
    inference = config["inference"]
    for key in ("max_new_tokens", "episode_seconds", "max_model_calls", "max_tool_calls", "bootstrap_samples"):
        if type(inference.get(key)) is not int or inference[key] < (0 if key == "bootstrap_samples" else 1):
            raise ContractError(f"inference.{key} must be a positive integer")
    return config


def doctor(config: dict[str, Any]) -> dict[str, Any]:
    """Report local checkpoint, dependency and accelerator readiness."""
    base = config["base_model"]
    path = Path(base["local_path"]).resolve()
    revisions_pinned = all(isinstance(base[key], str) and re.fullmatch(r"[0-9a-f]{40}", base[key]) for key in ("revision", "tokenizer_revision"))
    result: dict[str, Any] = {"model_id": base["id"], "local_path": str(path), "checkpoint_present": (path / "config.json").is_file(), "revisions_pinned": revisions_pinned, "torch_available": False, "transformers_available": False, "peft_available": False, "cuda_available": False}
    try:
        import torch
        result["torch_available"] = True
        result["torch_version"] = torch.__version__
        result["cuda_available"] = torch.cuda.is_available()
        if result["cuda_available"]:
            result["device"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    try:
        import transformers  # noqa: F401
        result["transformers_available"] = True
    except ImportError:
        pass
    try:
        import peft  # noqa: F401
        result["peft_available"] = True
    except ImportError:
        pass
    result["ready"] = bool(result["checkpoint_present"] and result["revisions_pinned"] and result["torch_available"] and result["transformers_available"] and result["peft_available"] and (result["cuda_available"] or not config["training"]["require_cuda"]))
    return result


def _base_hashes(path: Path) -> dict[str, str]:
    files = sorted([*path.glob("*.json"), *path.glob("*.safetensors"), *path.glob("*.model"), *path.glob("*.bin")])
    if not files or not (path / "config.json").is_file():
        raise ContractError("base checkpoint is incomplete")
    return {file.name: file_sha(file) for file in files}


def _encoded(tokenizer: Any, row: dict[str, Any], max_seq_length: int) -> tuple[list[int], list[int]]:
    prompt = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True)
    target = json.dumps(row["target_action"], ensure_ascii=False, separators=(",", ":")) + tokenizer.eos_token
    prefix = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    suffix = tokenizer(target, add_special_tokens=False)["input_ids"]
    if len(prefix) + len(suffix) > max_seq_length:
        raise ContractError(f"LoRA sample exceeds max_seq_length: {row['sample_id']}")
    return prefix + suffix, [-100] * len(prefix) + suffix


def train_adapter(config: dict[str, Any], prepared_root: str | Path, run_id: str) -> dict[str, Any]:
    """Fine-tune only adapter weights; never read a final holdout dataset."""
    validate_run_id(run_id)
    readiness = doctor(config)
    if not readiness["ready"]:
        raise ContractError(f"LoRA environment not ready: {readiness}")
    prepared, train_rows, validation_rows = load_prepared(prepared_root)
    if not train_rows or not validation_rows:
        raise ContractError("LoRA training needs nonempty train and validation actions")
    run_dir = Path(config["runs_root"]) / run_id
    if run_dir.exists():
        raise ContractError("LoRA run already exists; use a new run ID")
    run_dir.mkdir(parents=True)
    base_path = Path(config["base_model"]["local_path"]).resolve()
    base_hashes = _base_hashes(base_path)
    manifest = {
        "schema_version": 1, "status": "started", "run_id": run_id,
        "config": config, "prepared_manifest_sha": file_sha(Path(prepared_root) / "lora_prepared_manifest.json"),
        "source_kind": prepared["source_kind"], "train_groups": prepared["train_groups"], "validation_groups": prepared["validation_groups"],
        "train_samples": len(train_rows), "validation_samples": len(validation_rows), "base_file_hashes": base_hashes,
    }
    write_json(run_dir / "manifest.json", manifest)
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ContractError(f"install the marketing-train extra in a compatible environment: {exc}") from exc
    settings = config["training"]
    torch.manual_seed(settings["seed"])
    random.seed(settings["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(settings["seed"])
    tokenizer = AutoTokenizer.from_pretrained(base_path, local_files_only=True, trust_remote_code=False)
    if tokenizer.eos_token is None:
        raise ContractError("base tokenizer has no EOS token")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(base_path, local_files_only=True, trust_remote_code=False, torch_dtype=dtype)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=settings["rank"], lora_alpha=settings["alpha"], lora_dropout=settings["dropout"], target_modules=settings["target_modules"], task_type="CAUSAL_LM"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    encoded_train = [_encoded(tokenizer, row, settings["max_seq_length"]) for row in train_rows]
    encoded_val = [_encoded(tokenizer, row, settings["max_seq_length"]) for row in validation_rows]
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=settings["learning_rate"])
    metrics: list[dict[str, Any]] = []
    steps = 0
    best_validation = float("inf")
    adapter_dir = run_dir / "adapter"
    def loss_for(sample: tuple[list[int], list[int]]) -> Any:
        ids, labels = sample
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        target = torch.tensor([labels], dtype=torch.long, device=device)
        mask = torch.ones_like(input_ids)
        return model(input_ids=input_ids, attention_mask=mask, labels=target).loss
    for epoch in range(settings["epochs"]):
        order = list(range(len(encoded_train)))
        random.Random(settings["seed"] + epoch).shuffle(order)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        accumulated = 0
        for index in order:
            loss = loss_for(encoded_train[index]) / settings["gradient_accumulation"]
            loss.backward()
            accumulated += 1
            if accumulated < settings["gradient_accumulation"]:
                continue
            torch.nn.utils.clip_grad_norm_((parameter for parameter in model.parameters() if parameter.requires_grad), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            steps += 1
            metrics.append({"step": steps, "epoch": epoch + 1, "train_loss": round(float(loss.detach().cpu()) * settings["gradient_accumulation"], 6)})
            accumulated = 0
            if steps >= settings["max_steps"]:
                break
        if accumulated and steps < settings["max_steps"]:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            steps += 1
        model.eval()
        with torch.no_grad():
            validation_loss = sum(float(loss_for(sample).detach().cpu()) for sample in encoded_val) / len(encoded_val)
        metrics.append({"epoch": epoch + 1, "validation_loss": round(validation_loss, 6), "steps": steps})
        if validation_loss < best_validation:
            best_validation = validation_loss
            model.save_pretrained(adapter_dir, safe_serialization=True)
        if steps >= settings["max_steps"]:
            break
    if steps == 0:
        raise ContractError("LoRA training completed no optimizer steps")
    adapter_files = {path.name: file_sha(path) for path in sorted(adapter_dir.iterdir()) if path.is_file()}
    if "adapter_config.json" not in adapter_files or not any(name.endswith(".safetensors") for name in adapter_files):
        raise ContractError("LoRA adapter files are incomplete")
    (run_dir / "training_metrics.jsonl").write_bytes(b"".join((json.dumps(row, sort_keys=True) + "\n").encode("utf-8") for row in metrics))
    registry = {"adapter_id": run_id, "base_model": config["base_model"], "adapter_files": adapter_files, "source_kind": prepared["source_kind"], "release_status": "engineering_only" if prepared["source_kind"] == "synthetic" else "unreviewed"}
    write_json(run_dir / "adapter_registry.json", registry)
    manifest.update({"status": "complete", "optimizer_steps": steps, "best_validation_loss": round(best_validation, 6), "adapter_sha": digest(adapter_files)})
    write_json(run_dir / "manifest.json", manifest)
    return manifest


def verify_adapter(run_dir: str | Path) -> dict[str, Any]:
    """Check adapter and pinned base identity without loading model weights."""
    run_dir = Path(run_dir)
    manifest = read_json(run_dir / "manifest.json")
    registry = read_json(run_dir / "adapter_registry.json")
    if manifest.get("status") != "complete" or registry.get("adapter_id") != manifest.get("run_id"):
        raise ContractError("incomplete LoRA run")
    actual = {path.name: file_sha(path) for path in sorted((run_dir / "adapter").iterdir()) if path.is_file()}
    if actual != registry["adapter_files"] or digest(actual) != manifest["adapter_sha"]:
        raise ContractError("LoRA adapter hash mismatch")
    return {"adapter_id": manifest["run_id"], "adapter_sha": manifest["adapter_sha"], "source_kind": manifest["source_kind"], "release_status": registry["release_status"]}
