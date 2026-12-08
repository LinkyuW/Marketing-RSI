"""Same-stack local PEFT inference for base and marketing adapter arms."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from medicalrsi.marketing.backend import BackendError, ModelReply
from medicalrsi.marketing.contracts import ContractError, read_json
from medicalrsi.marketing.lora.train import verify_adapter


class PeftBackend:
    """Load the pinned base checkpoint with or without one verified adapter."""

    name = "peft"

    def __init__(self, config: dict[str, Any], adapter_run_dir: Path | None = None) -> None:
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ContractError(f"PEFT inference dependencies unavailable: {exc}") from exc
        self.torch = torch
        self.config = config
        base = config["base_model"]
        base_path = Path(base["local_path"]).resolve()
        if not (base_path / "config.json").is_file():
            raise ContractError("local base checkpoint missing")
        if adapter_run_dir is not None:
            self.adapter_identity = verify_adapter(adapter_run_dir)
            registry = read_json(adapter_run_dir / "adapter_registry.json")
            if registry["base_model"] != base:
                raise ContractError("adapter was trained against a different base model")
            self.variant = "marketing_lora"
        else:
            self.adapter_identity = None
            self.variant = "base"
        self.tokenizer = AutoTokenizer.from_pretrained(base_path, local_files_only=True, trust_remote_code=False)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16 if torch.cuda.is_available() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(base_path, local_files_only=True, trust_remote_code=False, torch_dtype=dtype)
        if adapter_run_dir is not None:
            model = PeftModel.from_pretrained(model, adapter_run_dir / "adapter", is_trainable=False)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()

    def identity(self) -> dict[str, Any]:
        return {"backend": "peft", "variant": self.variant, "base_model": self.config["base_model"], "adapter": self.adapter_identity}

    def complete(self, role: str, messages: list[dict[str, str]], schema: dict[str, Any], context: dict[str, Any]) -> ModelReply:
        if role != "solver":
            raise ContractError("PEFT marketing adapter is only used for Solver inference")
        started = time.monotonic()
        prompted = [dict(message) for message in messages]
        prompted[0]["content"] += "\nReturn one JSON object satisfying this schema: " + json.dumps(schema, separators=(",", ":"))
        rendered = self.tokenizer.apply_chat_template(prompted, tokenize=False, add_generation_prompt=True)
        encoded = self.tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(self.device)
        try:
            with self.torch.no_grad():
                output = self.model.generate(**encoded, do_sample=False, max_new_tokens=self.config["inference"]["max_new_tokens"], pad_token_id=self.tokenizer.eos_token_id)
        except RuntimeError as exc:
            raise BackendError(f"PEFT inference failed: {exc}") from exc
        new_tokens = output[0][encoded["input_ids"].shape[1]:]
        raw = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ContractError(f"PEFT model returned invalid JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise ContractError("PEFT model returned a non-object")
        return ModelReply(payload, int(new_tokens.shape[0]), int((time.monotonic() - started) * 1000))
