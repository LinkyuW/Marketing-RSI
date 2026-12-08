"""Validate marketing configuration, model actions, answers and skills."""

from __future__ import annotations

import hashlib
import json
import re
from importlib import resources
from pathlib import Path
from typing import Any

import jsonschema
import yaml


class ContractError(ValueError):
    """An input violates a versioned marketing contract."""


TASK_TYPES = ("trend", "version", "claim")
STEP_IDS = (
    "resolve_scope", "count_canonical", "compare_share", "inspect_versions",
    "check_claim_terms", "verify_evidence", "request_missing_data",
)
CHECK_IDS = (
    "require_denom", "separate_unknown", "cite_per_fact",
    "require_same_coverage", "verify_latest_claim",
)
RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
WINDOWS_DEVICES = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def canonical_bytes(value: Any) -> bytes:
    """Return a stable UTF-8 JSON encoding for hashes and artifacts."""
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def digest(value: Any) -> str:
    """Hash a JSON-compatible object."""
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_sha(path: Path) -> str:
    """Hash a file without loading the entire file into memory."""
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> Any:
    """Read strict JSON, rejecting non-finite values."""
    try:
        return json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise ContractError(f"Invalid JSON {path}: {exc}") from exc


def write_json(path: Path, value: Any) -> None:
    """Write canonical JSON atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(canonical_bytes(value))
    tmp.replace(path)


def resource_json(name: str) -> Any:
    """Load a packaged JSON schema or baseline skill."""
    text = resources.files("medicalrsi.marketing.resources").joinpath(name).read_text(encoding="utf-8")
    return json.loads(text)


def resource_text(name: str) -> str:
    """Load a packaged prompt template."""
    return resources.files("medicalrsi.marketing.resources").joinpath(name).read_text(encoding="utf-8")


def _validate(schema_name: str, value: Any) -> None:
    try:
        jsonschema.validate(value, resource_json(schema_name))
    except jsonschema.ValidationError as exc:
        raise ContractError(f"{schema_name}: {exc.message}") from exc


def validate_action(action: Any) -> dict[str, Any]:
    """Validate a complete model action, including any final answer."""
    _validate("action.schema.json", action)
    if action["type"] == "final":
        validate_answer(action["answer"])
    return action


def validate_answer(answer: Any) -> dict[str, Any]:
    """Validate the common answer envelope and task-specific fields."""
    _validate("answer.schema.json", answer)
    task = answer["task_type"]
    if task not in TASK_TYPES:
        raise ContractError(f"unknown task_type: {task}")
    finding = answer["findings"]
    required = {
        "trend": {"current", "reference", "delta_bp", "direction"},
        "version": {"issue_posts", "by_version", "unknown_count"},
        "claim": {"claim_field", "creative_value", "terms_value", "consistency"},
    }[task]
    if set(finding) != required:
        raise ContractError(f"{task} findings must have exactly {sorted(required)}")
    if task == "trend":
        for key in ("current", "reference"):
            if set(finding[key]) != {"issue_posts", "total_posts", "share_bp"}:
                raise ContractError(f"invalid {key} fields")
        if finding["direction"] not in {"up", "down", "flat", "unknown"}:
            raise ContractError("invalid direction")
    elif task == "version":
        if not isinstance(finding["by_version"], list):
            raise ContractError("by_version must be a list")
        for row in finding["by_version"]:
            if not isinstance(row, dict) or set(row) != {"version_id", "count"}:
                raise ContractError("invalid version bucket")
    elif finding["consistency"] not in {"consistent", "conflict", "unknown"}:
        raise ContractError("invalid consistency")
    return answer


def validate_skill(skill: Any) -> dict[str, Any]:
    """Validate a bounded, non-case-specific SOP skill."""
    _validate("skill.schema.json", skill)
    if len({json.dumps(step, sort_keys=True) for step in skill["steps"]}) != len(skill["steps"]):
        raise ContractError("duplicate step")
    if len(set(skill["checks"])) != len(skill["checks"]):
        raise ContractError("duplicate check")
    for note in skill["notes"]:
        if re.search(r"SYN-\d|syn-post-|\b\d{3,}\b", note):
            raise ContractError("skill note appears to contain a case identifier or answer number")
    return skill


def validate_run_id(run_id: str) -> str:
    """Reject path traversal and Windows device names."""
    if not RUN_ID_RE.fullmatch(run_id) or run_id.upper() in WINDOWS_DEVICES:
        raise ContractError("run_id must be 1-64 ASCII letters, digits, '_' or '-' and not a device name")
    return run_id


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a local YAML configuration with explicit known sections."""
    try:
        cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ContractError(f"Invalid config: {exc}") from exc
    if not isinstance(cfg, dict) or set(cfg) != {"schema_version", "runs_root", "model", "limits", "improvement", "evaluation"}:
        raise ContractError("config must contain exactly schema_version, runs_root, model, limits, improvement, evaluation")
    if cfg["schema_version"] != 1:
        raise ContractError("unsupported config schema_version")
    if not isinstance(cfg["runs_root"], str) or not cfg["runs_root"]:
        raise ContractError("runs_root must be a nonempty path")
    for section in ("model", "limits", "improvement", "evaluation"):
        if not isinstance(cfg[section], dict):
            raise ContractError(f"{section} must be an object")
    if cfg["limits"].get("max_model_calls", 0) < 1 or cfg["limits"].get("max_tool_calls", 0) < 1:
        raise ContractError("model and tool budgets must be positive")
    return cfg
