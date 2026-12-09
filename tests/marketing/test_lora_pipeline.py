"""Check LoRA preparation and four-arm engineering replay without weights."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from medicalrsi.marketing.backend import ReplayBackend
from medicalrsi.marketing.contracts import ContractError, digest, resource_json
from medicalrsi.marketing.dataset import load_dataset
from medicalrsi.marketing.fixtures import generate
from medicalrsi.marketing.lora.experiment import ScriptedAdapterBackend, run_factorial, verify_factorial
from medicalrsi.marketing.lora.prepare import load_prepared, prepare
from medicalrsi.marketing.lora.train import doctor, load_lora_config


def test_prepare_never_exports_holdout_actions(tmp_path: Path) -> None:
    source = tmp_path / "source"
    generate(source, 20261208)
    prepared = prepare(source, tmp_path / "prepared")
    manifest, train, validation = load_prepared(tmp_path / "prepared")
    assert prepared["training_claim"] == "engineering_only"
    assert (len(train), len(validation)) == (60, 40)
    assert set(manifest["train_groups"]).isdisjoint(manifest["validation_groups"])
    assert all("-G11-" not in row["case_id"] and "-G20-" not in row["case_id"] for row in train + validation)
    assert all(row["target_action"]["type"] in {"tool", "final"} for row in train + validation)


def test_four_arm_replay_resume_and_verifier(tmp_path: Path) -> None:
    root = tmp_path / "holdout"
    generate(root, 20261209)
    dataset = load_dataset(root, include_holdout_gold=True)
    config = yaml.safe_load(Path("configs/marketing_lora.yaml").read_text(encoding="utf-8"))
    config["inference"]["bootstrap_samples"] = 100
    frozen_skill = resource_json("baseline_skill.json")
    frozen_skill["checks"].extend(["require_denom", "separate_unknown"])
    frozen = {"skill": frozen_skill, "skill_hash": digest(frozen_skill)}
    base, scripted = ReplayBackend(dataset), ScriptedAdapterBackend(dataset)
    run = tmp_path / "run"
    identity = {"source_kind": "synthetic", "simulated": True, "trained_weights": False}
    metrics = run_factorial(config, dataset, frozen, base, scripted, identity, run)
    assert metrics["assigned_cases"] == 30
    assert {arm: metrics["arms"][arm]["passed"] for arm in "ABCD"} == {"A": 26, "B": 30, "C": 30, "D": 30}
    assert metrics["engineering_only"]
    first = (run / "factorial_case_results.jsonl").read_bytes()
    run_factorial(config, dataset, frozen, base, scripted, identity, run, resume=True)
    assert (run / "factorial_case_results.jsonl").read_bytes() == first
    assert verify_factorial(run, "replay", root)["assigned_cases"] == 30
    file = run / "factorial_paired.csv"
    file.write_text(file.read_text(encoding="utf-8").replace("G11", "G99", 1), encoding="utf-8")
    with pytest.raises(ContractError):
        verify_factorial(run, "replay")


def test_unpinned_model_is_reported_unready() -> None:
    config = load_lora_config("configs/marketing_lora.yaml")
    config["base_model"]["revision"] = "main"
    status = doctor(config)
    assert not status["ready"]
    assert not status["revisions_pinned"]
