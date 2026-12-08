"""Exercise the full local workflow, idempotent resume and independent verify."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml

from medicalrsi.marketing.cli import main
from medicalrsi.marketing.contracts import read_json


def test_replay_pipeline_resume_and_tamper(tmp_path: Path) -> None:
    dataset = tmp_path / "data"
    config_path = tmp_path / "config.yaml"
    config = yaml.safe_load(Path("configs/marketing_voc.yaml").read_text(encoding="utf-8"))
    config["runs_root"] = str(tmp_path / "runs")
    config["evaluation"]["bootstrap_samples"] = 100
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    common = ["--config", str(config_path), "--dataset", str(dataset), "--backend", "replay"]
    assert main(["fixtures", "--out", str(dataset)]) == 0
    assert main(["doctor", *common]) == 0
    assert main(["improve", *common, "--run-id", "test-v1"]) == 0
    assert main(["evaluate", *common, "--run-id", "test-v1"]) == 0
    run = tmp_path / "runs" / "test-v1"
    metrics = read_json(run / "metrics.json")
    assert metrics["assigned_cases"] == 30
    assert metrics["arms"]["A"]["passed"] == 26
    assert metrics["arms"]["B"]["passed"] == 30
    first = (run / "case_results.jsonl").read_bytes()
    assert main(["improve", *common, "--run-id", "test-v1", "--resume"]) == 0
    assert main(["evaluate", *common, "--run-id", "test-v1", "--resume"]) == 0
    assert (run / "case_results.jsonl").read_bytes() == first
    assert main(["verify", "--config", str(config_path), "--run-id", "test-v1", "--expect-backend", "replay", "--dataset", str(dataset)]) == 0
    paired = run / "paired.csv"
    paired.write_text(paired.read_text(encoding="utf-8").replace("G11", "G99", 1), encoding="utf-8")
    assert main(["verify", "--config", str(config_path), "--run-id", "test-v1", "--expect-backend", "replay"]) == 4


def test_upstream_and_marketing_entry_points() -> None:
    for module in ("medicalrsi", "medicalrsi.marketing"):
        result = subprocess.run([sys.executable, "-m", module, "--help"], capture_output=True, text=True, check=False)
        assert result.returncode == 0
        assert "usage:" in result.stdout
