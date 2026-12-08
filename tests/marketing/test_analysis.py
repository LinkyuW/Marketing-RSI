"""Check that unlabeled snapshots can produce reviewable local results."""

from __future__ import annotations

import shutil
from pathlib import Path

import yaml

from medicalrsi.marketing.cli import main
from medicalrsi.marketing.contracts import read_json, write_json
from medicalrsi.marketing.fixtures import generate


def test_analyze_without_gold_or_replay_file(tmp_path: Path) -> None:
    source = tmp_path / "benchmark"
    operational = tmp_path / "operational"
    generate(source)
    operational.mkdir()
    required = {"catalog.json", "groups.jsonl", "posts.jsonl", "claims.jsonl", "cases.jsonl"}
    for name in required:
        shutil.copy2(source / name, operational / name)
    manifest = read_json(source / "dataset.json")
    manifest["files"] = [entry for entry in manifest["files"] if entry["path"] in required]
    write_json(operational / "dataset.json", manifest)
    config = yaml.safe_load(Path("configs/marketing_voc.yaml").read_text(encoding="utf-8"))
    config["runs_root"] = str(tmp_path / "runs" / "marketing")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert main(["analyze", "--config", str(config_path), "--dataset", str(operational), "--backend", "replay", "--run-id", "batch1"]) == 0
    run = tmp_path / "runs" / "marketing-analysis" / "batch1"
    summary = read_json(run / "analysis_summary.json")
    assert summary["assigned_cases"] == 60
    assert summary["completed"] == 60
    assert summary["review_required"]
    assert main(["verify", "--config", str(config_path), "--run-id", "batch1", "--expect-backend", "replay", "--expect-experiment", "analysis"]) == 0
