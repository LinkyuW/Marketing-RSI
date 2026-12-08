"""Independent checks of synthetic grouping and observable SQL counts."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from medicalrsi.marketing.contracts import ContractError
from medicalrsi.marketing.dataset import load_dataset
from medicalrsi.marketing.fixtures import generate
from medicalrsi.marketing.tools import ToolError, ToolRunner


def test_fixture_bytes_and_split_are_stable(tmp_path: Path) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    generate(first)
    generate(second)
    assert {p.name: p.read_bytes() for p in first.iterdir()} == {p.name: p.read_bytes() for p in second.iterdir()}
    dataset = load_dataset(first)
    assert len(dataset.groups) == 20
    assert [len(dataset.cases_for(split)) for split in ("feedback", "validation", "holdout")] == [18, 12, 30]
    assert not any(row["case_id"] in dataset.gold for row in dataset.cases_for("holdout"))
    with pytest.raises(ContractError):
        generate(first, 99)


def test_dedupe_scope_and_missing_coverage(tmp_path: Path) -> None:
    generate(tmp_path / "data")
    dataset = load_dataset(tmp_path / "data")
    trend = next(case for case in dataset.cases if case["group_id"] == "G01" and case["task_type"] == "trend")
    tools = ToolRunner(dataset, trend)
    canonical = tools.dispatch("count_posts", {"window": "current", "dedupe": "canonical", "group_by": "none"})
    raw = tools.dispatch("count_posts", {"window": "current", "dedupe": "raw", "group_by": "none"})
    assert (canonical["total_posts"], raw["total_posts"]) == (4, 6)
    assert canonical["issue_posts"] == 2
    with pytest.raises(ToolError):
        tools.dispatch("count_posts", {"window": "current", "dedupe": "canonical", "group_by": "none", "group_id": "G20"})
    missing = next(case for case in dataset.cases if case["group_id"] == "G06" and case["task_type"] == "trend")
    observed = ToolRunner(dataset, missing).dispatch("count_posts", {"window": "current", "dedupe": "canonical", "group_by": "none"})
    assert observed["coverage"] == "missing" and observed["total_posts"] is None


def test_half_open_window_and_future_claim(tmp_path: Path) -> None:
    generate(tmp_path / "data")
    dataset = load_dataset(tmp_path / "data")
    case = next(case for case in dataset.cases if case["group_id"] == "G09" and case["task_type"] == "claim")
    result = ToolRunner(dataset, case).dispatch("read_claims", {})
    assert result["terms"]["claim_id"] == "C-20261208-G09-terms"
    trend = next(case for case in dataset.cases if case["group_id"] == "G01" and case["task_type"] == "trend")
    narrowed = copy.deepcopy(trend)
    narrowed["windows"]["current"]["end"] = narrowed["windows"]["current"]["start"]
    assert ToolRunner(dataset, narrowed).dispatch("count_posts", {"window": "current", "dedupe": "canonical", "group_by": "none"})["total_posts"] == 0
