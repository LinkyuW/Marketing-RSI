"""Verify structured fact and evidence failures remain in the denominator."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from medicalrsi.marketing.backend import ReplayBackend
from medicalrsi.marketing.contracts import ContractError, resource_json
from medicalrsi.marketing.dataset import load_dataset
from medicalrsi.marketing.fixtures import generate
from medicalrsi.marketing.scoring import grade
from medicalrsi.marketing.solver import solve_case, validate_grounding
from medicalrsi.marketing.tools import ToolRunner


LIMITS = {"max_model_calls": 6, "max_tool_calls": 5, "episode_seconds": 120}


def test_evidence_scope_and_candidate_correction(tmp_path: Path) -> None:
    generate(tmp_path / "data")
    dataset = load_dataset(tmp_path / "data")
    backend = ReplayBackend(dataset)
    case = next(case for case in dataset.cases_for("validation") if case["group_id"] == "G07" and case["task_type"] == "trend")
    baseline = resource_json("baseline_skill.json")
    before = solve_case(case, baseline, backend, ToolRunner(dataset, case), LIMITS, seed=11)
    assert not grade(case, dataset.gold[case["case_id"]], before)["passed"]
    improved = copy.deepcopy(baseline)
    improved["checks"].extend(["require_denom", "separate_unknown"])
    after = solve_case(case, improved, backend, ToolRunner(dataset, case), LIMITS, seed=11)
    assert grade(case, dataset.gold[case["case_id"]], after)["passed"]
    invalid = copy.deepcopy(after)
    invalid["answer"]["evidence"][0]["id"] = "P-20261208-G20-current-00"
    result = grade(case, dataset.gold[case["case_id"]], invalid)
    assert not result["passed"] and "invalid_evidence" in result["hard_errors"]


def test_final_cannot_cite_an_unread_period(tmp_path: Path) -> None:
    generate(tmp_path / "data")
    dataset = load_dataset(tmp_path / "data")
    case = next(case for case in dataset.cases_for("feedback") if case["task_type"] == "trend")
    tools = ToolRunner(dataset, case)
    observations = []
    for window in ("reference", "current"):
        arguments = {"window": window, "dedupe": "canonical", "group_by": "none"}
        observations.append({"name": "count_posts", "arguments": arguments, "result": tools.dispatch("count_posts", arguments)})
    for window in ("reference", "current"):
        arguments = {"window": window, "group_by": "none", "limit": 5}
        observations.append({"name": "find_evidence", "arguments": arguments, "result": tools.dispatch("find_evidence", arguments)})
    backend = ReplayBackend(dataset)
    answer = backend.complete("solver", [], {}, {"case": case, "skill": resource_json("baseline_skill.json"), "observations": observations}).payload["answer"]
    validate_grounding(case, answer, observations)
    with pytest.raises(ContractError, match="unsupported evidence"):
        validate_grounding(case, answer, observations[:-2] + observations[-1:])
