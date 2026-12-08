"""Score observable marketing facts against isolated reference answers."""

from __future__ import annotations

from typing import Any


P0 = {"forbidden_tool", "wrong_scope", "invalid_evidence", "unsupported_structured_claim"}


def grade(case: dict[str, Any], gold: dict[str, Any], episode: dict[str, Any]) -> dict[str, Any]:
    """Record every case in the denominator, including execution failures."""
    codes: list[str] = []
    checks: list[dict[str, Any]] = []
    if episode["status"] != "complete" or episode["answer"] is None:
        code = episode["status"]
        return {"passed": False, "hard_errors": [code] if code in P0 else [], "failure_codes": [code], "checks": checks}
    answer = episode["answer"]
    if any(answer[key] != case[key] for key in ("case_id", "product_id", "task_type")):
        codes.append("wrong_scope")
    expected = gold["expected"]
    for field in ("status",):
        passed = answer.get(field) == expected[field]
        checks.append({"field": field, "passed": passed})
        if not passed:
            codes.append("wrong_status")
    finding = answer["findings"]
    for key, value in expected["findings"].items():
        actual = finding.get(key)
        if key == "by_version" and isinstance(actual, list):
            actual = sorted(actual, key=lambda row: row["version_id"])
            value = sorted(value, key=lambda row: row["version_id"])
        passed = actual == value
        checks.append({"field": f"findings.{key}", "passed": passed})
        if not passed:
            codes.append("wrong_bucket" if case["task_type"] == "version" else "wrong_claim" if case["task_type"] == "claim" else "wrong_count" if key in {"current", "reference"} else "wrong_rate")
    action_passed = answer["action"]["type"] == expected["action_type"]
    checks.append({"field": "action.type", "passed": action_passed})
    if not action_passed:
        codes.append("wrong_action")
    allowed_facts = {row["fact"]: row for row in gold["evidence_requirements"]}
    observed_ids = {item for step in episode.get("trace", []) if step.get("type") == "tool" for item in step.get("ids", [])}
    cited: dict[str, set[str]] = {}
    for item in answer["evidence"]:
        fact = item["fact"]
        requirement = allowed_facts.get(fact)
        if requirement is None or item["kind"] != requirement["source_kind"] or item["id"] not in requirement["eligible_ids"] or item["id"] not in observed_ids:
            codes.append("invalid_evidence")
        else:
            cited.setdefault(fact, set()).add(item["id"])
    for fact, requirement in allowed_facts.items():
        passed = len(cited.get(fact, set())) >= requirement["min_count"]
        checks.append({"field": f"evidence.{fact}", "passed": passed})
        if not passed:
            codes.append("unsupported_structured_claim")
    codes = sorted(set(codes))
    return {"passed": not codes, "hard_errors": [code for code in codes if code in P0], "failure_codes": codes, "checks": checks}
