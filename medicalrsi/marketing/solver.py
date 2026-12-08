"""Bound the Solver's model and read-only tool actions for one case."""

from __future__ import annotations

import json
import time
from typing import Any

from medicalrsi.marketing.backend import BackendError
from medicalrsi.marketing.contracts import ContractError, resource_json, resource_text, validate_action
from medicalrsi.marketing.tools import ToolError, ToolRunner


def validate_grounding(case: dict[str, Any], answer: dict[str, Any], observations: list[dict[str, Any]]) -> None:
    """Reject finals that cite unseen evidence or skip required read-only queries."""
    for key in ("case_id", "product_id", "task_type"):
        if answer[key] != case[key]:
            raise ContractError(f"final answer has a different {key}")
    expected: dict[str, tuple[str, set[str]]] = {}
    required: set[str] = set()
    task = case["task_type"]
    if task == "trend":
        for window in ("reference", "current"):
            counts = next((row["result"] for row in observations if row["name"] == "count_posts" and row["arguments"] == {"window": window, "dedupe": "canonical", "group_by": "none"}), None)
            if counts is None:
                raise ContractError(f"trend answer needs canonical count_posts for {window}")
            fact = f"trend.{window}"
            if counts["issue_posts"] is not None and counts["issue_posts"] > 0:
                required.add(fact)
            ids = {item["post_id"] for row in observations if row["name"] == "find_evidence" and row["arguments"]["window"] == window for item in row["result"]["items"]}
            expected[fact] = ("post", ids)
    elif task == "version":
        counts = next((row["result"] for row in observations if row["name"] == "count_posts" and row["arguments"] == {"window": "current", "dedupe": "canonical", "group_by": "version"}), None)
        if counts is None:
            raise ContractError("version answer needs canonical count_posts grouped by version")
        items = [item for row in observations if row["name"] == "find_evidence" and row["arguments"]["window"] == "current" and row["arguments"].get("group_by") == "version" for item in row["result"]["items"]]
        for bucket in counts["by_version"]:
            if bucket["count"] > 0:
                required.add(f"version.{bucket['version_id']}")
        if counts["unknown_count"] is not None and counts["unknown_count"] > 0:
            required.add("version.unknown")
        for item in items:
            fact = f"version.{item['version_id']}"
            expected.setdefault(fact, ("post", set()))[1].add(item["post_id"])
    else:
        claims = next((row["result"] for row in observations if row["name"] == "read_claims"), None)
        if claims is None:
            raise ContractError("claim answer needs read_claims")
        for kind in ("creative", "terms"):
            claim = claims[kind]
            fact = f"claim.{kind}"
            expected[fact] = ("claim", {claim["claim_id"]} if claim else set())
            if claim:
                required.add(fact)
    cited: set[str] = set()
    for item in answer["evidence"]:
        fact = item["fact"]
        if fact not in expected or item["kind"] != expected[fact][0] or item["id"] not in expected[fact][1]:
            raise ContractError(f"unsupported evidence: {fact} / {item['id']}")
        cited.add(fact)
    missing = sorted(required - cited)
    if missing:
        raise ContractError(f"missing observed evidence for {', '.join(missing)}; call find_evidence before final if needed")


def solve_case(case: dict[str, Any], skill: dict[str, Any], backend: Any, tools: ToolRunner, limits: dict[str, Any], *, seed: int) -> dict[str, Any]:
    """Return a terminal episode even when the model or a tool fails."""
    started = time.monotonic()
    messages = [
        {"role": "system", "content": resource_text("solver.txt")},
        {"role": "user", "content": json.dumps({"case": case, "skill": skill}, ensure_ascii=False)},
    ]
    action_schema = resource_json("action.schema.json")
    action_schema["oneOf"][3]["properties"]["answer"] = resource_json("answer.schema.json")
    observations: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    model_calls = 0
    tool_calls = 0
    tokens = 0
    invalid_replies = 0
    status = "invalid_output"
    answer = None
    for _ in range(limits["max_model_calls"]):
        remaining = limits["episode_seconds"] - (time.monotonic() - started)
        if remaining <= 0:
            status = "timeout"
            break
        model_calls += 1
        try:
            reply = backend.complete("solver", messages, action_schema, {
                "case": case, "skill": skill, "observations": observations, "seed": seed, "timeout": remaining,
            })
            if reply.tokens is not None:
                tokens += reply.tokens
            action = validate_action(reply.payload)
            if action["type"] == "final":
                validate_grounding(case, action["answer"], observations)
        except (BackendError, TimeoutError) as exc:
            status = "backend_error" if not isinstance(exc, TimeoutError) else "timeout"
            trace.append({"error": status, "detail": str(exc)[:200]})
            break
        except (ContractError, ValueError, TypeError) as exc:
            invalid_replies += 1
            trace.append({"error": "invalid_output", "detail": str(exc)[:200]})
            if invalid_replies > 1:
                status = "invalid_output"
                break
            messages.append({"role": "user", "content": f"Your previous action failed validation: {str(exc)[:200]}. Reply with one valid JSON action matching the schema. Every evidence entry needs fact, kind and id."})
            continue
        if action["type"] == "final":
            answer = action["answer"]
            status = "complete"
            trace.append({"type": "final", "evidence_ids": [row["id"] for row in answer["evidence"]]})
            break
        if tool_calls >= limits["max_tool_calls"]:
            status = "forbidden_tool"
            trace.append({"error": status, "detail": "tool budget exhausted"})
            break
        tool_calls += 1
        try:
            result = tools.dispatch(action["name"], action["arguments"])
        except ToolError as exc:
            status = "forbidden_tool"
            trace.append({"error": status, "detail": str(exc)[:200]})
            break
        observations.append({"name": action["name"], "arguments": action["arguments"], "result": result})
        observed_ids = [item["post_id"] for item in result.get("items", [])]
        observed_ids += [result[kind]["claim_id"] for kind in ("creative", "terms") if isinstance(result.get(kind), dict)]
        trace.append({"type": "tool", "name": action["name"], "arguments": action["arguments"], "ids": observed_ids})
        messages.append({"role": "assistant", "content": json.dumps(action, ensure_ascii=False)})
        messages.append({"role": "user", "content": "Tool observation: " + json.dumps(result, ensure_ascii=False)[:8000]})
    return {
        "status": status, "answer": answer, "trace": trace, "model_calls": model_calls,
        "tool_calls": tool_calls, "tokens": tokens or None, "elapsed_ms": int((time.monotonic() - started) * 1000),
    }
