"""Bound the Solver's model and read-only tool actions for one case."""

from __future__ import annotations

import json
import time
from typing import Any

from medicalrsi.marketing.backend import BackendError
from medicalrsi.marketing.contracts import ContractError, resource_json, resource_text, validate_action
from medicalrsi.marketing.tools import ToolError, ToolRunner


def solve_case(case: dict[str, Any], skill: dict[str, Any], backend: Any, tools: ToolRunner, limits: dict[str, Any], *, seed: int) -> dict[str, Any]:
    """Return a terminal episode even when the model or a tool fails."""
    started = time.monotonic()
    messages = [
        {"role": "system", "content": resource_text("solver.txt")},
        {"role": "user", "content": json.dumps({"case": case, "skill": skill}, ensure_ascii=False)},
    ]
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
            reply = backend.complete("solver", messages, resource_json("action.schema.json"), {
                "case": case, "skill": skill, "observations": observations, "seed": seed, "timeout": remaining,
            })
            if reply.tokens is not None:
                tokens += reply.tokens
            action = validate_action(reply.payload)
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
            messages.append({"role": "user", "content": "Reply with exactly one valid JSON action matching the supplied schema."})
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
