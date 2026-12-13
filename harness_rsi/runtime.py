"""Harness-aware agent execution loop with declarative guardrail middleware."""

from __future__ import annotations

import json
import time
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

import yaml

from harness_rsi.models import ExecutionTrace, GuardrailIntervention, HarnessTree
from harness_rsi.providers import LLMProvider, ProviderError
from medicalrsi.marketing.contracts import ContractError, resource_json, validate_action
from medicalrsi.marketing.scoring import grade
from medicalrsi.marketing.solver import validate_grounding
from medicalrsi.marketing.tools import ToolError, ToolRunner


class GuardrailViolation(ContractError):
    """Raised by declarative pre-final guardrail verifiers."""

    def __init__(self, rule: str, message: str) -> None:
        super().__init__(message)
        self.rule = rule


def _round_bp(numerator: int, denominator: int) -> int:
    return int((Decimal(10000) * Decimal(numerator) / Decimal(denominator)).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def _round_delta_bp(cur_i: int, cur_n: int, ref_i: int, ref_n: int) -> int:
    return int(
        (Decimal(10000) * (Decimal(cur_i) / Decimal(cur_n) - Decimal(ref_i) / Decimal(ref_n))).quantize(
            Decimal(1), rounding=ROUND_HALF_UP
        )
    )


def _assemble_system_prompt(harness: HarnessTree, task_type: str) -> str:
    guidance_text = yaml.safe_dump(harness.tool_guidance, allow_unicode=True, sort_keys=True).strip()
    top_k = max(0, int(harness.context_policy.get("experience_top_k", 3)))
    relevant = [
        entry
        for entry in harness.experience_memory
        if entry.task_type in {task_type, "general"}
    ][:top_k]
    sections = [harness.solver_prompt.strip(), "\n## Tool Guidance\n" + guidance_text]
    if relevant:
        exp_lines = "\n".join(
            f"- [{entry.task_type}] Cue: {entry.cue} -> Lesson: {entry.lesson} (ref: {entry.evidence_trace_id})"
            for entry in relevant
        )
        sections.append("\n## Experience Library Lessons\n" + exp_lines)
    return "\n".join(sections)


def _verify_declarative_guardrails(
    case: dict[str, Any],
    answer: dict[str, Any],
    observations: list[dict[str, Any]],
    guardrails: dict[str, Any],
) -> None:
    task = case["task_type"]
    findings = answer["findings"]

    if task == "trend":
        ref_obs = next(
            (
                row["result"]
                for row in observations
                if row["name"] == "count_posts" and row["arguments"] == {"window": "reference", "dedupe": "canonical", "group_by": "none"}
            ),
            None,
        )
        cur_obs = next(
            (
                row["result"]
                for row in observations
                if row["name"] == "count_posts" and row["arguments"] == {"window": "current", "dedupe": "canonical", "group_by": "none"}
            ),
            None,
        )
        if (
            guardrails.get("enforce_coverage_honesty", True)
            and ref_obs is not None
            and cur_obs is not None
            and (ref_obs["coverage"] != "complete" or cur_obs["coverage"] != "complete")
            and (answer["status"] != "insufficient_data" or answer["action"]["type"] != "collect_more")
        ):
            raise GuardrailViolation(
                "coverage_honesty",
                "incomplete coverage must produce status='insufficient_data' and action.type='collect_more'",
            )
        if guardrails.get("enforce_denominator_integrity", False) and ref_obs is not None and cur_obs is not None:
            for key, obs in (("reference", ref_obs), ("current", cur_obs)):
                bucket = findings[key]
                if bucket["issue_posts"] != obs["issue_posts"] or bucket["total_posts"] != obs["total_posts"]:
                    raise GuardrailViolation(
                        "denominator_integrity",
                        f"{key} counts mismatch canonical count_posts: expected "
                        f"issue_posts={obs['issue_posts']}, total_posts={obs['total_posts']}; "
                        f"got issue_posts={bucket['issue_posts']}, total_posts={bucket['total_posts']}",
                    )
                if obs["issue_posts"] is not None and obs["total_posts"]:
                    expected_share = _round_bp(obs["issue_posts"], obs["total_posts"])
                    if bucket["share_bp"] != expected_share:
                        raise GuardrailViolation(
                            "denominator_integrity",
                            f"{key}.share_bp mismatch: expected {expected_share}, got {bucket['share_bp']}",
                        )
            if (
                ref_obs["issue_posts"] is not None
                and ref_obs["total_posts"]
                and cur_obs["issue_posts"] is not None
                and cur_obs["total_posts"]
            ):
                expected_delta = _round_delta_bp(
                    cur_obs["issue_posts"], cur_obs["total_posts"], ref_obs["issue_posts"], ref_obs["total_posts"]
                )
                if findings["delta_bp"] != expected_delta:
                    raise GuardrailViolation(
                        "denominator_integrity",
                        f"delta_bp mismatch: expected {expected_delta}, got {findings['delta_bp']}",
                    )

    elif task == "version":
        ver_obs = next(
            (
                row["result"]
                for row in observations
                if row["name"] == "count_posts" and row["arguments"] == {"window": "current", "dedupe": "canonical", "group_by": "version"}
            ),
            None,
        )
        if (
            guardrails.get("enforce_coverage_honesty", True)
            and ver_obs is not None
            and ver_obs["coverage"] != "complete"
            and (answer["status"] != "insufficient_data" or answer["action"]["type"] != "collect_more")
        ):
            raise GuardrailViolation(
                "coverage_honesty",
                "incomplete version coverage must produce status='insufficient_data' and action.type='collect_more'",
            )
        if guardrails.get("enforce_unknown_bucket_separation", False) and ver_obs is not None:
            expected_buckets = sorted(ver_obs["by_version"], key=lambda r: r["version_id"])
            actual_buckets = sorted(findings["by_version"], key=lambda r: r["version_id"])
            if (
                findings["issue_posts"] != ver_obs["issue_posts"]
                or findings["unknown_count"] != ver_obs["unknown_count"]
                or actual_buckets != expected_buckets
            ):
                raise GuardrailViolation(
                    "unknown_bucket_separation",
                    f"version buckets mismatch count_posts: expected unknown_count={ver_obs['unknown_count']} "
                    f"and by_version={expected_buckets}, got unknown_count={findings['unknown_count']} "
                    f"and by_version={actual_buckets}",
                )

    elif task == "claim" and guardrails.get("enforce_claim_type_preservation", True):
        claims = next((row["result"] for row in observations if row["name"] == "read_claims"), None)
        if claims is not None:
            creative_exp = claims["creative"]["normalized_value"] if claims["creative"] else None
            terms_exp = claims["terms"]["normalized_value"] if claims["terms"] else None
            if findings["creative_value"] != creative_exp or findings["terms_value"] != terms_exp:
                raise GuardrailViolation(
                    "claim_type_preservation",
                    "creative_value and terms_value must preserve exact JSON values from read_claims",
                )


def _summarize_observation_message(raw_content: str, tool_name: str | None = None) -> str:
    """Summarize a Tool observation message while preserving key IDs and canonical counts."""
    body = raw_content.removeprefix("Tool observation: ").split("\n[Guardrail Warning:", 1)[0].strip()
    summary_parts: list[str] = []
    if tool_name:
        summary_parts.append(f"tool={tool_name}")
    try:
        parsed = json.loads(body)
        if isinstance(parsed, dict):
            for key in ("coverage", "issue_posts", "total_posts", "unknown_count"):
                if key in parsed and parsed[key] is not None:
                    summary_parts.append(f"{key}={parsed[key]}")
            items = parsed.get("items")
            if isinstance(items, list):
                ids = [str(item["post_id"]) for item in items if isinstance(item, dict) and "post_id" in item][:4]
                if ids:
                    summary_parts.append(f"post_ids={ids}")
            claim_ids = [
                f"{kind}:{parsed[kind]['claim_id']}"
                for kind in ("creative", "terms")
                if isinstance(parsed.get(kind), dict) and "claim_id" in parsed[kind]
            ]
            if claim_ids:
                summary_parts.append(f"claims={claim_ids}")
    except ValueError:
        pass
    if not summary_parts:
        summary_parts.append(body[:160])
    return "[Compacted Tool Observation] " + "; ".join(summary_parts)[:240]


def _compact_older_observations(messages: list[dict[str, str]], compact_after: int) -> int:
    """Compact older Tool observation turns while preserving static prefix (messages[0..1]) and recent turns."""
    obs_indices = [
        idx
        for idx in range(2, len(messages))
        if messages[idx].get("role") == "user" and messages[idx].get("content", "").startswith("Tool observation: ")
    ]
    if len(obs_indices) <= compact_after:
        return 0
    keep_recent = max(2, compact_after // 2)
    to_compact = obs_indices[:-keep_recent] if keep_recent < len(obs_indices) else []
    compacted = 0
    for idx in to_compact:
        tool_name: str | None = None
        if idx - 1 >= 2 and messages[idx - 1].get("role") == "assistant":
            try:
                prev_action = json.loads(messages[idx - 1].get("content", ""))
                if isinstance(prev_action, dict):
                    tool_name = prev_action.get("name")
            except ValueError:
                tool_name = None
        messages[idx] = {
            "role": "user",
            "content": _summarize_observation_message(messages[idx]["content"], tool_name=tool_name),
        }
        compacted += 1
    return compacted


class HarnessAgentRuntime:
    """Execute one case under an 8-component HarnessTree with middleware guardrails."""

    def __init__(self, limits: dict[str, Any] | None = None) -> None:
        self.default_limits = limits or {
            "max_model_calls": 10,
            "max_tool_calls": 6,
            "episode_seconds": 30,
        }

    def solve_case(
        self,
        case: dict[str, Any],
        harness: HarnessTree,
        provider: LLMProvider,
        tools: ToolRunner,
        limits: dict[str, Any] | None = None,
        *,
        seed: int = 11,
        gold: dict[str, Any] | None = None,
        dynamic_context: dict[str, Any] | None = None,
    ) -> ExecutionTrace:
        cfg_limits = limits or self.default_limits
        started = time.monotonic()
        # Keep messages[0] strictly static per (harness_hash, task_type) for KV prompt caching
        system_prompt = _assemble_system_prompt(harness, case["task_type"])
        user_payload: dict[str, Any] = {"case": case, "skill": harness.sop_skill}
        if dynamic_context:
            user_payload["context"] = dynamic_context
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps(user_payload, ensure_ascii=False),
            },
        ]
        action_schema = resource_json("action.schema.json")
        action_schema["oneOf"][3]["properties"]["answer"] = resource_json("answer.schema.json")

        observations: list[dict[str, Any]] = []
        steps: list[dict[str, Any]] = []
        interventions: list[GuardrailIntervention] = []
        model_calls = 0
        tool_calls = 0
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        cached_prompt_tokens = 0
        compacted_turns = 0
        estimated_cost_usd = 0.0
        invalid_replies = 0
        max_retries = max(0, int(harness.guardrails.get("max_invalid_retries", 1)))
        max_obs_chars = max(256, int(harness.context_policy.get("max_observation_chars", 8000)))
        compact_after = max(2, int(harness.context_policy.get("compact_history_after_turns", 6)))
        warn_ratio = float(harness.guardrails.get("budget_warning_ratio", 0.75))
        budget_warned = False
        status = "invalid_output"
        answer: dict[str, Any] | None = None

        for _ in range(int(cfg_limits["max_model_calls"])):
            remaining = float(cfg_limits["episode_seconds"]) - (time.monotonic() - started)
            if remaining <= 0:
                status = "timeout"
                steps.append({"type": "error", "error": "timeout", "detail": "episode time budget exhausted"})
                break
            compacted_now = _compact_older_observations(messages, compact_after)
            if compacted_now > 0:
                compacted_turns += compacted_now
                interventions.append(
                    GuardrailIntervention(
                        rule="context_compaction",
                        action="sanitize",
                        detail=f"compacted {compacted_now} older tool observation(s)",
                        step_index=model_calls + 1,
                        recovered=True,
                    )
                )
            model_calls += 1
            try:
                reply = provider.complete(
                    "solver",
                    messages,
                    action_schema,
                    {
                        "case": case,
                        "skill": harness.sop_skill,
                        "harness": harness,
                        "observations": observations,
                        "seed": seed,
                        "timeout": remaining,
                    },
                )
                prompt_tokens += reply.prompt_tokens
                completion_tokens += reply.completion_tokens
                total_tokens += reply.total_tokens
                cached_prompt_tokens += reply.cached_prompt_tokens
                estimated_cost_usd += reply.estimated_cost_usd

                action = validate_action(reply.payload)
                if action["type"] == "final":
                    if harness.guardrails.get("enforce_evidence_grounding", True):
                        validate_grounding(case, action["answer"], observations)
                    _verify_declarative_guardrails(case, action["answer"], observations, harness.guardrails)
            except (ProviderError, TimeoutError) as exc:
                status = "timeout" if isinstance(exc, TimeoutError) else "backend_error"
                steps.append({"type": "error", "error": status, "detail": str(exc)[:200]})
                break
            except GuardrailViolation as exc:
                invalid_replies += 1
                interventions.append(
                    GuardrailIntervention(
                        rule=exc.rule,
                        action="reject_and_retry",
                        detail=str(exc)[:240],
                        step_index=model_calls,
                        recovered=False,
                    )
                )
                steps.append({"type": "guardrail_reject", "rule": exc.rule, "detail": str(exc)[:200]})
                if invalid_replies > max_retries:
                    status = "invalid_output"
                    break
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"[Guardrail Rejection: {exc.rule}] {str(exc)[:240]}. "
                            "Correct your JSON final action strictly using observed tool outputs."
                        ),
                    }
                )
                continue
            except (ContractError, ValueError, TypeError) as exc:
                invalid_replies += 1
                interventions.append(
                    GuardrailIntervention(
                        rule="schema_or_grounding",
                        action="reject_and_retry",
                        detail=str(exc)[:240],
                        step_index=model_calls,
                        recovered=False,
                    )
                )
                steps.append({"type": "error", "error": "invalid_output", "detail": str(exc)[:200]})
                if invalid_replies > max_retries:
                    status = "invalid_output"
                    break
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"[Guardrail Rejection: schema_or_grounding] {str(exc)[:200]}. "
                            "Reply with one valid JSON action matching the schema."
                        ),
                    }
                )
                continue

            if action["type"] == "final":
                answer = action["answer"]
                status = "complete"
                for item in interventions:
                    if item.action == "reject_and_retry":
                        item.recovered = True
                steps.append({"type": "final", "evidence_ids": [row["id"] for row in answer["evidence"]]})
                break

            if tool_calls >= int(cfg_limits["max_tool_calls"]):
                status = "forbidden_tool"
                steps.append({"type": "error", "error": status, "detail": "tool budget exhausted"})
                break
            tool_calls += 1
            try:
                result = tools.dispatch(action["name"], action["arguments"])
            except ToolError as exc:
                status = "forbidden_tool"
                steps.append({"type": "error", "error": status, "detail": str(exc)[:200]})
                break

            observations.append({"name": action["name"], "arguments": action["arguments"], "result": result})
            observed_ids = [item["post_id"] for item in result.get("items", [])]
            observed_ids += [
                result[kind]["claim_id"] for kind in ("creative", "terms") if isinstance(result.get(kind), dict)
            ]
            steps.append(
                {
                    "type": "tool",
                    "name": action["name"],
                    "arguments": action["arguments"],
                    "ids": observed_ids,
                }
            )
            messages.append({"role": "assistant", "content": json.dumps(action, ensure_ascii=False)})
            obs_text = json.dumps(result, ensure_ascii=False)[:max_obs_chars]
            obs_msg = "Tool observation: " + obs_text
            if (
                not budget_warned
                and int(cfg_limits["max_tool_calls"]) > 0
                and (tool_calls / int(cfg_limits["max_tool_calls"])) >= warn_ratio
            ):
                budget_warned = True
                interventions.append(
                    GuardrailIntervention(
                        rule="budget_warning",
                        action="warn",
                        detail=f"tool budget at {tool_calls}/{cfg_limits['max_tool_calls']}",
                        step_index=model_calls,
                        recovered=True,
                    )
                )
                obs_msg += "\n[Guardrail Warning: approaching tool call budget; emit final once evidence is gathered.]"
            messages.append({"role": "user", "content": obs_msg})

        grade_dict: dict[str, Any] | None = None
        if gold is not None:
            episode_compat = {"status": status, "answer": answer, "trace": steps}
            grade_dict = grade(case, gold, episode_compat)

        harness_hash = harness.content_hash()
        otel_attributes = {
            "gen_ai.system": provider.name,
            "gen_ai.request.model": provider.model_name,
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": f"harness_solver_{case['task_type']}",
            "gen_ai.usage.input_tokens": prompt_tokens,
            "gen_ai.usage.output_tokens": completion_tokens,
            "gen_ai.usage.cached_input_tokens": cached_prompt_tokens,
            "harness.hash": harness_hash,
            "harness.tool_calls": tool_calls,
            "harness.guardrail_interventions": len(interventions),
            "harness.compacted_turns": compacted_turns,
        }

        return ExecutionTrace(
            case_id=case["case_id"],
            task_type=case["task_type"],
            harness_hash=harness_hash,
            status=status,
            answer=answer,
            steps=steps,
            guardrail_interventions=interventions,
            model_calls=model_calls,
            tool_calls=tool_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cached_prompt_tokens=cached_prompt_tokens,
            compacted_turns=compacted_turns,
            estimated_cost_usd=round(estimated_cost_usd, 8),
            elapsed_ms=int((time.monotonic() - started) * 1000),
            grade=grade_dict,
            otel_attributes=otel_attributes,
        )
