"""Multi-provider LLM gateway: deterministic ReplayProvider, local Ollama, and OpenAI-compatible HTTP."""

from __future__ import annotations

import copy
import json
import os
import time
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Protocol

import httpx

from harness_rsi.models import DecisionManifesto, ExperienceEntry, HarnessPatch
from medicalrsi.marketing.contracts import ContractError
from medicalrsi.marketing.dataset import Dataset


class ProviderError(RuntimeError):
    """Raised when a model provider fails or returns an unparseable reply."""


@dataclass(frozen=True)
class ProviderReply:
    """Normalized model output and token/latency/cost accounting."""

    payload: dict[str, Any]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    duration_ms: int = 0
    estimated_cost_usd: float = 0.0
    cached_prompt_tokens: int = 0


class LLMProvider(Protocol):
    """Protocol implemented by ReplayProvider, OllamaProvider, and OpenAICompatibleProvider."""

    name: str
    model_name: str

    def identity(self) -> dict[str, Any]:
        ...

    def complete(
        self,
        role: str,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        context: dict[str, Any],
    ) -> ProviderReply:
        ...


def _share(issue: int | None, total: int | None) -> int | None:
    if issue is None or total is None or total == 0:
        return None
    return int((Decimal(10000) * Decimal(issue) / Decimal(total)).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def _delta(cur_i: int | None, cur_n: int | None, ref_i: int | None, ref_n: int | None) -> int | None:
    if None in (cur_i, cur_n, ref_i, ref_n) or not cur_n or not ref_n:
        return None
    return int(
        (Decimal(10000) * (Decimal(cur_i) / Decimal(cur_n) - Decimal(ref_i) / Decimal(ref_n))).quantize(
            Decimal(1), rounding=ROUND_HALF_UP
        )
    )


def _approx_tokens(messages: list[dict[str, str]], payload: dict[str, Any]) -> tuple[int, int, int]:
    prompt_chars = sum(len(m.get("content", "")) for m in messages)
    completion_chars = len(json.dumps(payload, ensure_ascii=False))
    p_tok = max(24, prompt_chars // 4)
    c_tok = max(12, completion_chars // 4)
    return p_tok, c_tok, p_tok + c_tok


def _supports_strict_json_schema(schema: dict[str, Any]) -> bool:
    """Return True when schema is compatible with OpenAI strict json_schema Structured Outputs."""
    if not isinstance(schema, dict) or not schema:
        return False
    if schema.get("type") != "object":
        return False

    def _valid_node(node: Any) -> bool:
        if not isinstance(node, dict):
            return False
        if any(k in node for k in ("oneOf", "anyOf", "allOf", "$defs")):
            return False
        ntype = node.get("type")
        if ntype == "object":
            props = node.get("properties")
            req = node.get("required")
            if not isinstance(props, dict) or not props:
                return False
            if not isinstance(req, list):
                return False
            if node.get("additionalProperties") is not False:
                return False
            return all(_valid_node(v) for v in props.values())
        if ntype == "array" and "items" in node:
            return _valid_node(node["items"])
        return True

    return _valid_node(schema)


def _with_user_schema_hint(messages: list[dict[str, str]], schema: dict[str, Any]) -> list[dict[str, str]]:
    """Attach JSON schema hint to the final user message without mutating static system prompt prefix."""
    augmented = [dict(msg) for msg in messages]
    if not schema:
        return augmented
    hint = "\nReturn strictly one JSON object matching this schema:\n" + json.dumps(schema, ensure_ascii=False)
    for idx in range(len(augmented) - 1, -1, -1):
        if augmented[idx].get("role") == "user":
            augmented[idx]["content"] = augmented[idx].get("content", "") + hint
            return augmented
    augmented.append({"role": "user", "content": hint.strip()})
    return augmented


def _extract_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ProviderError("model did not return a JSON object") from None
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ProviderError(f"invalid JSON from model: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ProviderError("model JSON reply is not an object")
    return parsed


class ReplayProvider:
    """Zero-network deterministic provider for offline testing, demos, and CI."""

    name = "replay"
    model_name = "replay-deterministic-v2"

    def __init__(self, dataset: Dataset | None = None) -> None:
        self.dataset = dataset

    def identity(self) -> dict[str, Any]:
        return {"provider": "replay", "model": self.model_name, "version": 2}

    def _reply(self, messages: list[dict[str, str]], payload: dict[str, Any]) -> ProviderReply:
        p_tok, c_tok, t_tok = _approx_tokens(messages, payload)
        return ProviderReply(
            payload=payload,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            duration_ms=1,
            estimated_cost_usd=0.0,
        )

    def _solve_turn(self, messages: list[dict[str, str]], context: dict[str, Any]) -> ProviderReply:
        case = context["case"]
        harness = context["harness"]
        observations = context["observations"]
        count = len(observations)
        task = case["task_type"]

        if task == "trend":
            plan = [
                ("count_posts", {"window": "reference", "dedupe": "canonical", "group_by": "none"}),
                ("count_posts", {"window": "current", "dedupe": "canonical", "group_by": "none"}),
                ("find_evidence", {"window": "reference", "group_by": "none", "limit": 5}),
                ("find_evidence", {"window": "current", "group_by": "none", "limit": 5}),
            ]
        elif task == "version":
            plan = [
                ("count_posts", {"window": "current", "dedupe": "canonical", "group_by": "version"}),
                ("find_evidence", {"window": "current", "group_by": "version", "limit": 5}),
            ]
        else:
            plan = [("read_claims", {})]

        if count < len(plan):
            name, arguments = plan[count]
            return self._reply(messages, {"type": "tool", "name": name, "arguments": arguments})

        by_name = {(row["name"], row["arguments"].get("window")): row["result"] for row in observations}
        evidence: list[dict[str, str]] = []
        replay_map = self.dataset.replay if self.dataset is not None else {}
        baseline_error = replay_map.get(case["case_id"], {}).get("baseline_error")
        guardrail_retried = any(
            msg.get("role") == "user" and "[Guardrail Rejection:" in msg.get("content", "")
            for msg in messages
        )
        checks = set(harness.sop_skill.get("checks", []))

        if task == "trend":
            reference = by_name[("count_posts", "reference")]
            current = dict(by_name[("count_posts", "current")])
            if (
                baseline_error == "wrong_count"
                and "require_denom" not in checks
                and not guardrail_retried
                and current["total_posts"] is not None
            ):
                current["total_posts"] += 1
            finding: dict[str, Any] = {}
            for key, row in (("reference", reference), ("current", current)):
                finding[key] = {
                    "issue_posts": row["issue_posts"],
                    "total_posts": row["total_posts"],
                    "share_bp": _share(row["issue_posts"], row["total_posts"]),
                }
                for item in by_name[("find_evidence", key)]["items"][:1]:
                    evidence.append({"fact": f"trend.{key}", "kind": "post", "id": item["post_id"]})
            delta = _delta(
                current["issue_posts"], current["total_posts"], reference["issue_posts"], reference["total_posts"]
            )
            finding.update(
                delta_bp=delta,
                direction="unknown" if delta is None else "up" if delta > 0 else "down" if delta < 0 else "flat",
            )
            status = "ok" if delta is not None else "insufficient_data"
            action_type = "monitor" if status == "ok" else "collect_more"
        elif task == "version":
            row = by_name[("count_posts", "current")]
            buckets = [dict(bucket) for bucket in row["by_version"]]
            unknown = row["unknown_count"]
            if (
                baseline_error == "wrong_bucket"
                and "separate_unknown" not in checks
                and not guardrail_retried
                and unknown
            ):
                if buckets:
                    buckets[0]["count"] += unknown
                else:
                    buckets = [{"version_id": "v1", "count": unknown}]
                unknown = 0
            finding = {"issue_posts": row["issue_posts"], "by_version": buckets, "unknown_count": unknown}
            for item in by_name[("find_evidence", "current")]["items"]:
                evidence.append({"fact": f"version.{item['version_id']}", "kind": "post", "id": item["post_id"]})
            status = "ok" if row["issue_posts"] is not None else "insufficient_data"
            action_type = "check_version" if status == "ok" else "collect_more"
        else:
            row = by_name[("read_claims", None)]
            creative = row["creative"]
            terms = row["terms"]
            if creative:
                evidence.append({"fact": "claim.creative", "kind": "claim", "id": creative["claim_id"]})
            if terms:
                evidence.append({"fact": "claim.terms", "kind": "claim", "id": terms["claim_id"]})
            creative_value = creative["normalized_value"] if creative else None
            terms_value = terms["normalized_value"] if terms else None
            consistency = (
                "unknown"
                if creative_value is None or terms_value is None
                else "consistent"
                if creative_value == terms_value
                else "conflict"
            )
            finding = {
                "claim_field": case["claim_field"],
                "creative_value": creative_value,
                "terms_value": terms_value,
                "consistency": consistency,
            }
            status = "insufficient_data" if consistency == "unknown" else "ok"
            action_type = "collect_more" if consistency == "unknown" else "review_copy" if consistency == "conflict" else "no_action"

        answer = {
            "case_id": case["case_id"],
            "product_id": case["product_id"],
            "task_type": task,
            "status": status,
            "findings": finding,
            "evidence": evidence,
            "action": {"type": action_type, "rationale": "Decision grounded in observed local snapshot."},
        }
        return self._reply(messages, {"type": "final", "answer": answer})

    def _chat_turn(self, messages: list[dict[str, str]]) -> ProviderReply:
        user_payload = json.loads(messages[-1]["content"])
        notes = user_payload.get("notes", [])
        question = user_payload.get("question", "")
        if not notes:
            payload = {
                "answer": "当前本地快照中未检索到匹配笔记，请扩大检索范围或确认数据已导入。",
                "citations": [],
                "follow_up": "需要查看整体快照覆盖情况吗？",
            }
        else:
            citations = [row["id"] for row in notes[:3]]
            snippets = "；".join(f"[{row['id']}] {row['text'][:45]}" for row in notes[:2])
            payload = {
                "answer": f"针对问题“{question[:40]}”，本轮检索到 {len(notes)} 条相关本地快照笔记：{snippets}。以上结论仅基于已读取的局部记录，请结合原始证据复核。",
                "citations": citations,
                "follow_up": "需要继续对比不同版本的具体问题分布吗？",
            }
        return self._reply(messages, payload)

    def _propose_turn(self, role: str, messages: list[dict[str, str]], context: dict[str, Any]) -> ProviderReply:
        harness = context["harness"]
        candidate_index = int(context.get("candidate_index", 0))
        inspected = list(context.get("inspected_traces", []))
        failure_codes = set(context.get("failure_codes", []))
        branch_focus = context.get("branch_focus", "joint")
        base_skill = copy.deepcopy(harness.sop_skill)
        base_guardrails = copy.deepcopy(harness.guardrails)
        base_guidance = copy.deepcopy(harness.tool_guidance)
        base_context = copy.deepcopy(harness.context_policy)

        if candidate_index == 2:
            bad_skill = copy.deepcopy(base_skill)
            bad_skill["notes"] = ["SYN-20261208-G01-trend memorized bad pattern"]
            patch = HarnessPatch(
                rationale="Intentionally invalid candidate referencing a forbidden case ID to test Step 0 boundary guard.",
                inspected_traces=inspected,
                sop_skill=bad_skill,
            )
            return self._reply(messages, patch.model_dump(mode="json"))

        if candidate_index == 1 and role == "meta_proposer":
            patch = HarnessPatch(
                rationale="No-op exploration branch keeping current configuration.",
                inspected_traces=inspected,
            )
            return self._reply(messages, patch.model_dump(mode="json"))

        new_checks = list(dict.fromkeys([*base_skill.get("checks", []), "require_denom", "separate_unknown"]))
        base_skill["checks"] = new_checks
        base_skill["notes"] = [
            "Use canonical counts and preserve the exact denominator from count_posts.",
            "Keep unknown versions separate from known version buckets.",
        ]

        base_guardrails["enforce_denominator_integrity"] = True
        base_guardrails["enforce_unknown_bucket_separation"] = True
        base_guardrails["enforce_evidence_grounding"] = True
        base_guardrails["enforce_coverage_honesty"] = True

        if role == "gepa_reflector":
            base_context["max_observation_chars"] = min(int(base_context.get("max_observation_chars", 8000)), 2400)
            base_context["experience_top_k"] = 2
            compact_prompt = (
                "You are a marketing VOC analyst. Reply with one valid JSON action matching the schema. "
                "Use count_posts(dedupe='canonical'), find_evidence, or read_claims. Never invent counts or IDs. "
                "Preserve exact denominator on trend tasks, keep unknown_count separate on version tasks, "
                "preserve JSON object types on claim tasks, and report insufficient_data when coverage is incomplete."
            )
            patch = HarnessPatch(
                rationale=(
                    "GEPA reflective Pareto optimization: enforce denominator & version separation in SOP+guardrails "
                    "while compacting system prompt and observation window to reduce token overhead."
                ),
                inspected_traces=inspected,
                manifesto=DecisionManifesto(
                    failure_evidence=inspected[:4],
                    root_cause="Denominator drift (wrong_count) and unknown version folding (wrong_bucket) plus bloated context observations.",
                    target_components=["solver_prompt", "sop_skill", "guardrails", "context_policy"],
                    expected_fixes=["wrong_count", "wrong_bucket", "token_overhead"],
                    at_risk_regressions=["insufficient_data_over_truncation"],
                ),
                solver_prompt=compact_prompt,
                sop_skill=base_skill,
                guardrails=base_guardrails,
                context_policy=base_context,
            )
            return self._reply(messages, patch.model_dump(mode="json"))

        if role == "harness2_proposer":
            if branch_focus == "general":
                patch = HarnessPatch(
                    rationale="Harness2 general branch: tighten SOP checks and denominator/version notes.",
                    inspected_traces=inspected,
                    manifesto=DecisionManifesto(
                        failure_evidence=inspected[:4],
                        root_cause="Missing explicit SOP checks for canonical denominators and unknown version separation.",
                        target_components=["sop_skill", "solver_prompt"],
                        expected_fixes=["wrong_count", "wrong_bucket"],
                        at_risk_regressions=["extra_tool_calls"],
                    ),
                    sop_skill=base_skill,
                    solver_prompt=(
                        harness.solver_prompt
                        + "\n[Evolved Rule] Always cross-check trend denominators and keep version.unknown separate."
                    ),
                )
            else:
                base_guidance["count_posts"]["rules"] = list(
                    dict.fromkeys(
                        [
                            *base_guidance["count_posts"]["rules"],
                            "Copy total_posts and unknown_count verbatim without merging buckets.",
                        ]
                    )
                )
                patch = HarnessPatch(
                    rationale="Harness2 domain branch: enable deterministic denominator & unknown-bucket guardrail verifiers.",
                    inspected_traces=inspected,
                    manifesto=DecisionManifesto(
                        failure_evidence=inspected[:4],
                        root_cause="Runtime pre-final verifiers disabled for denominator_integrity and unknown_bucket_separation.",
                        target_components=["guardrails", "tool_guidance"],
                        expected_fixes=["wrong_count", "wrong_bucket"],
                        at_risk_regressions=["invalid_output_retries"],
                    ),
                    guardrails=base_guardrails,
                    tool_guidance=base_guidance,
                )
            return self._reply(messages, patch.model_dump(mode="json"))

        if role == "harness2_composer":
            experiences = [
                ExperienceEntry(
                    entry_id="exp-denom-001",
                    task_type="trend",
                    cue="Trend tasks with canonical count_posts observations",
                    lesson="Always verify current/reference total_posts matches count_posts verbatim and recompute share_bp/delta_bp.",
                    evidence_trace_id=inspected[0] if inspected else "feedback-trace-trend",
                    adopted_from_version=context.get("target_version", "v1"),
                ),
                ExperienceEntry(
                    entry_id="exp-version-002",
                    task_type="version",
                    cue="Version tasks with unknown_count > 0",
                    lesson="Never fold unknown_count into v1 or v2; report unknown_count separately and cite version.unknown.",
                    evidence_trace_id=inspected[-1] if inspected else "feedback-trace-version",
                    adopted_from_version=context.get("target_version", "v1"),
                ),
            ]
            patch = HarnessPatch(
                rationale="Harness2 Propose-Probe-Compose: merge verified general SOP + domain guardrails + Experience Library R.",
                inspected_traces=inspected,
                manifesto=DecisionManifesto(
                    failure_evidence=inspected[:4],
                    root_cause="Combined SOP omission and disabled deterministic denominator/version verifiers.",
                    target_components=["sop_skill", "guardrails", "tool_guidance", "experience_memory"],
                    expected_fixes=["wrong_count", "wrong_bucket"],
                    at_risk_regressions=["prompt_token_growth"],
                ),
                sop_skill=base_skill,
                guardrails=base_guardrails,
                tool_guidance=base_guidance,
                append_experience=experiences,
            )
            return self._reply(messages, patch.model_dump(mode="json"))

        # Default: meta_proposer
        if "wrong_count" in failure_codes or not failure_codes:
            base_guidance["count_posts"]["rules"] = list(
                dict.fromkeys(
                    [
                        *base_guidance["count_posts"]["rules"],
                        "Copy total_posts directly from canonical count_posts.",
                    ]
                )
            )
        patch = HarnessPatch(
            rationale=(
                "Meta-Harness trace diagnosis: resolved denominator drift (wrong_count) and version bucket merge "
                "(wrong_bucket) by updating SOP checks, tool guidance, and deterministic runtime guardrails."
            ),
            inspected_traces=inspected,
            manifesto=DecisionManifesto(
                failure_evidence=inspected[:4],
                root_cause="Trace inspection isolated wrong_count denominator drift and wrong_bucket unknown merging.",
                target_components=["sop_skill", "guardrails", "tool_guidance"],
                expected_fixes=sorted(failure_codes) or ["wrong_count", "wrong_bucket"],
                at_risk_regressions=["guardrail_retry_latency"],
            ),
            sop_skill=base_skill,
            guardrails=base_guardrails,
            tool_guidance=base_guidance,
        )
        return self._reply(messages, patch.model_dump(mode="json"))

    def complete(
        self,
        role: str,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        context: dict[str, Any],
    ) -> ProviderReply:
        if role == "solver":
            return self._solve_turn(messages, context)
        if role == "chat":
            return self._chat_turn(messages)
        if role in {"meta_proposer", "gepa_reflector", "harness2_proposer", "harness2_composer"}:
            return self._propose_turn(role, messages, context)
        raise ProviderError(f"unsupported replay role: {role}")


class OllamaProvider:
    """Local Ollama HTTP chat completions provider with structured JSON output."""

    name = "ollama"

    def __init__(self, config: dict[str, Any]) -> None:
        model_cfg = config.get("model", config)
        self.base_url = str(model_cfg.get("base_url", "http://127.0.0.1:11434")).rstrip("/")
        self.model_name = str(model_cfg.get("name", "gemma4:26b"))
        self.temperature = float(model_cfg.get("temperature", 0.0))
        self.num_ctx = int(model_cfg.get("num_ctx", 16384))
        self.num_predict = int(model_cfg.get("num_predict", 2048))

    def identity(self) -> dict[str, Any]:
        try:
            with httpx.Client(timeout=5.0, trust_env=False) as client:
                ver = client.get(f"{self.base_url}/api/version").json()
                tags = client.get(f"{self.base_url}/api/tags").json()
        except httpx.HTTPError as exc:
            raise ProviderError(f"Ollama unavailable at {self.base_url}: {exc}") from exc
        models = [
            row
            for row in tags.get("models", [])
            if row.get("name") == self.model_name or row.get("model") == self.model_name
        ]
        if not models:
            raise ProviderError(f"Ollama model is not installed: {self.model_name}")
        return {
            "provider": "ollama",
            "version": ver.get("version"),
            "model": self.model_name,
            "digest": models[0].get("digest"),
        }

    def complete(
        self,
        role: str,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        context: dict[str, Any],
    ) -> ProviderReply:
        started = time.monotonic()
        timeout_s = max(1.0, float(context.get("timeout", 60.0)))
        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "format": schema,
            "think": False,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
                "seed": int(context.get("seed", 11)),
            },
        }
        try:
            with httpx.Client(timeout=timeout_s, trust_env=False) as client:
                response = client.post(f"{self.base_url}/api/chat", json=payload)
                response.raise_for_status()
                body = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderError(f"Ollama request failed: {exc}") from exc
        content = body.get("message", {}).get("content", "")
        parsed = _extract_json_object(content)
        prompt_tokens = int(body.get("prompt_eval_count") or 0)
        completion_tokens = int(body.get("eval_count") or 0)
        return ProviderReply(
            payload=parsed,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            duration_ms=int((time.monotonic() - started) * 1000),
            estimated_cost_usd=0.0,
        )


class OpenAICompatibleProvider:
    """OpenAI-compatible /v1/chat/completions provider (OpenAI, DeepSeek, vLLM, OpenRouter, etc.)."""

    name = "openai"

    def __init__(self, config: dict[str, Any]) -> None:
        openai_cfg = config.get("openai", config)
        self.base_url = str(
            os.environ.get("HARNESS_LLM_BASE_URL") or openai_cfg.get("base_url") or "https://api.openai.com/v1"
        ).rstrip("/")
        self.api_key = str(
            os.environ.get("HARNESS_LLM_API_KEY")
            or os.environ.get("DEEPSEEK_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or openai_cfg.get("api_key")
            or ""
        )
        self.model_name = str(
            os.environ.get("HARNESS_LLM_MODEL") or openai_cfg.get("model") or "gpt-4.1-mini"
        )
        self.temperature = float(openai_cfg.get("temperature", 0.0))
        self.max_retries = int(openai_cfg.get("max_retries", 2))
        self.structured_outputs = bool(openai_cfg.get("structured_outputs", True))
        self.cost_per_1k_prompt = float(openai_cfg.get("cost_per_1k_prompt_usd", 0.0004))
        self.cost_per_1k_completion = float(openai_cfg.get("cost_per_1k_completion_usd", 0.0016))

    def identity(self) -> dict[str, Any]:
        return {
            "provider": "openai",
            "base_url": self.base_url,
            "model": self.model_name,
            "configured": bool(self.api_key),
            "structured_outputs": self.structured_outputs,
        }

    def complete(
        self,
        role: str,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        context: dict[str, Any],
    ) -> ProviderReply:
        if not self.api_key:
            raise ProviderError("OpenAICompatibleProvider missing API key (HARNESS_LLM_API_KEY or OPENAI_API_KEY)")
        started = time.monotonic()
        timeout_s = max(1.0, float(context.get("timeout", 60.0)))
        use_strict = self.structured_outputs and _supports_strict_json_schema(schema)
        if use_strict:
            req_messages = [dict(msg) for msg in messages]
            response_format: dict[str, Any] = {
                "type": "json_schema",
                "json_schema": {
                    "name": f"harness_{role}",
                    "strict": True,
                    "schema": schema,
                },
            }
        else:
            req_messages = _with_user_schema_hint(messages, schema)
            response_format = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        schema_fallback_used = False
        last_err: Exception | None = None
        attempt = 0
        while attempt <= self.max_retries:
            req_body: dict[str, Any] = {
                "model": self.model_name,
                "messages": req_messages,
                "temperature": self.temperature,
                "response_format": response_format,
            }
            try:
                with httpx.Client(timeout=timeout_s) as client:
                    resp = client.post(f"{self.base_url}/chat/completions", json=req_body, headers=headers)
                    if resp.status_code in {400, 422} and use_strict and not schema_fallback_used:
                        schema_fallback_used = True
                        use_strict = False
                        req_messages = _with_user_schema_hint(messages, schema)
                        response_format = {"type": "json_object"}
                        continue
                    if resp.status_code in {429, 500, 502, 503, 504} and attempt < self.max_retries:
                        attempt += 1
                        time.sleep(0.5 * (2 ** (attempt - 1)))
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                break
            except (httpx.HTTPError, ValueError) as exc:
                last_err = exc
                if attempt >= self.max_retries:
                    raise ProviderError(f"OpenAI-compatible request failed: {exc}") from exc
                attempt += 1
                time.sleep(0.5 * (2 ** (attempt - 1)))
        else:
            raise ProviderError(f"OpenAI-compatible request failed: {last_err}")

        try:
            raw_content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"malformed OpenAI response: {exc}") from exc
        parsed = _extract_json_object(raw_content)
        usage = data.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens") or 0)
        c_tok = int(usage.get("completion_tokens") or 0)
        t_tok = int(usage.get("total_tokens") or (p_tok + c_tok))
        prompt_details = usage.get("prompt_tokens_details") or {}
        cached_tok = int(prompt_details.get("cached_tokens") or usage.get("prompt_cache_hit_tokens") or 0)
        cost = (p_tok / 1000.0) * self.cost_per_1k_prompt + (c_tok / 1000.0) * self.cost_per_1k_completion
        return ProviderReply(
            payload=parsed,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            duration_ms=int((time.monotonic() - started) * 1000),
            estimated_cost_usd=round(cost, 8),
            cached_prompt_tokens=cached_tok,
        )


def build_provider(provider_name: str, config: dict[str, Any], dataset: Dataset | None = None) -> LLMProvider:
    """Factory returning a configured LLMProvider."""
    if provider_name == "replay":
        return ReplayProvider(dataset)
    if provider_name == "ollama":
        return OllamaProvider(config)
    if provider_name == "openai":
        return OpenAICompatibleProvider(config)
    raise ContractError(f"unsupported provider: {provider_name}")
