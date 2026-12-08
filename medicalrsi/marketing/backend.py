"""Deterministic replay and loopback-only Ollama model backends."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

from medicalrsi.marketing.contracts import ContractError, resource_json
from medicalrsi.marketing.dataset import Dataset


class BackendError(RuntimeError):
    """The requested model response could not be obtained."""


@dataclass(frozen=True)
class ModelReply:
    """A parsed model response and reported inference usage."""

    payload: dict[str, Any]
    tokens: int | None = None
    duration_ms: int | None = None


def _share(issue: int | None, total: int | None) -> int | None:
    if issue is None or total is None or total == 0:
        return None
    return int((Decimal(10000) * Decimal(issue) / Decimal(total)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _delta(cur_i: int | None, cur_n: int | None, ref_i: int | None, ref_n: int | None) -> int | None:
    if None in (cur_i, cur_n, ref_i, ref_n) or not cur_n or not ref_n:
        return None
    return int((Decimal(10000) * (Decimal(cur_i) / Decimal(cur_n) - Decimal(ref_i) / Decimal(ref_n))).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


class ReplayBackend:
    """Return scripted tool actions and calculated finals without a model or network."""

    name = "replay"

    def __init__(self, dataset: Dataset) -> None:
        self.dataset = dataset

    def identity(self) -> dict[str, Any]:
        return {"backend": "replay", "version": 1}

    def complete(self, role: str, messages: list[dict[str, str]], schema: dict[str, Any], context: dict[str, Any]) -> ModelReply:
        if role == "improver":
            skill = json.loads(json.dumps(context["skill"]))
            candidate_index = context["candidate_index"]
            if candidate_index == 0:
                skill["checks"] = list(dict.fromkeys([*skill["checks"], "require_denom", "separate_unknown"]))
                skill["notes"] = ["Use canonical counts and preserve the denominator.", "Keep unknown versions in their own bucket."]
            elif candidate_index == 2:
                skill["notes"] = ["SYN-123-G01-trend is a forbidden memorized case."]
            return ModelReply(skill, duration_ms=0)
        case = context["case"]
        skill = context["skill"]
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
            return ModelReply({"type": "tool", "name": name, "arguments": arguments}, duration_ms=0)
        by_name = {(row["name"], row["arguments"].get("window")): row["result"] for row in observations}
        evidence: list[dict[str, str]] = []
        baseline_error = self.dataset.replay.get(case["case_id"], {}).get("baseline_error")
        if task == "trend":
            reference = by_name[("count_posts", "reference")]
            current = dict(by_name[("count_posts", "current")])
            if baseline_error == "wrong_count" and "require_denom" not in skill["checks"] and current["total_posts"] is not None:
                current["total_posts"] += 1
            finding: dict[str, Any] = {}
            for key, row in (("reference", reference), ("current", current)):
                finding[key] = {"issue_posts": row["issue_posts"], "total_posts": row["total_posts"], "share_bp": _share(row["issue_posts"], row["total_posts"])}
                for item in by_name[("find_evidence", key)]["items"][:1]:
                    evidence.append({"fact": f"trend.{key}", "kind": "post", "id": item["post_id"]})
            delta = _delta(current["issue_posts"], current["total_posts"], reference["issue_posts"], reference["total_posts"])
            finding.update(delta_bp=delta, direction="unknown" if delta is None else "up" if delta > 0 else "down" if delta < 0 else "flat")
            status = "ok" if delta is not None else "insufficient_data"
            action_type = "monitor" if status == "ok" else "collect_more"
        elif task == "version":
            row = by_name[("count_posts", "current")]
            buckets = [dict(bucket) for bucket in row["by_version"]]
            unknown = row["unknown_count"]
            if baseline_error == "wrong_bucket" and "separate_unknown" not in skill["checks"] and unknown:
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
            consistency = "unknown" if creative_value is None or terms_value is None else "consistent" if creative_value == terms_value else "conflict"
            finding = {"claim_field": case["claim_field"], "creative_value": creative_value, "terms_value": terms_value, "consistency": consistency}
            status = "insufficient_data" if consistency == "unknown" else "ok"
            action_type = "collect_more" if consistency == "unknown" else "review_copy" if consistency == "conflict" else "no_action"
        answer = {
            "case_id": case["case_id"], "product_id": case["product_id"], "task_type": task,
            "status": status, "findings": finding, "evidence": evidence,
            "action": {"type": action_type, "rationale": "Decision based on the cited local snapshot."},
        }
        return ModelReply({"type": "final", "answer": answer}, duration_ms=0)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        raise BackendError("model endpoint redirected")


class OllamaBackend:
    """Call a local Ollama Chat API with structured JSON and no proxy."""

    name = "ollama"

    def __init__(self, config: dict[str, Any]) -> None:
        model = config["model"]
        parsed = urllib.parse.urlparse(model["base_url"])
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"} or parsed.username or parsed.password or parsed.path not in {"", "/"}:
            raise ContractError("Ollama base_url must be a plain local loopback HTTP origin")
        self.base_url = model["base_url"].rstrip("/")
        self.model = model
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def _request(self, path: str, payload: dict[str, Any] | None, timeout: float) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(self.base_url + path, data=body, headers={"Content-Type": "application/json"} if body else {}, method="POST" if body else "GET")
        try:
            with self.opener.open(request, timeout=timeout) as response:
                return json.load(response)
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            raise BackendError(f"Ollama request failed: {exc}") from exc

    def identity(self) -> dict[str, Any]:
        version = self._request("/api/version", None, 5)
        tags = self._request("/api/tags", None, 5)
        models = [row for row in tags.get("models", []) if row.get("name") == self.model["name"] or row.get("model") == self.model["name"]]
        if not models:
            raise BackendError(f"Ollama model is not installed: {self.model['name']}")
        return {"backend": "ollama", "version": version.get("version"), "model": self.model["name"], "digest": models[0].get("digest")}

    def complete(self, role: str, messages: list[dict[str, str]], schema: dict[str, Any], context: dict[str, Any]) -> ModelReply:
        started = time.monotonic()
        payload = {
            "model": self.model["name"], "messages": messages, "stream": False, "format": schema, "think": False,
            "options": {"temperature": self.model["temperature"], "num_ctx": self.model["num_ctx"], "num_predict": self.model["num_predict"], "seed": context.get("seed", 11)},
        }
        result = self._request("/api/chat", payload, max(1.0, context.get("timeout", 30)))
        try:
            parsed = json.loads(result["message"]["content"])
            if not isinstance(parsed, dict):
                raise ValueError("model reply is not a JSON object")
        except (KeyError, TypeError, ValueError) as exc:
            raise BackendError(f"invalid Ollama reply: {exc}") from exc
        return ModelReply(parsed, result.get("eval_count"), int((time.monotonic() - started) * 1000))
