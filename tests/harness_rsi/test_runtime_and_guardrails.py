"""Tests for HarnessAgentRuntime guardrail middleware and multi-provider adapters."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import httpx

from harness_rsi.models import HarnessPatch
from harness_rsi.providers import (
    OllamaProvider,
    OpenAICompatibleProvider,
    ReplayProvider,
)
from harness_rsi.runtime import HarnessAgentRuntime
from harness_rsi.seed import build_baseline_harness
from medicalrsi.marketing.dataset import load_dataset
from medicalrsi.marketing.fixtures import generate
from medicalrsi.marketing.tools import ToolRunner


def test_declarative_guardrails_intercept_and_recover_errors(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    generate(ds_dir, 20261208)
    ds = load_dataset(ds_dir)
    provider = ReplayProvider(ds)
    runtime = HarnessAgentRuntime()
    v0 = build_baseline_harness()

    # Feedback cases that trigger baseline wrong_count (G03 trend) and wrong_bucket (G03 version)
    trend_case = next(c for c in ds.cases_for("feedback") if c["case_id"].endswith("G03-trend"))
    version_case = next(c for c in ds.cases_for("feedback") if c["case_id"].endswith("G03-version"))

    # Under v0 (guardrails off, SOP checks missing), baseline reproduces both errors
    t0 = runtime.solve_case(trend_case, v0, provider, ToolRunner(ds, trend_case), gold=ds.gold[trend_case["case_id"]])
    v0_ver = runtime.solve_case(version_case, v0, provider, ToolRunner(ds, version_case), gold=ds.gold[version_case["case_id"]])
    assert t0.grade is not None and not t0.grade["passed"]
    assert "wrong_count" in t0.grade["failure_codes"]
    assert v0_ver.grade is not None and not v0_ver.grade["passed"]
    assert "wrong_bucket" in v0_ver.grade["failure_codes"]

    # Enable ONLY declarative guardrails (SOP checks still lack require_denom / separate_unknown)
    # Proves runtime guardrail middleware catches the error, forces retry, and recovers!
    g_on = copy.deepcopy(v0.guardrails)
    g_on["enforce_denominator_integrity"] = True
    g_on["enforce_unknown_bucket_separation"] = True
    g_on["budget_warning_ratio"] = 0.25
    hardened = v0.apply_patch(HarnessPatch(rationale="enable runtime guardrails", guardrails=g_on))

    t1 = runtime.solve_case(trend_case, hardened, provider, ToolRunner(ds, trend_case), gold=ds.gold[trend_case["case_id"]])
    v1 = runtime.solve_case(version_case, hardened, provider, ToolRunner(ds, version_case), gold=ds.gold[version_case["case_id"]])
    assert t1.status == "complete" and t1.grade is not None and t1.grade["passed"]
    assert any(i.rule == "denominator_integrity" and i.recovered for i in t1.guardrail_interventions)
    assert any(i.rule == "budget_warning" for i in t1.guardrail_interventions)

    assert v1.status == "complete" and v1.grade is not None and v1.grade["passed"]
    assert any(i.rule == "unknown_bucket_separation" and i.recovered for i in v1.guardrail_interventions)


def test_openai_and_ollama_providers_with_mock_transport(monkeypatch: Any) -> None:
    calls = {"openai": 0, "ollama": 0}

    def openai_handler(request: httpx.Request) -> httpx.Response:
        calls["openai"] += 1
        if calls["openai"] == 1:
            return httpx.Response(429, json={"error": "rate limit"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"answer": "ok", "citations": [], "follow_up": "继续？"})}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
            },
        )

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        calls["ollama"] += 1
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.6.0"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "gemma4:26b", "digest": "abc"}]})
        return httpx.Response(
            200,
            json={
                "message": {"content": json.dumps({"type": "final", "answer": {}})},
                "prompt_eval_count": 80,
                "eval_count": 20,
            },
        )

    orig_client = httpx.Client

    def make_openai_client(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = httpx.MockTransport(openai_handler)
        return orig_client(**kwargs)

    monkeypatch.setattr(httpx, "Client", make_openai_client)
    oai = OpenAICompatibleProvider({"base_url": "https://mock.local/v1", "api_key": "sk-test", "model": "gpt-4.1-mini"})
    reply = oai.complete("chat", [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}], {}, {})
    assert reply.payload["answer"] == "ok"
    assert reply.total_tokens == 150
    assert calls["openai"] == 2

    def make_ollama_client(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = httpx.MockTransport(ollama_handler)
        return orig_client(**kwargs)

    monkeypatch.setattr(httpx, "Client", make_ollama_client)
    ol = OllamaProvider({"model": {"name": "gemma4:26b", "base_url": "http://127.0.0.1:11434", "temperature": 0.0, "num_ctx": 4096, "num_predict": 512}})
    ident = ol.identity()
    assert ident["digest"] == "abc"
    ol_reply = ol.complete("solver", [{"role": "user", "content": "hi"}], {}, {})
    assert ol_reply.total_tokens == 100
