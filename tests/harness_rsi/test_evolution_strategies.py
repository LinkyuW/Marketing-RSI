"""End-to-end tests for Meta-Harness, GEPA Pareto, Harness2 PPC, TraceFilesystem, and Holdout integrity."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness_rsi.evolution import EvolutionContext, EvolutionEngine, build_strategy
from harness_rsi.gating import HarnessGate
from harness_rsi.holdout import evaluate_holdout, verify_holdout_run
from harness_rsi.models import HarnessTree
from harness_rsi.providers import ReplayProvider
from harness_rsi.runtime import HarnessAgentRuntime
from harness_rsi.seed import build_baseline_harness
from harness_rsi.traces import FailureMiner, TraceFilesystem
from medicalrsi.marketing.contracts import ContractError
from medicalrsi.marketing.dataset import load_dataset
from medicalrsi.marketing.fixtures import generate


def test_trace_filesystem_holdout_isolation_and_tools(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    generate(ds_dir, 20261208)
    ds = load_dataset(ds_dir)
    holdout_ids = {c["case_id"] for c in ds.cases_for("holdout")}
    tfs = TraceFilesystem(tmp_path / "tfs", holdout_case_ids=holdout_ids)

    v0 = build_baseline_harness()
    provider = ReplayProvider(ds)
    runtime = HarnessAgentRuntime()
    fb_cases = ds.cases_for("feedback")[:3]
    traces = [runtime.solve_case(c, v0, provider, __import__("medicalrsi.marketing.tools", fromlist=["ToolRunner"]).ToolRunner(ds, c), gold=ds.gold[c["case_id"]]) for c in fb_cases]

    from harness_rsi.gating import compute_objective_metrics

    m = compute_objective_metrics(traces)
    tfs.record_candidate(
        candidate_id="cand-r0-seed",
        parent_id=None,
        harness=v0,
        metrics=m,
        traces=traces,
        phase="feedback",
        accepted=True,
        strategy="meta_harness",
        round_number=0,
    )
    assert len(tfs.list_candidates()) == 1
    assert "count_posts" in tfs.read_harness_file("cand-r0-seed", "tool_guidance/tools.yaml")
    assert tfs.grep_traces("count_posts")
    assert tfs.read_trace("cand-r0-seed", fb_cases[0]["case_id"])["case_id"] == fb_cases[0]["case_id"]

    # Holdout traces must NEVER enter TraceFilesystem or FailureMiner
    with pytest.raises(ContractError, match="holdout isolation"):
        tfs.record_candidate(
            candidate_id="bad-holdout",
            parent_id=None,
            harness=v0,
            metrics=m,
            traces=traces,
            phase="holdout",
            accepted=False,
            strategy="meta_harness",
            round_number=1,
        )
    holdout_case = ds.cases_for("holdout")[0]
    leaked_trace = runtime.solve_case(holdout_case, v0, provider, __import__("medicalrsi.marketing.tools", fromlist=["ToolRunner"]).ToolRunner(ds, holdout_case))
    with pytest.raises(ContractError, match="holdout"):
        FailureMiner.mine_from_traces([leaked_trace], holdout_case_ids=holdout_ids)


@pytest.mark.parametrize("strategy_name", ["meta_harness", "gepa_pareto", "harness2_ppc"])
def test_all_strategies_improve_holdout_and_pass_4_step_gate(tmp_path: Path, strategy_name: str) -> None:
    ds_dir = tmp_path / "ds"
    generate(ds_dir, 20261208)
    ds = load_dataset(ds_dir, include_holdout_gold=False)
    holdout_ids = {c["case_id"] for c in ds.cases_for("holdout")}
    ws = tmp_path / f"ws_{strategy_name}"
    provider = ReplayProvider(ds)
    runtime = HarnessAgentRuntime()
    tfs = TraceFilesystem(ws / "trace_fs", holdout_case_ids=holdout_ids)

    ctx = EvolutionContext(
        dataset=ds,
        provider=provider,
        runtime=runtime,
        gate=HarnessGate(),
        trace_fs=tfs,
        workspace_dir=ws,
        rounds=1,
        candidates_per_round=3,
    )
    final_harness, result = EvolutionEngine(build_strategy(strategy_name)).run(ctx)
    assert result.improved is True
    assert result.promoted_regression_cases
    assert (ws / "frozen_harness" / "skills" / "sop.json").is_file()
    assert HarnessTree.from_files(ws / "frozen_harness").content_hash() == result.final_hash

    if strategy_name in {"meta_harness", "gepa_pareto"}:
        # Candidate index 2 intentionally emits forbidden SYN-* case ID and must be rejected at Step 0
        step0_rejects = [c for c in result.candidates if c.gate_report and not c.gate_report.steps[0].passed]
        assert step0_rejects

    if strategy_name == "harness2_ppc":
        assert len(final_harness.experience_memory) >= 2
        assert (ws / "experience_library" / "marketing_voc" / "INDEX.md").is_file()

    holdout_dir = ws / "holdout"
    metrics = evaluate_holdout(
        baseline_harness=build_baseline_harness(),
        candidate_harness=final_harness,
        dataset_root=ds_dir,
        provider=provider,
        runtime=runtime,
        out_dir=holdout_dir,
        bootstrap_samples=50,
    )
    assert metrics["arms"]["A"]["passed"] == 26
    assert metrics["arms"]["B"]["passed"] == 30
    assert metrics["arms"]["B"]["p0_errors"] == 0
    if strategy_name == "gepa_pareto":
        assert metrics["token_savings_percent"] > 30.0

    verified = verify_holdout_run(holdout_dir, ds_dir)
    assert verified == metrics

    # Tamper detection check
    paired_csv = holdout_dir / "paired.csv"
    paired_csv.write_text(paired_csv.read_text(encoding="utf-8").replace("G11", "G99", 1), encoding="utf-8")
    with pytest.raises(ContractError, match="tampered"):
        verify_holdout_run(holdout_dir, ds_dir)
