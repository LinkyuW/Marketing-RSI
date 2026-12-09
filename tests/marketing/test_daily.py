"""Check the WorkBuddy two-source daily archive and review report."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from medicalrsi.marketing.cli import main
from medicalrsi.marketing.contracts import ContractError, read_json
from medicalrsi.marketing.daily import build_snapshot, generate_sample, ingest_day, render_report
from medicalrsi.marketing.dataset import load_dataset
from medicalrsi.marketing.tools import ToolRunner


PROFILE = Path("configs/workbuddy_xhs.yaml")


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_repeated_search_results_are_counted_once_and_report_is_bound(tmp_path: Path) -> None:
    daily = tmp_path / "daily"
    snapshot = tmp_path / "snapshot"
    generate_sample(PROFILE, daily, "2026-12-09")
    summary = build_snapshot(PROFILE, daily, "2026-12-09", snapshot)
    assert summary["search_observations"] > summary["search_rows"]
    assert summary["search_rows"] == 42
    assert summary["search_official_excluded"] == 14
    assert summary["search_customer_rows"] == 28
    assert len(_rows(snapshot / "official_posts.jsonl")) == 14
    assert len(_rows(snapshot / "posts.jsonl")) == 28
    dataset = load_dataset(snapshot, for_analysis=True)
    case = dataset.cases[0]
    assert ToolRunner(dataset, case).dispatch("count_posts", {"window": "current", "dedupe": "canonical", "group_by": "none"})["total_posts"] == 14

    config = yaml.safe_load(Path("configs/marketing_voc.yaml").read_text(encoding="utf-8"))
    config["runs_root"] = str(tmp_path / "runs" / "marketing")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert main(["analyze", "--config", str(config_path), "--dataset", str(snapshot), "--backend", "replay", "--run-id", "daily1"]) == 0
    run = tmp_path / "runs" / "marketing-analysis" / "daily1"
    report = tmp_path / "report.md"
    assert render_report(snapshot, run, report)["analysis_status"] == "complete"
    report_text = report.read_text(encoding="utf-8")
    assert "去重且限于比较窗口" in report_text
    assert "工程回放" in report_text
    assert "WorkBuddy 小红书日报" in report_text

    other = tmp_path / "other"
    build_snapshot(PROFILE, daily, "2026-12-08", other)
    with pytest.raises(ContractError, match="does not belong"):
        render_report(other, run, tmp_path / "wrong.md")


def test_missing_collection_is_not_treated_as_zero_posts(tmp_path: Path) -> None:
    daily = tmp_path / "daily"
    generate_sample(PROFILE, daily, "2026-12-09")
    (daily / "search" / "2026-12-07.meta.json").unlink()
    (daily / "search" / "2026-12-07.jsonl").unlink()
    snapshot = tmp_path / "snapshot"
    summary = build_snapshot(PROFILE, daily, "2026-12-09", snapshot)
    assert summary["coverage"]["search"]["current"] == "missing"
    dataset = load_dataset(snapshot, for_analysis=True)
    result = ToolRunner(dataset, dataset.cases[0]).dispatch("count_posts", {"window": "current", "dedupe": "canonical", "group_by": "none"})
    assert result["total_posts"] is None
    assert result["issue_posts"] is None


def test_ingest_accepts_older_observed_note_and_removes_session_query(tmp_path: Path) -> None:
    account = tmp_path / "account.jsonl"
    search = tmp_path / "search.jsonl"
    account.write_text(json.dumps({"note_id": "official1", "published_at_utc": "2026-12-07T04:00:00Z", "text": "WorkBuddy 官方笔记", "is_official": True, "source_url": "https://www.xiaohongshu.com/explore/official1?xsec_token=secret"}, ensure_ascii=False) + "\n", encoding="utf-8")
    search.write_text(json.dumps({"note_id": "user1", "published_at_utc": "2026-12-06T04:00:00Z", "text": "WorkBuddy 闪退", "is_official": False, "source_url": "https://www.xiaohongshu.com/explore/user1?xsec_token=secret"}, ensure_ascii=False) + "\n", encoding="utf-8")
    daily = tmp_path / "daily"
    result = ingest_day(PROFILE, daily, "2026-12-08", account, search, collected_at_utc="2026-12-08T15:00:00Z")
    assert result["account_rows"] == result["search_rows"] == 1
    assert _rows(daily / "account" / "2026-12-08.jsonl")[0]["source_url"] == "https://www.xiaohongshu.com/explore/official1"
    assert "secret" not in (daily / "search" / "2026-12-08.jsonl").read_text(encoding="utf-8")
    assert read_json(daily / "search" / "2026-12-08.meta.json")["status"] == "complete"
    with pytest.raises(ContractError, match="after collection"):
        search.write_text(json.dumps({"note_id": "future", "published_at_utc": "2026-12-09T04:00:00Z", "text": "WorkBuddy", "is_official": False}) + "\n", encoding="utf-8")
        ingest_day(PROFILE, tmp_path / "later", "2026-12-08", account, search, collected_at_utc="2026-12-08T15:00:00Z")
    search.write_text(json.dumps({"note_id": "bad-url", "published_at_utc": "2026-12-07T04:00:00Z", "text": "WorkBuddy", "is_official": False, "source_url": "https://www.xiaohongshu.com:broken/explore/bad-url"}) + "\n", encoding="utf-8")
    with pytest.raises(ContractError, match="source_url"):
        ingest_day(PROFILE, tmp_path / "invalid-url", "2026-12-08", account, search, collected_at_utc="2026-12-08T15:00:00Z")


def test_missing_source_is_recorded_explicitly(tmp_path: Path) -> None:
    account = tmp_path / "account.jsonl"
    account.write_text("", encoding="utf-8")
    daily = tmp_path / "daily"
    result = ingest_day(PROFILE, daily, "2026-12-08", account, None, collected_at_utc="2026-12-08T15:00:00Z")
    assert result["search_status"] == "missing"
    assert read_json(daily / "search" / "2026-12-08.meta.json")["status"] == "missing"
    assert not (daily / "search" / "2026-12-08.jsonl").exists()
