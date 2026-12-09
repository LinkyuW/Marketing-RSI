"""A reviewed chat correction reaches Improver without bypassing evaluation."""

from __future__ import annotations

import json
import http.client
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from medicalrsi.marketing.backend import ReplayBackend
from medicalrsi.marketing.cli import main as marketing_main
from medicalrsi.marketing.contracts import ContractError
from medicalrsi.marketing.dataset import load_dataset
from medicalrsi.marketing.evaluate import evaluate_run
from medicalrsi.marketing.fixtures import generate
from medicalrsi.marketing.improve import improve_run
from medicalrsi.marketing.report import verify_run
from medicalrsi.marketing.web.chat import MarketingChatService
from medicalrsi.marketing.web.feedback import FeedbackStore
from medicalrsi.marketing.web.server import ChatHTTPServer


class ObservingReplay(ReplayBackend):
    def __init__(self, dataset: Any) -> None:
        super().__init__(dataset)
        self.improver_inputs: list[list[dict[str, Any]]] = []

    def complete(self, role: str, messages: list[dict[str, str]], schema: dict[str, Any], context: dict[str, Any]) -> Any:
        if role == "improver":
            self.improver_inputs.append(context["feedback"])
        return super().complete(role, messages, schema, context)


def test_reviewed_correction_is_snapshotted_and_verified(tmp_path: Path) -> None:
    benchmark = tmp_path / "benchmark"
    generate(benchmark, 20261208)
    dataset = load_dataset(benchmark)
    backend = ObservingReplay(dataset)
    config = yaml.safe_load(Path("configs/marketing_voc.yaml").read_text(encoding="utf-8"))
    config["runs_root"] = str(tmp_path / "runs")
    config["evaluation"]["bootstrap_samples"] = 100

    feedback = FeedbackStore(tmp_path / "private" / "feedback.sqlite")
    response_id = feedback.record_response(
        dataset_sha="separate-workbuddy-snapshot", source_kind="synthetic",
        question="WorkBuddy 使用问题占比有变化吗？", model="gemma", route="agent", task_type="trend",
        answer={"answer": "最近一周是 4/14。", "structured_answer": {"findings": {"current": {"issue_posts": 4, "total_posts": 14}}}},
        trace=[{"type": "tool", "name": "count_posts", "ids": []}],
    )
    correction = feedback.submit(response_id, "count", "分母应排除官方笔记", "最近一周应为 4/12。")
    assert feedback.approved_rsi_items() == []
    assert feedback.submit(response_id, "count", "分母应排除官方笔记", "最近一周应为 4/12。")["id"] == correction["id"]
    with pytest.raises(ValueError, match="指定"):
        feedback.review(correction["id"], "approve")
    feedback.review(correction["id"], "approve", "skill")
    reviewed = feedback.approved_rsi_items(exclude_dataset_sha="another-benchmark")
    assert len(reviewed) == 1
    assert reviewed[0]["expected"]["correction"] == "最近一周应为 4/12。"
    assert reviewed[0]["review_status"] == "approved"
    assert reviewed[0]["review_target"] == "skill"
    assert reviewed[0]["reviewed_at_utc"]
    assert feedback.approved_rsi_items(exclude_dataset_sha="separate-workbuddy-snapshot") == []

    tool_response = feedback.record_response(
        dataset_sha="separate-workbuddy-snapshot", source_kind="synthetic",
        question="工具统计是多少？", model="tools", route="tools", task_type="trend",
        answer={"answer": "4/14"}, trace=[{"type": "tool", "name": "count_posts"}],
    )
    tool_feedback = feedback.submit(tool_response, "count", "统计工具分母不对", "应为 4/12")
    assert not tool_feedback["rsi_eligible"]
    feedback.review(tool_feedback["id"], "approve", "tool")
    assert len(feedback.approved_rsi_items()) == 1

    extra_ids = []
    for number in range(4):
        extra_response = feedback.record_response(
            dataset_sha="separate-workbuddy-snapshot", source_kind="synthetic",
            question=f"第 {number + 1} 条趋势问题", model="gemma", route="agent", task_type="trend",
            answer={"answer": "原结论待核对"}, trace=[{"type": "tool", "name": "count_posts"}],
        )
        extra = feedback.submit(extra_response, "scope", "时间范围选择不对", "应按完整自然日核对。")
        feedback.review(extra["id"], "approve", "skill")
        extra_ids.append(extra["id"])
    reviewed = feedback.approved_rsi_items(exclude_dataset_sha="another-benchmark", only_unlinked=True)
    assert len(reviewed) == 5

    run_dir = tmp_path / "runs" / "reviewed"
    frozen = improve_run(config, dataset, backend, run_dir, reviewed_feedback=reviewed)
    assert frozen["version"] == "v1"
    assert set(frozen["reviewed_feedback_used_ids"]) == {correction["id"], *extra_ids}
    assert {row.get("feedback_id") for items in backend.improver_inputs for row in items if row.get("feedback_id")} == set(frozen["reviewed_feedback_used_ids"])
    snapshot = (run_dir / "reviewed_feedback.jsonl").read_text(encoding="utf-8")
    assert [json.loads(line)["feedback_id"] for line in snapshot.splitlines()] == [row["feedback_id"] for row in reviewed]
    feedback.link_experiment("reviewed", frozen["reviewed_feedback_used_ids"])
    feedback.link_experiment("reviewed", frozen["reviewed_feedback_used_ids"])
    assert feedback.approved_rsi_items(only_unlinked=True) == []
    assert "reviewed" in next(item for item in feedback.list_items()["items"] if item["id"] == correction["id"])["experiment_runs"]
    evaluate_run(config, benchmark, backend, run_dir)
    assert verify_run(run_dir, "replay", benchmark)["assigned_cases"] == 30

    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    chat = MarketingChatService(benchmark, config_path, "configs/marketing_lora.yaml", feedback_db=feedback.path, skill_run_id="reviewed")
    assert chat.skill_hash == frozen["skill_hash"]
    assert chat.skill_info["engineering_only"] is True
    chat.ollama = ReplayBackend(dataset)
    answer = chat.reply("这个产品的使用问题趋势变化了吗？", [], "gemma")
    assert answer["response_id"]
    assert answer["route"] == "agent"
    followup = feedback.submit(answer["response_id"], "evidence", "需要复核原笔记", "请先核对引用笔记。")
    assert followup["rsi_eligible"]
    assert followup["tool_trace"]
    with (run_dir / "reviewed_feedback.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ContractError, match="reviewed feedback snapshot changed"):
        verify_run(run_dir, "replay", benchmark)


def test_local_feedback_http_requires_explicit_review_target(tmp_path: Path) -> None:
    feedback = FeedbackStore(tmp_path / "feedback.sqlite")
    response_id = feedback.record_response(
        dataset_sha="workbuddy-snapshot", source_kind="synthetic",
        question="使用问题变化了吗？", model="gemma", route="agent", task_type="trend",
        answer={"answer": "使用问题占比上升。", "citations": [{"id": "post-1", "excerpt": "用户反馈"}]},
        trace=[{"type": "tool", "name": "count_posts"}],
    )
    server = ChatHTTPServer(0, SimpleNamespace(feedback=feedback))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def request(path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            connection.request("POST", path, body=json.dumps(payload), headers={
                "Content-Type": "application/json",
                "Origin": f"http://127.0.0.1:{server.server_port}",
            })
            reply = connection.getresponse()
            return reply.status, json.loads(reply.read())
        finally:
            connection.close()

    try:
        status, submitted = request("/api/feedback", {
            "response_id": response_id, "category": "count",
            "issue": "分母计算不正确", "correction": "请排除官方笔记。",
        })
        assert status == 200
        assert submitted["citations"][0]["id"] == "post-1"
        assert submitted["tool_trace"][0]["name"] == "count_posts"
        status, _ = request("/api/feedback/review", {"feedback_id": submitted["id"], "decision": "approve", "target": None})
        assert status == 400
        assert feedback.approved_rsi_items() == []
        status, reviewed = request("/api/feedback/review", {"feedback_id": submitted["id"], "decision": "approve", "target": "skill"})
        assert status == 200
        assert reviewed["review_target"] == "skill"
        assert len(feedback.approved_rsi_items()) == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_improve_cli_links_only_used_corrections_and_resumes(tmp_path: Path) -> None:
    benchmark = tmp_path / "benchmark"
    generate(benchmark, 20261208)
    config = yaml.safe_load(Path("configs/marketing_voc.yaml").read_text(encoding="utf-8"))
    config["runs_root"] = str(tmp_path / "runs")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    feedback = FeedbackStore(tmp_path / "feedback.sqlite")
    response_id = feedback.record_response(
        dataset_sha="independent-workbuddy", source_kind="synthetic",
        question="WorkBuddy 版本问题有什么变化？", model="gemma", route="agent", task_type="version",
        answer={"answer": "问题都属于 v1。"}, trace=[{"type": "tool", "name": "count_posts"}],
    )
    correction = feedback.submit(response_id, "scope", "未知版本被算进 v1", "未知版本应独立列出。")
    feedback.review(correction["id"], "approve", "skill")
    command = [
        "improve", "--config", str(config_path), "--dataset", str(benchmark),
        "--backend", "replay", "--run-id", "cli-reviewed",
        "--reviewed-feedback-db", str(feedback.path),
    ]
    assert marketing_main(command) == 0
    assert feedback.approved_rsi_items(only_unlinked=True) == []
    assert "cli-reviewed" in feedback.list_items()["items"][0]["experiment_runs"]
    assert marketing_main([*command, "--resume"]) == 0
    next_command = ["cli-reviewed-next" if part == "cli-reviewed" else part for part in command]
    assert marketing_main(next_command) == 2
