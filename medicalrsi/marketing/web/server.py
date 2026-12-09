"""Loopback-only browser server for the WorkBuddy agent experience."""

from __future__ import annotations

import argparse
import json
import logging
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from medicalrsi.marketing.backend import BackendError
from medicalrsi.marketing.contracts import ContractError
from medicalrsi.marketing.web.chat import MarketingChatService
from medicalrsi.marketing.web.feedback import DEFAULT_FEEDBACK_DB


STATIC = Path(__file__).parent / "static"
DEMO_DATASET = "data/marketing/generated/workbuddy-chat-demo-v2"
DEMO_DAILY = "data/marketing/generated/workbuddy-chat-example-v2"
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/favicon.svg": ("favicon.svg", "image/svg+xml"),
}


class ChatHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, port: int, service: MarketingChatService) -> None:
        super().__init__(("127.0.0.1", port), ChatHandler)
        self.service = service


class ChatHandler(BaseHTTPRequestHandler):
    server: ChatHTTPServer
    server_version = "MarketingRSIChat/0.1"

    def _send(self, status: int, content: bytes, mime: str, *, cache: str = "no-store") -> None:
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; connect-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        try:
            self.wfile.write(content)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        self._send(status, json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), "application/json; charset=utf-8")

    def _local_request(self) -> bool:
        allowed = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        if self.headers.get("Host") not in allowed:
            self._json(403, {"error": "仅允许本地访问"})
            return False
        return True

    def do_GET(self) -> None:
        if not self._local_request():
            return
        if self.path == "/api/status":
            try:
                self._json(200, self.server.service.status())
            except Exception:
                logging.exception("status request failed")
                self._json(500, {"error": "无法读取本地服务状态"})
            return
        if self.path == "/api/feedback":
            try:
                self._json(200, self.server.service.feedback.list_items())
            except Exception:
                logging.exception("feedback list failed")
                self._json(500, {"error": "无法读取本地纠错记录"})
            return
        item = ASSETS.get(self.path)
        if item is None:
            self._json(404, {"error": "页面不存在"})
            return
        name, mime = item
        try:
            content = (STATIC / name).read_bytes()
        except OSError:
            self._json(500, {"error": "页面资源缺失"})
            return
        self._send(200, content, mime, cache="public, max-age=60")

    def do_POST(self) -> None:
        if not self._local_request():
            return
        if self.path not in {"/api/chat", "/api/feedback", "/api/feedback/review"}:
            self._json(404, {"error": "接口不存在"})
            return
        origin = self.headers.get("Origin")
        allowed = {f"http://127.0.0.1:{self.server.server_port}", f"http://localhost:{self.server.server_port}"}
        if origin is not None and origin not in allowed:
            self._json(403, {"error": "仅允许本地页面调用"})
            return
        if not self.headers.get("Content-Type", "").startswith("application/json"):
            self._json(415, {"error": "请发送 JSON 请求"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= 32_768:
            self._json(413, {"error": "消息过长或为空"})
            return
        try:
            request = json.loads(self.rfile.read(length))
            if not isinstance(request, dict):
                raise ValueError("请求格式不正确")
            if self.path == "/api/chat":
                if set(request) != {"message", "history", "model"}:
                    raise ValueError("请求格式不正确")
                response = self.server.service.reply(request["message"], request["history"], request["model"])
            elif self.path == "/api/feedback":
                if set(request) != {"response_id", "category", "issue", "correction"}:
                    raise ValueError("纠错格式不正确")
                response = self.server.service.feedback.submit(**request)
            else:
                if set(request) != {"feedback_id", "decision", "target"}:
                    raise ValueError("复核格式不正确")
                response = self.server.service.feedback.review(**request)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc)[:200]})
            return
        except (BackendError, ContractError) as exc:
            self._json(502, {"error": f"本地模型暂时无法完成回答：{str(exc)[:160]}"})
            return
        except Exception:
            logging.exception("chat request failed")
            self._json(500, {"error": "本地问答出现错误，请重试"})
            return
        self._json(200, response)

    def log_message(self, format: str, *args: Any) -> None:
        logging.info("%s %s", self.address_string(), format % args)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Open the local MarketingRSI chat experience")
    parser.add_argument("--dataset", default=DEMO_DATASET, help="validated local marketing snapshot")
    parser.add_argument("--config", default="configs/marketing_voc.yaml", help="Ollama model settings")
    parser.add_argument("--lora-config", default="configs/marketing_lora.yaml", help="local Qwen model settings")
    parser.add_argument("--adapter-run-id", help="verified marketing LoRA run to expose in the model menu")
    parser.add_argument("--skill-run-id", help="verified and improved skill experiment to use for structured answers")
    parser.add_argument("--feedback-db", default=str(DEFAULT_FEEDBACK_DB), help="local private correction queue")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    if not 1024 <= args.port <= 65535:
        parser.error("port must be between 1024 and 65535")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.dataset == DEMO_DATASET and not Path(args.dataset).exists():
        from medicalrsi.marketing.daily import build_snapshot, generate_sample

        profile = "configs/workbuddy_xhs.yaml"
        generate_sample(profile, DEMO_DAILY, "2026-12-09")
        build_snapshot(profile, DEMO_DAILY, "2026-12-09", DEMO_DATASET)
    service = MarketingChatService(args.dataset, args.config, args.lora_config, args.adapter_run_id, args.feedback_db, args.skill_run_id)
    server = ChatHTTPServer(args.port, service)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"MarketingRSI chat: {url}", flush=True)
    print(f"Dataset: {service.dataset.root} ({service.dataset.manifest['source_kind']})", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
