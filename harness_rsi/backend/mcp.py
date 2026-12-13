"""MCP (Model Context Protocol) JSON-RPC 2.0 Streamable HTTP handler (spec 2025-11-25)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from medicalrsi.marketing.contracts import ContractError

MCP_PROTOCOL_VERSION = "2025-11-25"

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "orchestrate_compliance_voc",
        "description": "Run the Compliance & VOC Multi-Agent Orchestrator with 3-way intent routing, hybrid RAG, AAIF skills, and 3-tier memory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "User query about compliance, marketing claims, or VOC complaints."},
                "session_id": {"type": "string", "default": "mcp-session"},
                "user_id": {"type": "string", "default": "mcp-client"},
                "version_id": {"type": "string", "description": "Optional pinned harness version ID."},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "hybrid_rag_search",
        "description": "Search advertising law, Xiaohongshu rules, claims, and VOC notes via Qdrant dense + BM25 sparse RRF fusion.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query text."},
                "version_id": {"type": "string", "description": "Optional harness version ID supplying rag_policy."},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_agent_skills",
        "description": "Level 1 Progressive Disclosure: list installed AAIF SKILL.md packages and lightweight metadata.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "get_agent_skill",
        "description": "Level 2/3 Progressive Disclosure: read full SKILL.md instructions or a specific reference file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "skill_id": {"type": "string", "description": "Skill ID or directory slug (e.g. xhs_compliance_v1 or xhs-compliance)."},
                "reference": {"type": "string", "description": "Optional Level 3 reference file under references/."},
            },
            "required": ["skill_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_harness_version",
        "description": "Inspect the active stable (or specified) 8-component HarnessTree snapshot and its canonical files.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "version_id": {"type": "string", "description": "Optional harness version ID; defaults to active stable."},
            },
            "additionalProperties": False,
        },
    },
]


def _jsonrpc_ok(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_err(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _tool_ok(data: Any) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False, indent=2)}],
        "structuredContent": data if isinstance(data, dict) else {"result": data},
        "isError": False,
    }


def _tool_err(message: str) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": message}],
        "isError": True,
    }


async def handle_mcp_request(app_state: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Handle a single JSON-RPC 2.0 MCP request against live FastAPI application state."""
    if not isinstance(payload, dict) or payload.get("jsonrpc") != "2.0" or not isinstance(payload.get("method"), str):
        return _jsonrpc_err(payload.get("id") if isinstance(payload, dict) else None, -32600, "Invalid Request")

    req_id = payload.get("id")
    method = payload["method"]
    params = payload.get("params") or {}
    if not isinstance(params, dict):
        return _jsonrpc_err(req_id, -32602, "Invalid params: must be an object")

    if method == "initialize":
        return _jsonrpc_ok(
            req_id,
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "serverInfo": {"name": "marketing-rsi-mcp", "version": "2.1.0"},
                "capabilities": {"tools": {}, "resources": {}},
            },
        )

    if method == "notifications/initialized":
        return _jsonrpc_ok(req_id, {})

    if method == "tools/list":
        return _jsonrpc_ok(req_id, {"tools": MCP_TOOLS})

    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        if not isinstance(name, str) or not isinstance(args, dict):
            return _jsonrpc_err(req_id, -32602, "Invalid params for tools/call")

        if name == "list_agent_skills":
            return _jsonrpc_ok(req_id, _tool_ok({"items": app_state.skills.list_skills()}))

        if name == "get_agent_skill":
            skill_id = args.get("skill_id")
            if not isinstance(skill_id, str) or not skill_id.strip():
                return _jsonrpc_ok(req_id, _tool_err("skill_id is required"))
            skill = app_state.skills.get_skill(skill_id)
            if skill is None:
                return _jsonrpc_ok(req_id, _tool_err(f"unknown skill: {skill_id}"))
            ref = args.get("reference")
            if isinstance(ref, str) and ref.strip():
                try:
                    ref_text = app_state.skills.read_reference(skill_id, ref)
                except (FileNotFoundError, ValueError) as exc:
                    return _jsonrpc_ok(req_id, _tool_err(str(exc)))
                return _jsonrpc_ok(
                    req_id,
                    _tool_ok({"skill_id": skill["skill_id"], "reference": ref, "content": ref_text}),
                )
            return _jsonrpc_ok(req_id, _tool_ok(skill))

        if name == "get_harness_version":
            routing = app_state.router.get_routing()
            vid = args.get("version_id") or routing["stable_version_id"]
            try:
                tree = app_state.registry.get_tree(str(vid))
            except ContractError as exc:
                return _jsonrpc_ok(req_id, _tool_err(str(exc)))
            return _jsonrpc_ok(
                req_id,
                _tool_ok(
                    {
                        "version_id": str(vid),
                        "harness_hash": tree.content_hash(),
                        "components": 8,
                        "files": tree.to_files(),
                    }
                ),
            )

        if name == "hybrid_rag_search":
            query = args.get("query")
            if not isinstance(query, str) or not query.strip():
                return _jsonrpc_ok(req_id, _tool_err("query is required"))
            routing = app_state.router.get_routing()
            vid = args.get("version_id") or routing["stable_version_id"]
            try:
                harness = app_state.registry.get_tree(str(vid))
            except ContractError as exc:
                return _jsonrpc_ok(req_id, _tool_err(str(exc)))
            res = await asyncio.to_thread(app_state.rag.retrieve, query, harness)
            return _jsonrpc_ok(req_id, _tool_ok(res))

        if name == "orchestrate_compliance_voc":
            query = args.get("query")
            if not isinstance(query, str) or not query.strip():
                return _jsonrpc_ok(req_id, _tool_err("query is required"))
            pinned = args.get("version_id")
            try:
                decision = app_state.router.choose_route(
                    sticky_key=str(args.get("user_id") or "mcp-client"),
                    pinned_version_id=str(pinned) if pinned else None,
                )
                harness = app_state.registry.get_tree(decision.version_id)
                res = await app_state.orchestrator.handle_query(
                    query=query,
                    harness=harness,
                    session_id=str(args.get("session_id") or "mcp-session"),
                    user_id=str(args.get("user_id") or "mcp-client"),
                    version_id=decision.version_id,
                    route_bucket=decision.route_bucket,
                )
            except ContractError as exc:
                return _jsonrpc_ok(req_id, _tool_err(str(exc)))
            return _jsonrpc_ok(req_id, _tool_ok(res))

        return _jsonrpc_err(req_id, -32602, f"Unknown tool: {name}")

    if method == "resources/list":
        resources: list[dict[str, Any]] = [
            {
                "uri": "harness://active/manifest",
                "name": "Active 8-Component Harness Manifest",
                "mimeType": "application/json",
            }
        ]
        for skill in app_state.skills.list_skills():
            resources.append(
                {
                    "uri": f"skill://{skill['name']}/SKILL.md",
                    "name": f"Skill: {skill['display_name']}",
                    "description": skill["description"],
                    "mimeType": "text/markdown",
                }
            )
        return _jsonrpc_ok(req_id, {"resources": resources})

    if method == "resources/read":
        uri = params.get("uri")
        if not isinstance(uri, str) or not uri:
            return _jsonrpc_err(req_id, -32602, "Invalid params: uri is required")
        if uri == "harness://active/manifest":
            routing = app_state.router.get_routing()
            vid = routing["stable_version_id"]
            tree = app_state.registry.get_tree(vid)
            payload_json = json.dumps(
                {"version_id": vid, "harness_hash": tree.content_hash(), "files": tree.to_files()},
                ensure_ascii=False,
                indent=2,
            )
            return _jsonrpc_ok(
                req_id,
                {"contents": [{"uri": uri, "mimeType": "application/json", "text": payload_json}]},
            )
        if uri.startswith("skill://"):
            rest = uri.removeprefix("skill://")
            parts = rest.split("/", 1)
            skill_name = parts[0]
            subpath = parts[1] if len(parts) > 1 else "SKILL.md"
            skill = app_state.skills.get_skill(skill_name)
            if skill is None:
                return _jsonrpc_err(req_id, -32602, f"Unknown skill resource: {uri}")
            if subpath == "SKILL.md":
                return _jsonrpc_ok(
                    req_id,
                    {"contents": [{"uri": uri, "mimeType": "text/markdown", "text": skill["content"]}]},
                )
            try:
                ref_text = app_state.skills.read_reference(skill_name, subpath)
            except (FileNotFoundError, ValueError) as exc:
                return _jsonrpc_err(req_id, -32602, str(exc))
            return _jsonrpc_ok(
                req_id,
                {"contents": [{"uri": uri, "mimeType": "text/markdown", "text": ref_text}]},
            )
        return _jsonrpc_err(req_id, -32602, f"Unknown resource URI: {uri}")

    return _jsonrpc_err(req_id, -32601, f"Method not found: {method}")
