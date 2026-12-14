"""`cft mcp`: a stdio MCP server (stdlib only) with one tool, recall(question).

An agent whose session compacted can ask its whole original history instead of trusting its summary.
Newline-delimited JSON-RPC 2.0: initialize, notifications/initialized, ping, tools/list, tools/call.
NOTE: each recall call sends the session contents to the Savant API.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import IO

from . import api
from .diagnose import DiagnoseError
from .recall import Chat, latest_file, load_sessions, project_sessions, recall, render

PROTOCOL = "2024-11-05"
TOOL = {
    "name": "recall",
    "description": ("Ask the complete original record of this session (and any sessions given to the server) one "
                    "question. Nothing is summarized or indexed: the answer comes with exact quotes and turn ids, "
                    "checked by code, or it abstains. Use it when your context was compacted and you need an exact "
                    "detail, decision or tool result from earlier. Sends the session contents to the Savant API."),
    "inputSchema": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]},
}


def handle(msg: dict, paths: Callable[[], list[Path]], chat: Chat) -> dict | None:
    """One JSON-RPC message in, one response out (None for notifications)."""
    method, mid = msg.get("method"), msg.get("id")
    if mid is None:  # notification
        return None

    def ok(result):
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def err(code, text):
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": text}}

    if method == "initialize":
        return ok({"protocolVersion": PROTOCOL, "capabilities": {"tools": {}},
                   "serverInfo": {"name": "context-fidelity-recall", "version": "0.1.0"}})
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": [TOOL]})
    if method == "tools/call":
        params = msg.get("params") or {}
        if params.get("name") != "recall":
            return err(-32602, f"unknown tool: {params.get('name')}")
        question = str((params.get("arguments") or {}).get("question", "")).strip()
        if not question:
            return err(-32602, "recall needs a question")
        try:
            out = recall(load_sessions(paths()), question, chat)
            text, is_error = render(out), False
        except (DiagnoseError, OSError, RuntimeError) as error:
            text, is_error = f"recall failed: {error}", True
        return ok({"content": [{"type": "text", "text": text}], "isError": is_error})
    return err(-32601, f"method not found: {method}")


def serve(stdin: IO[str], stdout: IO[str], paths: Callable[[], list[Path]], chat: Chat = api.chat) -> None:
    for line in stdin:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            stdout.write(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}) + "\n")
            stdout.flush()
            continue
        reply = handle(msg, paths, chat)
        if reply is not None:
            stdout.write(json.dumps(reply) + "\n")
            stdout.flush()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cft mcp", description="MCP server (stdio) with one tool: recall(question).")
    ap.add_argument("--latest", action="store_true", help="the most recent session under ~/.claude/projects (default)")
    ap.add_argument("--session", type=Path, nargs="+")
    ap.add_argument("--project", type=Path)
    args = ap.parse_args(argv)
    if args.session:
        def paths() -> list[Path]:
            return list(args.session)
    elif args.project:
        def paths() -> list[Path]:
            return project_sessions(args.project)
    else:
        def paths() -> list[Path]:
            return [latest_file()]
    serve(sys.stdin, sys.stdout, paths)
    return 0
