"""Minimal MCP (Model Context Protocol) stdio client.

Spawns a server command, speaks JSON-RPC 2.0 over its stdin/stdout and exposes
handshake, discovery and invocation as tools. Both newline-delimited and
``Content-Length`` framed transports are accepted, so older servers still work.
"""

from __future__ import annotations

import asyncio
import json
import os
import queue
import signal
import subprocess
import threading
from pathlib import Path

from ultra import guard
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _truncate

PROTOCOL_VERSION = "2024-11-05"
MAX_STDERR = 4_000


class StdioSession:
    """One MCP server process, driven synchronously by a reader thread."""

    def __init__(self, argv: list[str], cwd: Path, env: dict, timeout: float):
        self.timeout = timeout
        self._queue: queue.Queue = queue.Queue()
        self._stderr: list[bytes] = []
        self._id = 0
        self.proc = subprocess.Popen(
            argv,
            cwd=str(cwd),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            start_new_session=True,
        )
        threading.Thread(target=self._pump, daemon=True).start()
        threading.Thread(target=self._drain_stderr, daemon=True).start()

    # -- transport --------------------------------------------------------- #

    def _pump(self) -> None:
        stream = self.proc.stdout
        if stream is None:
            self._queue.put(None)
            return
        while True:
            try:
                line = stream.readline()
            except (OSError, ValueError):
                break
            if not line:
                break
            head = line.strip()
            if not head:
                continue
            payload = head
            if head.lower().startswith(b"content-length:"):
                try:
                    length = int(head.split(b":", 1)[1].strip())
                except (IndexError, ValueError):
                    continue
                while True:
                    header = stream.readline()
                    if not header or not header.strip():
                        break
                chunks: list[bytes] = []
                remaining = length
                while remaining > 0:
                    chunk = stream.read(remaining)
                    if not chunk:
                        break
                    chunks.append(chunk)
                    remaining -= len(chunk)
                payload = b"".join(chunks)
            try:
                message = json.loads(payload.decode("utf-8", "replace"))
            except json.JSONDecodeError:
                continue  # servers sometimes log to stdout; not a protocol error
            self._queue.put(message)
        self._queue.put(None)

    def _drain_stderr(self) -> None:
        stream = self.proc.stderr
        if stream is None:
            return
        while True:
            try:
                line = stream.readline()
            except (OSError, ValueError):
                return
            if not line:
                return
            self._stderr.append(line)
            if sum(len(item) for item in self._stderr) > MAX_STDERR:
                del self._stderr[: len(self._stderr) // 2]

    def stderr_text(self) -> str:
        raw = b"".join(self._stderr).decode("utf-8", "replace")
        return raw[-MAX_STDERR:].strip()

    def send(self, message: dict) -> None:
        if self.proc.stdin is None:
            raise RuntimeError("server stdin is closed")
        data = json.dumps(message, ensure_ascii=False).encode("utf-8") + b"\n"
        self.proc.stdin.write(data)
        self.proc.stdin.flush()

    def notify(self, method: str, params: dict | None = None) -> None:
        self.send({"jsonrpc": "2.0", "method": method, "params": params or {}})

    def request(self, method: str, params: dict | None = None) -> dict:
        self._id += 1
        rid = self._id
        self.send(
            {"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}}
        )
        while True:
            try:
                message = self._queue.get(timeout=self.timeout)
            except queue.Empty:
                raise TimeoutError(
                    f"no reply to {method!r} within {self.timeout:.0f}s"
                ) from None
            if message is None:
                raise RuntimeError(f"server closed the stream during {method!r}")
            if not isinstance(message, dict) or message.get("id") != rid:
                continue
            if "error" in message:
                error = message.get("error") or {}
                detail = error.get("message") if isinstance(error, dict) else error
                raise RuntimeError(f"{method} failed: {detail}")
            result = message.get("result")
            return result if isinstance(result, dict) else {"value": result}

    def close(self) -> None:
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        except OSError:
            pass
        if self.proc.poll() is None:
            self._signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._signal(signal.SIGKILL)
                self.proc.wait(timeout=5)
        for stream in (self.proc.stdout, self.proc.stderr):
            try:
                if stream is not None:
                    stream.close()
            except OSError:
                pass

    def _signal(self, how: int) -> None:
        """Signal the whole process group; fall back to the one process."""
        try:
            os.killpg(os.getpgid(self.proc.pid), how)
        except (OSError, AttributeError):
            try:
                if how == signal.SIGKILL:
                    self.proc.kill()
                else:
                    self.proc.terminate()
            except OSError:
                pass


def _spawn(ctx: ToolContext, args: dict) -> tuple[StdioSession | None, ToolOutcome | None]:
    command = str(args.get("command") or "").strip()
    if not command:
        return None, ToolOutcome.failure("command is required")
    extra = [str(item) for item in (args.get("args") or [])]
    timeout = guard.arg_float(args, "timeout_s", 30.0, lo=1.0, hi=300.0)
    try:
        candidate = guard.contained(ctx.workspace, command)
    except ValueError:
        # Servers may legitimately be an absolute binary outside the workspace;
        # only workspace-relative scripts get the resolved-path treatment.
        candidate = Path(command)
    argv = [str(candidate) if candidate.is_file() else command, *extra]
    env = guard.safe_env({"PYTHONUNBUFFERED": "1"})
    try:
        session = StdioSession(argv, ctx.workspace.resolve(), env, timeout)
    except FileNotFoundError:
        return None, ToolOutcome.failure(f"server command not found: {command}")
    except OSError as exc:
        return None, ToolOutcome.failure(f"could not start {command}: {exc}")
    return session, None


def _handshake(session: StdioSession) -> dict:
    info = session.request(
        "initialize",
        {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "ultra", "version": "2.0"},
        },
    )
    session.notify("notifications/initialized")
    return info


def _failure_from(session: StdioSession, exc: Exception) -> ToolOutcome:
    detail = f"{type(exc).__name__}: {exc}"
    stderr = session.stderr_text()
    if stderr:
        detail += f"\nserver stderr:\n{stderr}"
    return ToolOutcome.failure(detail)


def _list_sync(args: dict, ctx: ToolContext) -> ToolOutcome:
    session, err = _spawn(ctx, args)
    if err is not None:
        return err
    assert session is not None
    try:
        info = _handshake(session)
        listing = session.request("tools/list", {})
    except Exception as exc:  # noqa: BLE001 - a foreign process failed
        return _failure_from(session, exc)
    finally:
        session.close()
    entries = [item for item in (listing.get("tools") or []) if isinstance(item, dict)]
    lines = [f"{len(entries)} tool(s) from {args['command']}:"]
    for entry in entries:
        name = str(entry.get("name") or "?")
        description = str(entry.get("description") or "").strip()
        lines.append(f"- {name}{': ' + _truncate(description, 200) if description else ''}")
    server = info.get("serverInfo") if isinstance(info.get("serverInfo"), dict) else {}
    return ToolOutcome(
        ok=True,
        summary=_truncate("\n".join(lines)),
        data={
            "server": server,
            "tools": [str(entry.get("name")) for entry in entries],
            "schemas": entries,
        },
    )


def _call_sync(args: dict, ctx: ToolContext) -> ToolOutcome:
    tool_name = str(args.get("tool") or '').strip()
    if not tool_name:
        return ToolOutcome.failure("tool is required")
    payload = args.get("arguments") or {}
    if not isinstance(payload, dict):
        return ToolOutcome.failure("arguments must be a JSON object")
    session, err = _spawn(ctx, args)
    if err is not None:
        return err
    assert session is not None
    try:
        _handshake(session)
        result = session.request("tools/call", {"name": tool_name, "arguments": payload})
    except Exception as exc:  # noqa: BLE001 - a foreign process failed
        return _failure_from(session, exc)
    finally:
        session.close()
    blocks = result.get("content") or []
    texts: list[str] = []
    for block in blocks:
        if isinstance(block, dict) and block.get("type") == "text":
            texts.append(str(block.get("text") or ""))
        elif isinstance(block, dict):
            texts.append(f"[{block.get('type', 'unknown')} block]")
    body = "\n".join(texts).strip() or json.dumps(result, ensure_ascii=False)[:4_000]
    if result.get("isError"):
        return ToolOutcome.failure(_truncate(body), tool=tool_name)
    return ToolOutcome.success(
        _truncate(body), tool=tool_name, blocks=len(blocks)
    )


@tool(
    "mcp.list",
    "Start an MCP stdio server, handshake and list the tools it exposes.",
    {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "executable or workspace script"},
            "args": {"type": "array", "items": {"type": "string"}, "_required": False},
            "timeout_s": {"type": "number", "_required": False},
        },
        "required": ["command"],
    },
    side_effects="external",
    idempotent=False,
    permissions={"shell.exec"},
    domains={"general", "code-dev", "research", "web"},
    max_runtime_s=120.0,
)
async def mcp_list(args: dict, ctx: ToolContext) -> ToolOutcome:
    return await asyncio.to_thread(_list_sync, args, ctx)


@tool(
    "mcp.call",
    "Call one tool on an MCP stdio server and return its text content.",
    {
        "type": "object",
        "properties": {
            "command": {"type": "string"},
            "args": {"type": "array", "items": {"type": "string"}, "_required": False},
            "tool": {"type": "string", "description": "tool name on the server"},
            "arguments": {"type": "object", "_required": False},
            "timeout_s": {"type": "number", "_required": False},
        },
        "required": ["command", "tool"],
    },
    side_effects="external",
    idempotent=False,
    permissions={"shell.exec"},
    domains={"general", "code-dev", "research", "web"},
    max_runtime_s=120.0,
)
async def mcp_call(args: dict, ctx: ToolContext) -> ToolOutcome:
    return await asyncio.to_thread(_call_sync, args, ctx)
