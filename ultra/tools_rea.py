"""Reverse Engineer Anything: take a target apart, from behaviour to binary.

``rea`` (``morluto/rea``) is an agent-driven reverse engineering workspace: point
it at an application, a protocol, a binary or a device and it drives the
discovery -- traffic, entry points, symbols, files it reads and writes -- into a
report a person can follow.

This toolset is the repo-side handle on it: check what is installed, start a
session against a target, list sessions, read a session's report, and export it
into the workspace. REA does the analysis; these tools never pretend to have
analysed anything themselves.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import time
import uuid
from pathlib import Path

from ultra import external, flashback, guard, runtime
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _truncate

AREA = "rea"
DOMAINS = {"code-dev", "general", "research", "data-analysis"}
OBJ = {"type": "object", "properties": {}}
INSTALL = "git clone https://github.com/morluto/rea && npm install && npm run build"
MODES = {"auto", "app", "network", "binary", "protocol"}


def _binary() -> str | None:
    return external.which("rea", "REA_BIN")


def _store(ctx: ToolContext) -> Path:
    path = ctx.workspace.resolve() / ".ultra" / AREA
    path.mkdir(parents=True, exist_ok=True)
    return path


def _sessions(ctx: ToolContext) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(_store(ctx).glob("*.json")):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _node() -> str | None:
    return shutil.which("node")


def _free_id(ctx: ToolContext) -> str:
    """An id no session file already holds: same-millisecond calls must not merge."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for _ in range(5):
        ident = f"rea-{stamp}-{uuid.uuid4().hex[:6]}"
        if not (_store(ctx) / f"{ident}.json").exists():
            return ident
    return f"rea-{stamp}-{uuid.uuid4().hex}"


def _write(ctx: ToolContext, ident: str, record: dict) -> Path:
    """Persist a session record atomically so a crash cannot corrupt the store."""
    path = _store(ctx) / f"{ident}.json"
    guard.atomic_write_text(path, json.dumps(record, indent=2))
    return path


@tool(
    "rea.status",
    "Report whether Reverse Engineer Anything (rea) is installed and list its sessions here.",
    OBJ,
    idempotent=True,
    domains=DOMAINS,
)
async def rea_status(args: dict, ctx: ToolContext) -> ToolOutcome:
    binary = _binary()
    sessions = _sessions(ctx)
    data = {"installed": bool(binary), "binary": binary, "node": _node(), "sessions": sessions}
    if binary is None:
        return ToolOutcome.failure(f"rea is not installed; {INSTALL}", **data)
    code, out = await external.run([binary, "--version"], timeout=30, cwd=ctx.workspace)
    version = _truncate(out.strip(), 200) if code == 0 else "unknown"
    return ToolOutcome.success(
        f"rea {version}; {len(sessions)} session(s) recorded", version=version, **data)


@tool(
    "rea.analyze",
    "Start a reverse-engineering session against a target: an app, a URL, a protocol or a binary.",
    {
        "type": "object",
        "properties": {
            "target": {"type": "string", "description": "path, URL, package name or device"},
            "goal": {"type": "string", "description": "what to find out", "_required": False},
            "mode": {"type": "string", "enum": ["auto", "app", "network", "binary", "protocol"], "_required": False},
            "name": {"type": "string", "_required": False},
            "timeout_s": {"type": "number", "_required": False},
        },
        "required": ["target"],
    },
    side_effects="external",
    idempotent=False,
    permissions=("shell.exec", "net.out"),
    domains=DOMAINS,
    max_runtime_s=1800.0,
)
async def rea_analyze(args: dict, ctx: ToolContext) -> ToolOutcome:
    target = str(args.get("target") or "").strip()
    if not target:
        return ToolOutcome.failure("target is required")
    if target.startswith("-"):
        return ToolOutcome.failure(f"invalid target {target!r}: it would be read as a flag")
    goal = str(args.get("goal") or "")
    mode = str(args.get("mode") or "auto").strip()
    if mode not in MODES:
        return ToolOutcome.failure(f"invalid mode {mode!r}: use one of {', '.join(sorted(MODES))}")
    try:
        timeout = guard.arg_float(args, "timeout_s", 600, lo=30, hi=1800)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    try:
        ident = (guard.safe_ident(str(args["name"]), what="session name")
                 if args.get("name") else _free_id(ctx))
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    binary = _binary()
    if binary is None:
        return ToolOutcome.failure(f"rea is not installed; {INSTALL}", installed=False)
    argv = [binary, "analyze", target]
    if goal:
        argv += ["--goal", goal]
    if mode != "auto":
        argv += ["--mode", mode]
    started = time.time()
    code, out = await external.run(argv, timeout=timeout, cwd=ctx.workspace)
    duration = round(time.time() - started, 1)
    report = _truncate(out.strip(), 20000)
    record = {
        "id": ident,
        "target": target,
        "goal": goal,
        "mode": mode,
        "started": started,
        "duration_s": duration,
        "exit_code": code,
        "ok": code == 0,
        "report": report,
    }
    await asyncio.to_thread(_write, ctx, ident, record)
    if code != 0:
        return ToolOutcome.failure(
            f"rea session {ident} exited {code}: {_truncate(report, 1500)}",
            id=ident, duration_s=duration, exit_code=code)
    return ToolOutcome.success(
        f"rea session {ident} finished for {target} in {duration}s",
        id=ident, duration_s=duration, report=report)


@tool(
    "rea.sessions",
    "List reverse-engineering sessions recorded in this workspace.",
    OBJ,
    idempotent=True,
    domains=DOMAINS,
)
async def rea_sessions(args: dict, ctx: ToolContext) -> ToolOutcome:
    rows = _sessions(ctx)
    if not rows:
        return ToolOutcome.success("no reverse-engineering sessions yet", sessions=[], count=0)
    text = "\n".join(
        f"{row.get('id')} {'ok' if row.get('ok') else 'failed'} "
        f"{row.get('duration_s')}s {row.get('mode')} — {str(row.get('target'))[:80]}"
        for row in rows
    )
    return ToolOutcome.success(text, sessions=rows, count=len(rows))


@tool(
    "rea.report",
    "Read one session's report, optionally exporting it to a file in the workspace.",
    {
        "type": "object",
        "properties": {
            "id": {"type": "string"},
            "path": {"type": "string", "description": "write the report here", "_required": False},
        },
        "required": ["id"],
    },
    side_effects="workspace",
    idempotent=True,
    permissions=("fs.write",),
    domains=DOMAINS,
)
async def rea_report(args: dict, ctx: ToolContext) -> ToolOutcome:
    try:
        ident = guard.safe_ident(str(args.get("id") or ""), what="session id")
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    record = next((row for row in _sessions(ctx) if row.get("id") == ident), None)
    if record is None:
        return ToolOutcome.failure(f"no rea session {ident!r}; try rea.sessions")
    report = str(record.get("report") or "")
    target = str(args.get("path") or "").strip()
    if not target:
        return ToolOutcome.success(report or "(empty report)", id=ident, target=record.get("target"))
    try:
        # Not allow_internal: exporting a report into .ultra/ could overwrite a
        # session record or the flashback index with attacker-controlled text.
        path = guard.contained(ctx.workspace, target)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    undo, _error = await asyncio.to_thread(
        flashback.capture, ctx, [target],
        session=str(getattr(ctx, "session", "") or ""),
        tool="rea.report", label="before rea.report export",
        extra={"auto": True},
    )
    try:
        guard.atomic_write_text(path, report)
    except OSError as exc:
        return ToolOutcome.failure(f"cannot write {target}: {exc}")
    return ToolOutcome.success(
        f"wrote {len(report)} chars to {guard.relative(ctx.workspace, path)}",
        id=ident, path=guard.relative(ctx.workspace, path),
        undo_id=str(undo.get("id")) if undo else "")


@tool(
    "rea.serve",
    "Run rea's workspace server in the background so a browser can drive a session.",
    {"type": "object", "properties": {
        "port": {"type": "integer", "_required": False},
        "target": {"type": "string", "_required": False}}},
    side_effects="external",
    idempotent=False,
    permissions=("shell.exec", "net.out"),
    domains=DOMAINS,
)
async def rea_serve(args: dict, ctx: ToolContext) -> ToolOutcome:
    try:
        port = guard.arg_int(args, "port", 4319, lo=1024, hi=65535)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    target = str(args.get("target") or "").strip()
    if target.startswith("-"):
        return ToolOutcome.failure(f"invalid target {target!r}")
    binary = _binary()
    if binary is None:
        return ToolOutcome.failure(f"rea is not installed; {INSTALL}", installed=False)
    ident = f"rea-serve-{port}"
    argv = [binary, "serve", "--port", str(port)]
    if target:
        argv += ["--target", target]
    out = runtime.start(ctx, AREA, ident, argv, name="rea", cwd=str(ctx.workspace))
    if not out.ok:
        return out
    return ToolOutcome.success(
        f"rea workspace server on http://127.0.0.1:{port}",
        port=port, url=f"http://127.0.0.1:{port}", **out.data)


@tool(
    "rea.stop",
    "Stop the rea workspace server that rea.serve started.",
    {"type": "object", "properties": {"port": {"type": "integer", "_required": False}},
     "required": []},
    side_effects="external",
    idempotent=False,
    permissions=("shell.exec",),
    domains=DOMAINS,
)
async def rea_stop(args: dict, ctx: ToolContext) -> ToolOutcome:
    try:
        port = guard.arg_int(args, "port", 4319, lo=1024, hi=65535)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    out = runtime.stop(ctx, AREA, f"rea-serve-{port}")
    if out.ok:
        out.summary = f"rea workspace server on port {port} stopped"
    return out
