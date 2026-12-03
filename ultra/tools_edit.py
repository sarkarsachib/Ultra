"""Structured, line-addressed editor (the legacy str_replace_editor surface).

Every write snapshots the previous bytes under .ultra/backups so `files.undo`
can restore them. All paths go through the same workspace fence as files.*
"""

from __future__ import annotations

import asyncio
import hashlib
import re
import time
from pathlib import Path

from ultra import guard
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _contained, _truncate

_BACKUPS = Path(".ultra") / "backups"
_KEEP = 20


def _rel(ctx: ToolContext, path: Path) -> str:
    return str(path.relative_to(ctx.workspace.resolve()))


def _snapshot(ctx: ToolContext, path: Path) -> str:
    if not path.is_file():
        return ""
    root = ctx.workspace.resolve()
    key = _rel(ctx, path).replace("/", "__")
    data = path.read_bytes()
    tag = hashlib.sha256(data).hexdigest()[:12]
    folder = ctx.workspace / _BACKUPS
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{key}.{time.time_ns()}.{tag}.bak"
    target.write_bytes(data)
    for old in sorted(folder.glob(f"{key}.*.bak"))[:-_KEEP]:
        old.unlink(missing_ok=True)
    return str(target.relative_to(root))


def _snapshots(folder: Path, key: str) -> list[Path]:
    return sorted(folder.glob(f"{key}.*.bak")) if folder.is_dir() else []


@tool(
    "files.view",
    "View a file with line numbers, optionally only a 1-based line range.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "start": {"type": "integer", "_required": False},
            "end": {"type": "integer", "_required": False},
            "max_lines": {"type": "integer", "_required": False},
        },
        "required": ["path"],
    },
    permissions={"fs.read"},
    domains={"general", "code-dev", "data-analysis", "research"},
)
async def files_view(args: dict, ctx: ToolContext) -> ToolOutcome:
    path, err = _contained(ctx, args["path"])
    if err:
        return err
    assert path is not None
    if not path.is_file():
        return ToolOutcome.failure(f"not a file: {args['path']}")
    raw = await asyncio.to_thread(path.read_text, encoding="utf-8", errors="replace")
    lines = raw.splitlines()
    total = len(lines)
    start = guard.arg_int(args, "start", 1, lo=1)
    if start > total:
        return ToolOutcome.failure(f"start {start} is past the end ({total} lines)")
    cap = guard.arg_int(args, "max_lines", 400, lo=1, hi=4000)
    end = min(total, guard.arg_int(args, "end", start + cap - 1, lo=1))
    body = "\n".join(f"{n:>6}| {lines[n - 1]}" for n in range(start, end + 1))
    return ToolOutcome.success(
        f"{_rel(ctx, path)} lines {start}-{end} of {total}\n{_truncate(body)}",
        path=_rel(ctx, path),
        total_lines=total,
    )


@tool(
    "files.create",
    "Create a file; refuses to clobber an existing one unless overwrite is true.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "content": {"type": "string"},
            "overwrite": {"type": "boolean", "_required": False},
        },
        "required": ["path", "content"],
    },
    side_effects="workspace",
    idempotent=False,
    permissions={"fs.write"},
    domains={"general", "code-dev", "data-analysis", "research", "web", "planning"},
)
async def files_create(args: dict, ctx: ToolContext) -> ToolOutcome:
    path, err = _contained(ctx, args["path"])
    if err:
        return err
    assert path is not None
    if path.exists() and not args.get("overwrite"):
        return ToolOutcome.failure(
            f"refusing to overwrite existing {args['path']} (pass overwrite=true)"
        )
    backup = await asyncio.to_thread(_snapshot, ctx, path)
    data = str(args.get("content", "")).encode("utf-8")
    await asyncio.to_thread(guard.atomic_write, path, data)
    ref = ctx.log.put_artifact(data, "text/plain") if ctx.log else None
    return ToolOutcome(
        ok=True,
        summary=f"created {_rel(ctx, path)} ({len(data)} bytes)",
        data={"path": _rel(ctx, path), "bytes": len(data), "backup": backup},
        artifact=ref,
    )


@tool(
    "files.insert",
    "Insert text before a 1-based line number (0 or past the end appends).",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "line": {"type": "integer", "_required": False},
            "text": {"type": "string"},
        },
        "required": ["path", "text"],
    },
    side_effects="workspace",
    idempotent=False,
    permissions={"fs.write"},
    domains={"general", "code-dev"},
)
async def files_insert(args: dict, ctx: ToolContext) -> ToolOutcome:
    path, err = _contained(ctx, args["path"])
    if err:
        return err
    assert path is not None
    if not path.is_file():
        return ToolOutcome.failure(f"not a file: {args['path']}")
    text = await asyncio.to_thread(path.read_text, encoding="utf-8")
    lines = text.splitlines()
    new = str(args.get("text", "")).splitlines()
    at = guard.arg_int(args, "line", 0, lo=0)
    if at < 0:
        return ToolOutcome.failure("line must be >= 0")
    at = min(at, len(lines))
    await asyncio.to_thread(_snapshot, ctx, path)
    updated = "\n".join(lines[:at] + new + lines[at:]) + "\n"
    await asyncio.to_thread(guard.atomic_write_text, path, updated)
    ref = ctx.log.put_artifact(updated.encode("utf-8"), "text/plain") if ctx.log else None
    return ToolOutcome(
        ok=True,
        summary=f"inserted {len(new)} line(s) into {_rel(ctx, path)} at line {at + 1}",
        data={"path": _rel(ctx, path), "line": at + 1},
        artifact=ref,
    )


@tool(
    "files.replace_all",
    "Regex replace across one file with a capped substitution count.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "pattern": {"type": "string"},
            "replace": {"type": "string"},
            "limit": {"type": "integer", "_required": False},
            "ignore_case": {"type": "boolean", "_required": False},
        },
        "required": ["path", "pattern", "replace"],
    },
    side_effects="workspace",
    idempotent=False,
    permissions={"fs.write"},
    domains={"general", "code-dev"},
)
async def files_replace_all(args: dict, ctx: ToolContext) -> ToolOutcome:
    path, err = _contained(ctx, args["path"])
    if err:
        return err
    assert path is not None
    if not path.is_file():
        return ToolOutcome.failure(f"not a file: {args['path']}")
    flags = re.MULTILINE | (re.IGNORECASE if args.get("ignore_case") else 0)
    try:
        regex = re.compile(args["pattern"], flags)
    except re.error as exc:
        return ToolOutcome.failure(f"invalid regex: {exc}")
    text = await asyncio.to_thread(path.read_text, encoding="utf-8")
    limit = guard.arg_int(args, "limit", 200, lo=1, hi=5000)
    updated, count = regex.subn(args["replace"], text, count=limit)
    if not count:
        return ToolOutcome.failure("pattern matched nothing; read the file again")
    await asyncio.to_thread(_snapshot, ctx, path)
    await asyncio.to_thread(guard.atomic_write_text, path, updated)
    ref = ctx.log.put_artifact(updated.encode("utf-8"), "text/plain") if ctx.log else None
    return ToolOutcome(
        ok=True,
        summary=f"replaced {count} match(es) in {_rel(ctx, path)}",
        data={"path": _rel(ctx, path), "replacements": count},
        artifact=ref,
    )


@tool(
    "files.undo",
    "Restore the most recent snapshot the structured editor took of a file.",
    {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    },
    side_effects="workspace",
    idempotent=False,
    permissions={"fs.write"},
    domains={"general", "code-dev"},
)
async def files_undo(args: dict, ctx: ToolContext) -> ToolOutcome:
    path, err = _contained(ctx, args["path"])
    if err:
        return err
    assert path is not None
    key = _rel(ctx, path).replace("/", "__")
    folder = ctx.workspace / _BACKUPS
    backups = await asyncio.to_thread(_snapshots, folder, key)
    if not backups:
        return ToolOutcome.failure(f"no snapshot stored for {args['path']}")
    latest = backups[-1]
    data = await asyncio.to_thread(latest.read_bytes)
    await asyncio.to_thread(guard.atomic_write, path, data)
    await asyncio.to_thread(latest.unlink, missing_ok=True)
    return ToolOutcome(
        ok=True,
        summary=f"restored {_rel(ctx, path)} from {latest.name}",
        data={"path": _rel(ctx, path), "remaining_snapshots": len(backups) - 1},
    )
