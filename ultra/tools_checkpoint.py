"""Whole-task time travel: full-state checkpoints, and forks that race.

``flashback.*`` undoes one action. These tools handle a whole task: capture the
files, agent state, memory and conversation position, put them all back, or cut
a fork so two approaches can run independently and the winner kept.

A fork gets a private workspace under ``.ultra/checkpoints/forks/<id>/work`` and
a session whose event log is the parent's prefix. Run an attempt against the
fork workspace, ``fork.compare`` the candidates, then ``fork.keep`` the one that
won -- only its changed files are copied back.
"""

from __future__ import annotations

import asyncio

from ultra import checkpoint, flashback, guard
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _truncate

DOMAINS = {"general", "code-dev", "planning", "data-analysis", "research", "web"}
OBJ = {"type": "object", "properties": {}}


def _entry(ctx: ToolContext, ident: str) -> tuple[dict | None, ToolOutcome | None]:
    rows = checkpoint.load(ctx)["checkpoints"]
    if not rows:
        return None, ToolOutcome.failure("no checkpoints in this workspace; run checkpoint.create")
    entry = checkpoint.find(rows, ident) if ident else rows[-1]
    if entry is None:
        return None, ToolOutcome.failure(f"no checkpoint {ident!r}; try checkpoint.list")
    return entry, None


def _fork(ctx: ToolContext, ident: str) -> tuple[dict | None, ToolOutcome | None, dict | None]:
    data = checkpoint.load(ctx)
    record = checkpoint.find(data["forks"], ident)
    if record is None:
        return None, ToolOutcome.failure(f"no fork {ident!r}; try fork.list"), None
    entry = checkpoint.find(data["checkpoints"], str(record.get("checkpoint") or ""))
    if entry is None:
        return record, None, None
    return record, None, entry


@tool(
    "checkpoint.create",
    "Capture full task state: workspace files, agent state, memory and conversation step.",
    {
        "type": "object",
        "properties": {
            "label": {"type": "string", "_required": False},
            "note": {"type": "string", "_required": False},
            "step": {"type": "integer", "description": "capture as of this completed model step",
                     "_required": False},
            "paths": {"type": "array", "items": {"type": "string"},
                      "description": "capture only these files instead of the whole workspace",
                      "_required": False},
        },
        "required": [],
    },
    side_effects="workspace",
    idempotent=False,
    permissions={"fs.write"},
    domains=DOMAINS,
    max_runtime_s=300.0,
)
async def checkpoint_create(args: dict, ctx: ToolContext) -> ToolOutcome:
    paths = args.get("paths")
    if paths is not None and (not isinstance(paths, list) or not paths):
        return ToolOutcome.failure("paths must be a non-empty array when given")
    try:
        step = guard.arg_int(args, "step", 0, lo=0, hi=100_000) if args.get("step") is not None else None
        entry, error = await asyncio.to_thread(
            checkpoint.create,
            ctx,
            session=str(getattr(ctx, "session", "") or ""),
            label=str(args.get("label") or "").strip(),
            note=str(args.get("note") or "").strip(),
            step=step,
            paths=[str(p) for p in paths] if paths else None,
        )
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    if entry is None:
        return ToolOutcome.failure(f"nothing captured: {error}")
    summary = (
        f"checkpoint {entry['id']} at step {entry['step']}: "
        f"{len(entry['files'])} file(s), {len(entry['state'])} state record(s), "
        f"{len(entry['memory'])} memory row(s), {entry['bytes']} bytes"
    )
    if entry.get("skipped"):
        summary += f"; skipped {len(entry['skipped'])}"
    return ToolOutcome.success(
        summary,
        id=entry["id"],
        step=entry["step"],
        session=entry["session"],
        events_upto=entry["events_upto"],
        files=len(entry["files"]),
        state=len(entry["state"]),
        memory=len(entry["memory"]),
        skipped=entry.get("skipped") or [],
    )


@tool(
    "checkpoint.list",
    "List whole-task checkpoints newest first: id, step, label, files and state counts.",
    {"type": "object", "properties": {"limit": {"type": "integer", "_required": False}}},
    idempotent=True,
    domains=DOMAINS,
)
async def checkpoint_list(args: dict, ctx: ToolContext) -> ToolOutcome:
    try:
        limit = guard.arg_int(args, "limit", 20, lo=1, hi=checkpoint.MAX_CHECKPOINTS)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    rows = checkpoint.load(ctx)["checkpoints"][-limit:]
    if not rows:
        return ToolOutcome.success("no checkpoints recorded", checkpoints=[], count=0)
    rows = list(reversed(rows))
    lines = [
        f"{row['id']} step {row.get('step', 0)} {len(row.get('files') or [])} file(s) "
        f"{len(row.get('state') or [])} state — {row.get('label') or '-'}"
        for row in rows
    ]
    return ToolOutcome.success("\n".join(lines), checkpoints=rows, count=len(rows))


@tool(
    "checkpoint.show",
    "Show a checkpoint and which of its files differ from disk now.",
    {"type": "object", "properties": {"id": {"type": "string", "_required": False}}},
    idempotent=True,
    domains=DOMAINS,
)
async def checkpoint_show(args: dict, ctx: ToolContext) -> ToolOutcome:
    entry, bad = _entry(ctx, str(args.get("id") or ""))
    if bad:
        return bad
    rows = await asyncio.to_thread(checkpoint.diff, ctx, entry)
    changed = [row for row in rows if row.get("state") != "unchanged"]
    summary = (
        f"{entry['id']} step {entry.get('step', 0)}: {len(rows)} file(s), "
        f"{len(changed)} differ from disk"
    )
    return ToolOutcome.success(
        summary,
        entry={key: entry.get(key) for key in
               ("id", "at", "session", "step", "events_upto", "label", "note",
                "bytes", "full", "skipped")},
        files=rows,
        changed=len(changed),
        memory=len(entry.get("memory") or []),
        state=len(entry.get("state") or []),
    )


@tool(
    "checkpoint.restore",
    "Put a checkpoint's files, agent state and memory back; the event log is append-only.",
    {
        "type": "object",
        "properties": {
            "id": {"type": "string", "_required": False},
            "files": {"type": "boolean", "_required": False},
            "state": {"type": "boolean", "_required": False},
            "memory": {"type": "boolean", "_required": False},
        },
        "required": [],
    },
    side_effects="destructive",
    idempotent=False,
    permissions={"fs.write"},
    domains=DOMAINS,
    max_runtime_s=300.0,
)
async def checkpoint_restore(args: dict, ctx: ToolContext) -> ToolOutcome:
    entry, bad = _entry(ctx, str(args.get("id") or ""))
    if bad:
        return bad
    files = bool(args.get("files", True))
    state = bool(args.get("state", True))
    memory = bool(args.get("memory", True))

    flashback_id = ""
    if files:
        rows = await asyncio.to_thread(checkpoint.diff, ctx, entry)
        targets = [row["path"] for row in rows
                   if row.get("state") in {"changed", "created", "missing"}]
        if targets:
            snap, _error = await asyncio.to_thread(
                flashback.capture, ctx, targets,
                session=str(getattr(ctx, "session", "") or ""),
                tool="checkpoint.restore", label=f"before restoring {entry['id']}",
            )
            flashback_id = str(snap.get("id")) if snap else ""

    try:
        report = await asyncio.to_thread(
            checkpoint.restore, ctx, entry, files=files, state=state, memory=memory)
    except (OSError, ValueError) as exc:
        return ToolOutcome.failure(f"cannot restore {entry['id']}: {exc}")
    restored = report["restored"]
    removed = report["removed"]
    problems = report["problems"]
    summary = (
        f"restored {len(restored)} file(s), removed {len(removed)} created later, "
        f"{report['memory']} memory row(s), {report['state']} state record(s) "
        f"from {entry['id']}"
    )
    if problems:
        summary += f"; {len(problems)} problem(s): " + _truncate("; ".join(problems), 500)
        return ToolOutcome.failure(
            summary, id=entry["id"], restored=restored, removed=removed,
            problems=problems, memory=report["memory"], flashback=flashback_id)
    return ToolOutcome.success(
        summary + (" (rewindable as " + flashback_id + ")" if flashback_id else ""),
        id=entry["id"], restored=restored, removed=removed, problems=[],
        memory=report["memory"], flashback=flashback_id)


@tool(
    "checkpoint.prune",
    "Delete checkpoints older than the newest N, freeing their blobs.",
    {"type": "object", "properties": {"keep": {"type": "integer", "_required": False}}},
    side_effects="workspace",
    idempotent=False,
    permissions={"fs.write"},
    domains=DOMAINS,
)
async def checkpoint_prune(args: dict, ctx: ToolContext) -> ToolOutcome:
    try:
        keep = guard.arg_int(args, "keep", 20, lo=0, hi=checkpoint.MAX_CHECKPOINTS)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    dropped = await asyncio.to_thread(checkpoint.prune, ctx, keep)
    remain = len(checkpoint.load(ctx)["checkpoints"])
    if not dropped:
        return ToolOutcome.success(f"{remain} checkpoint(s), nothing to prune",
                                   pruned=0, kept=remain)
    return ToolOutcome.success(
        f"pruned {dropped} checkpoint(s), {remain} remain", pruned=dropped, kept=remain)


@tool(
    "fork.create",
    "Fork from a checkpoint or a completed step: private workspace plus a branched session.",
    {
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "checkpoint id; default: capture state now",
                   "_required": False},
            "step": {"type": "integer", "description": "fork from this completed model step",
                     "_required": False},
            "label": {"type": "string", "_required": False},
            "paths": {"type": "array", "items": {"type": "string"},
                      "description": "only fork these files", "_required": False},
        },
        "required": [],
    },
    side_effects="workspace",
    idempotent=False,
    permissions={"fs.write"},
    domains=DOMAINS,
    max_runtime_s=300.0,
)
async def fork_create(args: dict, ctx: ToolContext) -> ToolOutcome:
    paths = args.get("paths")
    if paths is not None and (not isinstance(paths, list) or not paths):
        return ToolOutcome.failure("paths must be a non-empty array when given")
    ident = str(args.get("id") or "").strip()
    if ident:
        entry, bad = _entry(ctx, ident)
        if bad:
            return bad
    else:
        try:
            step = (guard.arg_int(args, "step", 0, lo=0, hi=100_000)
                    if args.get("step") is not None else None)
            entry, error = await asyncio.to_thread(
                checkpoint.create, ctx,
                session=str(getattr(ctx, "session", "") or ""),
                label=str(args.get("label") or "fork base"),
                step=step,
                paths=[str(p) for p in paths] if paths else None,
            )
        except ValueError as exc:
            return ToolOutcome.failure(str(exc))
        if entry is None:
            return ToolOutcome.failure(f"nothing to fork: {error}")
    record, error = await asyncio.to_thread(
        checkpoint.fork, ctx, entry, label=str(args.get("label") or ""))
    if record is None:
        return ToolOutcome.failure(f"cannot fork: {error}")
    summary = (
        f"fork {record['id']} at step {record['step']} from {entry['id']}: "
        f"{record['files']} file(s) in {record['work']}"
    )
    if record.get("session"):
        summary += f", session {record['session']} carries {record['events']} event(s)"
    return ToolOutcome.success(summary, **record)


@tool(
    "fork.list",
    "List forks newest first with their session, step and workspace path.",
    {"type": "object", "properties": {"limit": {"type": "integer", "_required": False}}},
    idempotent=True,
    domains=DOMAINS,
)
async def fork_list(args: dict, ctx: ToolContext) -> ToolOutcome:
    try:
        limit = guard.arg_int(args, "limit", 20, lo=1, hi=200)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    rows = checkpoint.load(ctx)["forks"][-limit:]
    if not rows:
        return ToolOutcome.success("no forks recorded", forks=[], count=0)
    rows = list(reversed(rows))
    lines = [
        f"{row['id']} step {row.get('step', 0)} {row.get('label') or '-'} "
        f"— session {row.get('session') or '-'} work {row.get('work')}"
        for row in rows
    ]
    return ToolOutcome.success("\n".join(lines), forks=rows, count=len(rows))


@tool(
    "fork.compare",
    "Diff a fork's workspace against its base checkpoint: added, changed and removed files.",
    {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
    idempotent=True,
    domains=DOMAINS,
)
async def fork_compare(args: dict, ctx: ToolContext) -> ToolOutcome:
    record, bad, entry = _fork(ctx, str(args.get("id") or ""))
    if bad:
        return bad
    if record is None or entry is None:
        return ToolOutcome.failure(
            "the fork's base checkpoint is gone; keep or drop it without a diff")
    report = await asyncio.to_thread(checkpoint.compare, ctx, record, entry)
    if report.get("error"):
        return ToolOutcome.failure(str(report["error"]), fork=report["fork"])
    summary = (
        f"{report['fork']}: {report['changed']} of {len(report['files'])} file(s) "
        f"differ from {entry['id']}"
    )
    return ToolOutcome.success(summary, **report)


@tool(
    "fork.keep",
    "Adopt a fork's changed files into the real workspace (rewindable via flashback).",
    {
        "type": "object",
        "properties": {
            "id": {"type": "string"},
            "paths": {"type": "array", "items": {"type": "string"},
                      "description": "adopt only these files", "_required": False},
        },
        "required": ["id"],
    },
    side_effects="destructive",
    idempotent=False,
    permissions={"fs.write"},
    domains=DOMAINS,
    max_runtime_s=300.0,
)
async def fork_keep(args: dict, ctx: ToolContext) -> ToolOutcome:
    record, bad, entry = _fork(ctx, str(args.get("id") or ""))
    if bad:
        return bad
    if record is None or entry is None:
        return ToolOutcome.failure("the fork's base checkpoint is gone")
    paths = args.get("paths")
    if paths is not None and (not isinstance(paths, list) or not paths):
        return ToolOutcome.failure("paths must be a non-empty array when given")
    wanted = [str(p) for p in paths] if paths else None

    report = await asyncio.to_thread(checkpoint.compare, ctx, record, entry)
    targets = [row["path"] for row in report.get("files") or []
               if row.get("state") in {"changed", "added", "removed"}
               and (wanted is None or row["path"] in wanted)]
    flashback_id = ""
    if targets:
        snap, _error = await asyncio.to_thread(
            flashback.capture, ctx, targets,
            session=str(getattr(ctx, "session", "") or ""),
            tool="fork.keep", label=f"before keeping fork {record['id']}",
        )
        flashback_id = str(snap.get("id")) if snap else ""

    adopted, error = await asyncio.to_thread(
        checkpoint.keep, ctx, record, entry, wanted)
    if adopted is None:
        return ToolOutcome.failure(f"cannot keep {record['id']}: {error}")
    kept = adopted["kept"]
    removed = adopted["removed"]
    problems = adopted["problems"]
    summary = (
        f"kept {len(kept)} file(s) from {record['id']}, removed {len(removed)} "
        f"that the fork deleted"
    )
    if problems:
        summary += f"; {len(problems)} problem(s): " + _truncate("; ".join(problems), 500)
        return ToolOutcome.failure(
            summary, id=record["id"], kept=kept, removed=removed,
            problems=problems, flashback=flashback_id)
    return ToolOutcome.success(
        summary + (" (rewindable as " + flashback_id + ")" if flashback_id else ""),
        id=record["id"], kept=kept, removed=removed, problems=[],
        flashback=flashback_id)


@tool(
    "fork.drop",
    "Delete a fork's workspace and record; the base checkpoint is untouched.",
    {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
    side_effects="destructive",
    idempotent=False,
    permissions={"fs.write"},
    domains=DOMAINS,
)
async def fork_drop(args: dict, ctx: ToolContext) -> ToolOutcome:
    record, bad, _entry_row = _fork(ctx, str(args.get("id") or ""))
    if bad:
        return bad
    dropped = await asyncio.to_thread(checkpoint.drop, ctx, record)
    if not dropped:
        return ToolOutcome.failure(f"cannot drop {record['id']}")
    return ToolOutcome.success(f"dropped fork {record['id']}", id=record["id"])
