"""Dry runs for risky actions: overlay first, commit only what is wanted.

``speculate.run`` executes a shell command (``shell.run`` semantics) or any
workspace-only tool inside a throwaway copy of the workspace and returns the
diff. ``speculate.apply`` adopts that diff -- and captures a flashback entry
first, so even the commit is rewindable.
"""

from __future__ import annotations

import asyncio

from ultra import flashback, guard, speculate
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _truncate

DOMAINS = {"general", "code-dev", "data-analysis", "web", "research"}
OBJ = {"type": "object", "properties": {}}


@tool(
    "speculate.run",
    "Run a command or workspace tool in a throwaway copy; return exit code, output and diff.",
    {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "shell command, like shell.run",
                        "_required": False},
            "tool": {"type": "string", "description": "a workspace-only tool to run",
                     "_required": False},
            "args": {"type": "object", "description": "arguments for that tool",
                     "_required": False},
            "timeout_s": {"type": "number", "_required": False},
        },
        "required": [],
    },
    side_effects="workspace",
    idempotent=False,
    permissions={"fs.write"},
    domains=DOMAINS,
    max_runtime_s=320.0,
)
async def speculate_run(args: dict, ctx: ToolContext) -> ToolOutcome:
    command = str(args.get("command") or "").strip()
    tool_name = str(args.get("tool") or "").strip()
    if not command and not tool_name:
        return ToolOutcome.failure("give `command` or `tool` to run")
    payload = args.get("args")
    if payload is not None and not isinstance(payload, dict):
        return ToolOutcome.failure("args must be an object")
    try:
        timeout = guard.arg_float(args, "timeout_s", 30.0, lo=1.0, hi=300.0)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    record, error = await speculate.run(
        ctx, command=command, tool=tool_name, args=payload, timeout=timeout)
    if record is None:
        return ToolOutcome.failure(error)
    changed = [row for row in record["files"] if row["state"] != "unchanged"]
    summary = (
        f"speculation {record['id']} "
        + ("timed out" if record["timed_out"] else f"exit {record['exit_code']}")
        + f": {len(changed)} file(s) differ"
    )
    if not record["ok"]:
        summary += " — " + _truncate(str(record.get("output") or "").strip(), 600)
    return ToolOutcome(
        ok=record["ok"],
        summary=summary,
        data={key: record.get(key) for key in
              ("id", "exit_code", "timed_out", "output", "files", "changed", "work")},
        status="ok" if record["ok"] else "error",
        error=None if record["ok"] else f"speculation exited {record['exit_code']}",
    )


@tool(
    "speculate.show",
    "Show a speculation's command, output and file diff, and whether it was applied.",
    {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
    idempotent=True,
    domains=DOMAINS,
)
async def speculate_show(args: dict, ctx: ToolContext) -> ToolOutcome:
    record = speculate.load(ctx, str(args.get("id") or ""))
    if record is None:
        return ToolOutcome.failure(f"no speculation {args.get('id')!r}; try speculate.list")
    return ToolOutcome.success(
        f"{record['id']} {record.get('status')} exit {record.get('exit_code')} "
        f"— {len(record.get('files') or [])} file(s) differ",
        **{key: record.get(key) for key in
           ("id", "status", "command", "tool", "args", "exit_code", "timed_out",
            "output", "files", "skipped", "applied")},
    )


@tool(
    "speculate.apply",
    "Adopt a speculation's diff into the real workspace (flashback captures it first).",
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
async def speculate_apply(args: dict, ctx: ToolContext) -> ToolOutcome:
    record = speculate.load(ctx, str(args.get("id") or ""))
    if record is None:
        return ToolOutcome.failure(f"no speculation {args.get('id')!r}; try speculate.list")
    if record.get("status") == "applied":
        return ToolOutcome.failure(f"{record['id']} was already applied")
    paths = args.get("paths")
    if paths is not None and (not isinstance(paths, list) or not paths):
        return ToolOutcome.failure("paths must be a non-empty array when given")
    wanted = [str(p) for p in paths] if paths else None

    targets = [str(row.get("path")) for row in record.get("files") or []
               if (wanted is None or str(row.get("path")) in wanted)]
    flashback_id = ""
    if targets:
        snap, _error = await asyncio.to_thread(
            flashback.capture, ctx, targets,
            session=str(getattr(ctx, "session", "") or ""),
            tool="speculate.apply", label=f"before applying {record['id']}",
        )
        flashback_id = str(snap.get("id")) if snap else ""

    report, error = await asyncio.to_thread(speculate.apply, ctx, record, wanted)
    if report is None:
        return ToolOutcome.failure(f"cannot apply {record['id']}: {error}")
    problems = report["problems"]
    summary = (f"applied {record['id']}: {len(report['kept'])} file(s) written, "
               f"{len(report['removed'])} removed")
    if problems:
        summary += f"; {len(problems)} problem(s): " + _truncate("; ".join(problems), 500)
        return ToolOutcome.failure(summary, id=record["id"], kept=report["kept"],
                                   removed=report["removed"], problems=problems,
                                   flashback=flashback_id)
    return ToolOutcome.success(
        summary + (" (rewindable as " + flashback_id + ")" if flashback_id else ""),
        id=record["id"], kept=report["kept"], removed=report["removed"], problems=[],
        flashback=flashback_id)


@tool(
    "speculate.discard",
    "Throw away a speculation's overlay; the real workspace was never touched.",
    {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
    side_effects="workspace",
    idempotent=False,
    permissions={"fs.write"},
    domains=DOMAINS,
)
async def speculate_discard(args: dict, ctx: ToolContext) -> ToolOutcome:
    record = speculate.load(ctx, str(args.get("id") or ""))
    if record is None:
        return ToolOutcome.failure(f"no speculation {args.get('id')!r}; try speculate.list")
    dropped = await asyncio.to_thread(speculate.discard, ctx, record)
    if not dropped:
        return ToolOutcome.failure(f"cannot discard {record['id']}")
    return ToolOutcome.success(f"discarded {record['id']}", id=record["id"])


@tool(
    "speculate.list",
    "List dry runs newest first with exit code, status and changed-file count.",
    {"type": "object", "properties": {"limit": {"type": "integer", "_required": False}}},
    idempotent=True,
    domains=DOMAINS,
)
async def speculate_list(args: dict, ctx: ToolContext) -> ToolOutcome:
    try:
        limit = guard.arg_int(args, "limit", 20, lo=1, hi=100)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    rows = speculate.listing(ctx, limit)
    if not rows:
        return ToolOutcome.success("no speculations recorded", speculations=[], count=0)
    rows.reverse()
    lines = [
        f"{row['id']} {row.get('status')} exit {row.get('exit_code')} "
        f"{len(row.get('files') or [])} file(s) — "
        f"{row.get('command') or row.get('tool') or '-'}"
        for row in rows
    ]
    return ToolOutcome.success("\n".join(lines), speculations=rows, count=len(rows))
