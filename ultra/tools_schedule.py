"""Scheduling: tool calls that become due on a clock, run by an explicit tick.

There is no daemon. A job stores its next due time; ``schedule.tick`` runs what
is due, records the result and advances the clock. That keeps scheduling
inspectable, replayable and safe to run from a monitor loop or a shell cron.
"""

from __future__ import annotations

import json
import time

from ultra import guard
from ultra.ports import ToolContext, ToolOutcome, all_tools, handler_of, tool, validate_args
from ultra.tools import _state, _truncate

OBJ = {"type": "object", "properties": {}}
STATE = ".ultra/schedule.json"
MAX_JOBS = 64


def _path(ctx: ToolContext):
    path, _bad = _state(ctx, STATE)
    return path


def _load(ctx: ToolContext) -> tuple[list[dict], ToolOutcome | None]:
    path = _path(ctx)
    if not path.exists():
        return [], None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [], ToolOutcome.failure(f"cannot read {STATE}: {_truncate(str(exc), 200)}")
    if not isinstance(data, list):
        return [], ToolOutcome.failure(f"{STATE} is not a list of jobs")
    return [row for row in data if isinstance(row, dict)], None


def _save(ctx: ToolContext, rows: list[dict]) -> None:
    path = _path(ctx)
    path.parent.mkdir(parents=True, exist_ok=True)
    guard.atomic_write_text(path, json.dumps(rows, indent=2))


def _daily(at: str) -> float:
    hour, minute = (int(part) for part in at.split(":", 1))
    if not (0 <= hour < 24 and 0 <= minute < 60):
        raise ValueError("time must be HH:MM")
    now = time.localtime()
    stamp = time.mktime((now.tm_year, now.tm_mon, now.tm_mday, hour, minute,
                         0, 0, 0, -1))
    return stamp if stamp > time.time() else stamp + 86400


@tool("schedule.add", "Schedule a registered tool call every N seconds or daily at HH:MM.",
      {"type": "object", "properties": {
          "tool": {"type": "string"}, "args": {"type": "object"},
          "every_s": {"type": "integer"}, "at": {"type": "string"},
          "name": {"type": "string"}},
       "required": ["tool"]},
      side_effects="workspace", idempotent=False, permissions=("fs.write",))
async def schedule_add(args: dict, ctx: ToolContext) -> ToolOutcome:
    name = str(args.get("tool") or "").strip()
    spec = all_tools().get(name)
    if spec is None:
        return ToolOutcome.failure(f"unknown tool {name!r}; try `python -m ultra tools`")
    if spec.side_effects == "destructive":
        return ToolOutcome.failure(f"{name} is destructive; scheduling it unattended is refused")
    payload = args.get("args") or {}
    if not isinstance(payload, dict):
        return ToolOutcome.failure("args must be an object")
    errors = validate_args(spec, payload)
    if errors:
        return ToolOutcome.failure("bad tool arguments: " + "; ".join(errors))
    every = args.get("every_s")
    at = str(args.get("at") or "").strip()
    if every is None and not at:
        return ToolOutcome.failure("give every_s (seconds) or at (HH:MM)")
    if every is not None:
        try:
            every = int(every)
        except (TypeError, ValueError):
            return ToolOutcome.failure("every_s must be an integer")
        if every < 1:
            return ToolOutcome.failure("every_s must be at least 1")
        due = time.time() + every
    else:
        try:
            due = _daily(at)
        except ValueError as exc:
            return ToolOutcome.failure(f"cannot schedule at {at!r}: {exc}")
        every = None
    rows, bad = _load(ctx)
    if bad:
        return bad
    if len(rows) >= MAX_JOBS:
        return ToolOutcome.failure(f"schedule is full ({MAX_JOBS} jobs)")
    ident = str(args.get("name") or f"job-{int(time.time() * 1000)}")
    rows = [row for row in rows if row.get("id") != ident]
    rows.append({"id": ident, "tool": name, "args": payload,
                 "every_s": every, "at": at or None, "next_run": due,
                 "last_run": None, "runs": 0})
    _save(ctx, rows)
    return ToolOutcome.success(
        f"scheduled {ident} for {name} in {max(0.0, due - time.time()):.1f}s",
        id=ident, tool=name, next_run=due, jobs=len(rows))


@tool("schedule.list", "List scheduled jobs and when each is next due.", OBJ)
async def schedule_list(args: dict, ctx: ToolContext) -> ToolOutcome:
    rows, bad = _load(ctx)
    if bad:
        return bad
    if not rows:
        return ToolOutcome.failure("nothing is scheduled in this workspace")
    now = time.time()
    for row in rows:
        row["due_in_s"] = round(float(row.get("next_run") or 0) - now, 1)
    return ToolOutcome.success(f"{len(rows)} scheduled jobs", count=len(rows), jobs=rows)


@tool("schedule.cancel", "Cancel a scheduled job by id.",
      {"type": "object", "properties": {"id": {"type": "string"}},
       "required": ["id"]},
      side_effects="workspace", idempotent=False, permissions=("fs.write",))
async def schedule_cancel(args: dict, ctx: ToolContext) -> ToolOutcome:
    ident = str(args.get("id") or "").strip()
    rows, bad = _load(ctx)
    if bad:
        return bad
    keep = [row for row in rows if row.get("id") != ident]
    if len(keep) == len(rows):
        return ToolOutcome.failure(f"no scheduled job with id {ident!r}")
    _save(ctx, keep)
    return ToolOutcome.success(f"cancelled {ident}", remaining=len(keep))


@tool("schedule.tick", "Run every scheduled job that is due and advance its clock.",
      {"type": "object", "properties": {"now": {"type": "number"}}})
async def schedule_tick(args: dict, ctx: ToolContext) -> ToolOutcome:
    rows, bad = _load(ctx)
    if bad:
        return bad
    now = guard.arg_float(args, "now", time.time())
    ran = []
    due = [row for row in rows if float(row.get("next_run") or 0) <= now]
    for row in due:
        name = str(row.get("tool") or "")
        out = None
        try:
            out = await handler_of(name)(dict(row.get("args") or {}), ctx)
            ok, summary = out.ok, out.summary
        except Exception as exc:  # noqa: BLE001 - a job reports, never crashes
            ok, summary = False, f"{type(exc).__name__}: {exc}"
        row["last_run"] = now
        row["runs"] = int(row.get("runs") or 0) + 1
        row["last_ok"] = ok
        row["last_summary"] = _truncate(summary, 200)
        if row.get("every_s"):
            row["next_run"] = now + int(row["every_s"])
        elif row.get("at"):
            row["next_run"] = _daily(str(row["at"]))
        else:
            row["next_run"] = now + 3600
        ran.append({"id": row.get("id"), "tool": name, "ok": ok, "summary": summary})
    if due:
        _save(ctx, rows)
    if not ran:
        next_due = min((float(row.get("next_run") or 0) for row in rows), default=0.0)
        return ToolOutcome.success(
            "no jobs due", ran=0, jobs=len(rows),
            next_due_in_s=round(next_due - now, 1) if next_due else None)
    good = sum(1 for row in ran if row["ok"])
    return ToolOutcome.success(f"{good}/{len(ran)} scheduled jobs ran",
                               ran=len(ran), ok=good, jobs=len(rows), results=ran)
