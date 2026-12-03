"""24/7 Autopilot: a standing goal that runs on a clock, reconciled by a tick.

An autopilot is not a daemon. It is a persisted record -- a goal, a cadence, a
budget and the last result of every cycle -- kept under ``.ultra/autopilot``.
``autopilot.tick`` runs the cycles that are due and moves each clock forward,
so the loop is inspectable, replayable and safe to drive from a shell cron, a
supervisor or an operator watching the log.

Each cycle hands the goal to a child agent with a smaller budget, so one long
run cannot spend the whole session. Failures are recorded, not raised: a cycle
that breaks is data for the next one.
"""

from __future__ import annotations

import json
import time

from ultra import guard, runtime
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _truncate

AREA = "autopilot"
DOMAINS = {"general", "code-dev", "data-analysis", "research", "web", "planning"}
OBJ = {"type": "object", "properties": {}}
MAX_LOOPS = 8
MIN_INTERVAL = 30


def _path(ctx: ToolContext):
    return runtime.folder(ctx, AREA)


def _load(ctx: ToolContext, ident: str) -> tuple[dict | None, ToolOutcome | None]:
    path = _path(ctx) / f"{ident}.json"
    if not path.is_file():
        return None, ToolOutcome.failure(f"unknown autopilot {ident!r}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, ToolOutcome.failure(f"corrupt autopilot record {ident}: {exc}")
    if not isinstance(data, dict):
        return None, ToolOutcome.failure(f"autopilot record {ident} is not an object")
    return data, None


def _save(ctx: ToolContext, record: dict) -> None:
    path = _path(ctx) / f"{record['id']}.json"
    guard.atomic_write_text(path, json.dumps(record, indent=2, default=str))


def _all(ctx: ToolContext) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(_path(ctx).glob("*.json")):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _view(record: dict, now: float | None = None) -> dict:
    now = time.time() if now is None else now
    view = dict(record)
    view["due_in_s"] = round(float(record.get("next_run") or 0) - now, 1)
    view["running"] = bool(record.get("active"))
    return view


@tool(
    "autopilot.start",
    "Register a standing goal that runs every interval_s seconds: 24/7 Autopilot.",
    {
        "type": "object",
        "properties": {
            "goal": {"type": "string", "description": "what every cycle should achieve"},
            "name": {"type": "string", "_required": False},
            "interval_s": {"type": "integer", "description": "seconds between cycles (min 30)", "_required": False},
            "domain": {"type": "string", "_required": False},
            "toolsets": {"type": "array", "items": {"type": "string"}, "_required": False},
            "max_steps": {"type": "integer", "_required": False},
            "start_now": {"type": "boolean", "description": "first cycle is due immediately", "_required": False},
        },
        "required": ["goal"],
    },
    side_effects="workspace",
    idempotent=False,
    permissions=("agent.spawn", "fs.write"),
    domains=DOMAINS,
)
async def autopilot_start(args: dict, ctx: ToolContext) -> ToolOutcome:
    goal = str(args.get("goal") or "").strip()
    if not goal:
        return ToolOutcome.failure("goal is required: an autopilot needs a standing objective")
    rows = _all(ctx)
    if len(rows) >= MAX_LOOPS:
        return ToolOutcome.failure(f"autopilot is full ({MAX_LOOPS} loops); stop one first")
    interval = guard.arg_int(args, "interval_s", 900)
    if interval < MIN_INTERVAL:
        return ToolOutcome.failure(f"interval_s must be at least {MIN_INTERVAL} to avoid a hot loop")
    max_steps = guard.arg_int(args, "max_steps", 12, lo=2, hi=30)
    ident = str(args.get("name") or f"auto-{int(time.time() * 1000)}").strip()
    if not ident or ident in {".", ".."} or "/" in ident:
        return ToolOutcome.failure("name must be a plain identifier")
    toolsets = args.get("toolsets") or None
    if toolsets is not None and not isinstance(toolsets, list):
        return ToolOutcome.failure("toolsets must be an array of toolset names")
    now = time.time()
    record = {
        "id": ident,
        "goal": goal,
        "interval_s": interval,
        "domain": str(args.get("domain") or ""),
        "toolsets": toolsets,
        "max_steps": max_steps,
        "active": True,
        "created": now,
        "next_run": now if args.get("start_now") else now + interval,
        "cycles": 0,
        "failed": 0,
        "last_run": None,
        "last_ok": None,
        "last_summary": "",
        "history": [],
    }
    _save(ctx, record)
    due = max(0.0, record["next_run"] - now)
    return ToolOutcome.success(
        f"autopilot {ident} armed for {goal[:80]} every {interval}s (first cycle in {due:.0f}s)",
        id=ident,
        interval_s=interval,
        next_run=record["next_run"],
        loops=len(rows) + 1,
    )


@tool(
    "autopilot.status",
    "List standing autopilot loops with cycle counts, failures and the next due cycle.",
    {"type": "object", "properties": {"id": {"type": "string", "_required": False}}},
    idempotent=True,
    domains=DOMAINS,
)
async def autopilot_status(args: dict, ctx: ToolContext) -> ToolOutcome:
    ident = str(args.get("id") or "").strip()
    if ident:
        record, bad = _load(ctx, ident)
        if bad:
            return bad
        view = _view(record)
        return ToolOutcome.success(
            f"autopilot {ident}: {record.get('cycles')} cycles, "
            f"{record.get('failed')} failed, next in {view['due_in_s']}s",
            loop=view,
        )
    rows = [_view(row) for row in _all(ctx)]
    if not rows:
        return ToolOutcome.success("no autopilot loops registered", loops=[], count=0)
    live = [row for row in rows if row.get("active")]
    text = "\n".join(
        f"{row['id']} {'active' if row.get('active') else 'stopped'}: "
        f"{row.get('cycles', 0)} cycles, {row.get('failed', 0)} failed, "
        f"next in {row['due_in_s']}s — {str(row.get('goal'))[:70]}"
        for row in rows
    )
    return ToolOutcome.success(text, loops=rows, count=len(rows), active=len(live))


@tool(
    "autopilot.tick",
    "Run every autopilot cycle that is due, record each result and advance its clock.",
    {"type": "object", "properties": {"id": {"type": "string", "_required": False},
                                     "now": {"type": "number", "_required": False}}},
    side_effects="destructive",
    idempotent=False,
    permissions=("agent.spawn", "fs.write"),
    domains=DOMAINS,
    max_runtime_s=1800.0,
)
async def autopilot_tick(args: dict, ctx: ToolContext) -> ToolOutcome:
    ident = str(args.get("id") or "").strip()
    now = guard.arg_float(args, "now", time.time())
    rows = _all(ctx)
    if ident:
        rows = [row for row in rows if row.get("id") == ident]
        if not rows:
            return ToolOutcome.failure(f"unknown autopilot {ident!r}")
    due = [row for row in rows if row.get("active") and float(row.get("next_run") or 0) <= now]
    if not due:
        nxt = min((float(row.get("next_run") or 0) for row in rows if row.get("active")), default=0.0)
        return ToolOutcome.success(
            "no autopilot cycle due",
            ran=0,
            loops=len(rows),
            next_due_in_s=round(nxt - now, 1) if nxt else None,
        )
    agent = getattr(ctx, "agent", None)
    if agent is None or not hasattr(agent, "spawn_subagent"):
        return ToolOutcome.failure(
            "no agent available to run autopilot cycles; call it from a run, not the CLI"
        )

    results = []
    for record in due:
        goal = str(record.get("goal") or "").strip()
        prompt = goal
        if record.get("last_summary"):
            prompt = (
                f"{goal}\n\nPrevious cycle result ({record.get('cycles')} cycles so far): "
                f"{record['last_summary']}\nContinue the standing goal. Do not repeat work that is done."
            )
        try:
            out = await agent.spawn_subagent(
                prompt,
                toolsets=record.get("toolsets") or None,
                max_steps=int(record.get("max_steps") or 12),
            )
            ok = out.get("status") == "finished"
            summary = _truncate(str(out.get("summary") or ""), 2000)
            session = out.get("session", "")
        except Exception as exc:  # noqa: BLE001 - a cycle failure is data
            ok, summary, session = False, f"{type(exc).__name__}: {exc}", ""
        record["cycles"] = int(record.get("cycles") or 0) + 1
        if not ok:
            record["failed"] = int(record.get("failed") or 0) + 1
        record["last_run"] = now
        record["last_ok"] = ok
        record["last_summary"] = summary
        record["next_run"] = now + int(record.get("interval_s") or 900)
        history = list(record.get("history") or [])
        history.append({"at": now, "ok": ok, "summary": _truncate(summary, 400), "session": session})
        record["history"] = history[-20:]
        _save(ctx, record)
        results.append({"id": record["id"], "ok": ok, "summary": summary, "session": session})

    good = sum(1 for row in results if row["ok"])
    body = "\n".join(f"{row['id']}: {'ok' if row['ok'] else 'FAILED'} — {row['summary'][:200]}"
                     for row in results)
    summary = f"autopilot ran {good}/{len(results)} cycles"
    if good != len(results):
        return ToolOutcome.failure(summary + "\n" + _truncate(body, 4000),
                                   ran=len(results), ok=good, results=results)
    return ToolOutcome.success(summary + "\n" + _truncate(body, 4000),
                               ran=len(results), ok=good, results=results)


@tool(
    "autopilot.stop",
    "Disarm an autopilot loop, keeping its record and history for inspection.",
    {"type": "object", "properties": {"id": {"type": "string"}},
     "required": ["id"]},
    side_effects="workspace",
    idempotent=True,
    permissions=("fs.write",),
    domains=DOMAINS,
)
async def autopilot_stop(args: dict, ctx: ToolContext) -> ToolOutcome:
    ident = str(args.get("id") or "").strip()
    record, bad = _load(ctx, ident)
    if bad:
        return bad
    record["active"] = False
    record["stopped"] = time.time()
    _save(ctx, record)
    return ToolOutcome.success(
        f"autopilot {ident} disarmed after {record.get('cycles', 0)} cycles",
        id=ident,
        cycles=record.get("cycles", 0),
        failed=record.get("failed", 0),
    )


@tool(
    "autopilot.log",
    "Read the cycle history of one autopilot loop.",
    {"type": "object", "properties": {
        "id": {"type": "string"},
        "limit": {"type": "integer", "_required": False}}},
    idempotent=True,
    domains=DOMAINS,
)
async def autopilot_log(args: dict, ctx: ToolContext) -> ToolOutcome:
    ident = str(args.get("id") or "").strip()
    record, bad = _load(ctx, ident)
    if bad:
        return bad
    limit = guard.arg_int(args, "limit", 20, lo=1, hi=100)
    history = list(record.get("history") or [])[-limit:]
    if not history:
        return ToolOutcome.success(f"autopilot {ident} has not run a cycle yet",
                                   id=ident, history=[])
    text = "\n".join(
        f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(float(row.get('at') or 0)))} "
        f"{'ok' if row.get('ok') else 'FAILED'} — {str(row.get('summary'))[:160]}"
        for row in history
    )
    return ToolOutcome.success(text, id=ident, history=history)

