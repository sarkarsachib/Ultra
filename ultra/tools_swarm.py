"""Swarming: many small agents on one job, bounded and reconciled.

One agent working a long list is slow and loses the shape of the work. A swarm
splits the list into independent units, runs a few children at a time, and
returns every result next to the task that produced it -- including the ones
that failed, because a missing result is a result.

Concurrency is a hard cap, not a hint: ``width`` children at once, never more,
and each child gets a smaller budget than its parent. The record lands under
``.ultra/swarm`` so a run can be read back without spawning anything again.
"""

from __future__ import annotations

import asyncio
import json
import time

from ultra import guard, runtime
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _truncate

AREA = "swarm"
DOMAINS = {"general", "code-dev", "data-analysis", "research", "web", "planning"}
OBJ = {"type": "object", "properties": {}}
MAX_UNITS = 12


@tool(
    "swarm.status",
    "Show swarm runs recorded in this workspace: units, failures and duration.",
    OBJ,
    idempotent=True,
    domains=DOMAINS,
)
async def swarm_status(args: dict, ctx: ToolContext) -> ToolOutcome:
    spot = runtime.folder(ctx, AREA)
    rows = []
    for path in sorted(spot.glob("*.json")):
        try:
            rows.append(json.loads(await asyncio.to_thread(path.read_text)))
        except (OSError, ValueError):
            continue
    if not rows:
        return ToolOutcome.success("no swarm runs recorded", runs=[])
    text = "\n".join(
        f"{r.get('id')} {r.get('units')} units, {r.get('failed')} failed, "
        f"{r.get('duration_s')}s — {r.get('label') or '(unnamed)'}"
        for r in rows
    )
    return ToolOutcome.success(text, runs=rows, count=len(rows))


@tool(
    "swarm.run",
    "Fan a list of subtasks across parallel subagents, bounded by width, and return every result.",
    {
        "type": "object",
        "properties": {
            "tasks": {
                "type": "array",
                "items": {"type": "string"},
                "description": "one self-contained subtask per entry",
            },
            "width": {"type": "integer", "description": "children at once (default 3)", "_required": False},
            "toolsets": {
                "type": "array",
                "items": {"type": "string"},
                "description": "restrict children to these toolsets",
                "_required": False,
            },
            "max_steps": {"type": "integer", "_required": False},
            "label": {"type": "string", "_required": False},
        },
        "required": ["tasks"],
    },
    side_effects="destructive",
    idempotent=False,
    permissions=("agent.spawn",),
    domains=DOMAINS,
    max_runtime_s=900.0,
)
async def swarm_run(args: dict, ctx: ToolContext) -> ToolOutcome:
    raw = args.get("tasks")
    if not isinstance(raw, list) or not raw:
        return ToolOutcome.failure("tasks must be a non-empty array of strings")
    tasks = [str(t).strip() for t in raw if str(t).strip()]
    if not tasks:
        return ToolOutcome.failure("every task was empty")
    if len(tasks) > MAX_UNITS:
        return ToolOutcome.failure(f"at most {MAX_UNITS} units per swarm (got {len(tasks)})")
    agent = getattr(ctx, "agent", None)
    if agent is None or not hasattr(agent, "spawn_subagent"):
        return ToolOutcome.failure("no agent available to spawn children")

    width = guard.arg_int(args, "width", 3, lo=1, hi=6)
    toolsets = args.get("toolsets") or None
    if toolsets is not None and not isinstance(toolsets, list):
        return ToolOutcome.failure("toolsets must be an array of toolset names")
    max_steps = guard.arg_int(args, "max_steps", 12, lo=2, hi=40)
    label = str(args.get("label") or "")
    ident = "sw%d" % int(time.time() * 1000)
    started = time.time()
    gate = asyncio.Semaphore(width)

    async def unit(index: int, task: str) -> dict:
        async with gate:
            try:
                out = await agent.spawn_subagent(task, toolsets=toolsets, max_steps=max_steps)
            except Exception as exc:  # noqa: BLE001 - a child failure is data
                out = {"status": "error", "summary": f"{type(exc).__name__}: {exc}"}
        return {
            "index": index,
            "task": task,
            "status": out.get("status", "error"),
            "summary": _truncate(str(out.get("summary") or ""), 2000),
            "session": out.get("session", ""),
            "steps": out.get("steps", 0),
            "tokens": out.get("tokens", 0),
            "artifacts": out.get("artifacts", []),
        }

    results = await asyncio.gather(*(unit(i, t) for i, t in enumerate(tasks)))
    duration = round(time.time() - started, 2)
    failed = sum(1 for r in results if r["status"] != "finished")
    record = {
        "id": ident,
        "label": label,
        "units": len(results),
        "failed": failed,
        "width": width,
        "duration_s": duration,
        "results": results,
    }
    guard.atomic_write_text(runtime.folder(ctx, AREA) / f"{ident}.json", json.dumps(record, default=str))

    body = "\n".join(
        f"[{r['index']}] {r['status']}: {r['task'][:80]} -> {r['summary'][:200]}"
        for r in results
    )
    data = {
        "id": ident,
        "units": len(results),
        "failed": failed,
        "duration_s": duration,
        "results": results,
        "artifacts": [a for r in results for a in r["artifacts"]],
    }
    summary = f"swarm {ident}: {len(results)} units, {failed} failed in {duration}s (width {width})"
    if failed:
        return ToolOutcome.failure(summary + "\n" + _truncate(body, 4000), **data)
    return ToolOutcome.success(summary + "\n" + _truncate(body, 4000), **data)
