"""Gesture actions: bind a recognised gesture to a registered tool call.

Bindings live in ``.ultra/actions.json`` inside the workspace. Firing runs the
tool through its normal handler with the caller's context; destructive tools
are refused at bind time unless explicitly allowed, so a stray wave cannot move
hardware by accident.
"""

from __future__ import annotations

import json
import time

from ultra import guard
from ultra.ports import ToolContext, ToolOutcome, handler_of, tool, validate_args
from ultra.tools import _state, _truncate

OBJ = {"type": "object", "properties": {}}
STATE = ".ultra/actions.json"
GESTURES = ("swipe-left", "swipe-right", "push", "pull", "move", "idle")


def _path(ctx: ToolContext) -> "object":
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
        return [], ToolOutcome.failure(f"{STATE} is not a list of actions")
    return [row for row in data if isinstance(row, dict)], None


def _save(ctx: ToolContext, rows: list[dict]) -> None:
    path = _path(ctx)
    path.parent.mkdir(parents=True, exist_ok=True)
    guard.atomic_write_text(path, json.dumps(rows, indent=2))


def _spec(name: str):
    from ultra.ports import all_tools

    return all_tools().get(name)


@tool("action.bind", "Bind a gesture to a registered tool call.",
      {"type": "object", "properties": {
          "gesture": {"type": "string", "enum": list(GESTURES)},
          "tool": {"type": "string"}, "args": {"type": "object"},
          "name": {"type": "string"}, "allow_destructive": {"type": "boolean"}},
       "required": ["gesture", "tool"]},
      side_effects="workspace", idempotent=False, permissions=("fs.write",))
async def action_bind(args: dict, ctx: ToolContext) -> ToolOutcome:
    gesture = str(args.get("gesture") or "").strip()
    if gesture not in GESTURES:
        return ToolOutcome.failure(f"gesture must be one of {', '.join(GESTURES)}")
    name = str(args.get("tool") or "").strip()
    spec = _spec(name)
    if spec is None:
        return ToolOutcome.failure(f"unknown tool {name!r}; try `python -m ultra tools`")
    if spec.side_effects == "destructive" and not args.get("allow_destructive"):
        return ToolOutcome.failure(
            f"{name} is destructive; pass allow_destructive=true to bind it")
    payload = args.get("args") or {}
    if not isinstance(payload, dict):
        return ToolOutcome.failure("args must be an object")
    errors = validate_args(spec, payload)
    if errors:
        return ToolOutcome.failure("bad tool arguments: " + "; ".join(errors))
    rows, bad = _load(ctx)
    if bad:
        return bad
    ident = str(args.get("name") or f"{gesture}-{int(time.time() * 1000)}")
    rows = [row for row in rows if row.get("id") != ident]
    rows.append({"id": ident, "gesture": gesture, "tool": name, "args": payload})
    _save(ctx, rows)
    return ToolOutcome.success(f"bound {gesture} to {name}", id=ident, actions=len(rows))


@tool("action.list", "List gesture-to-tool bindings in this workspace.", OBJ)
async def action_list(args: dict, ctx: ToolContext) -> ToolOutcome:
    rows, bad = _load(ctx)
    if bad:
        return bad
    if not rows:
        return ToolOutcome.failure("no gesture actions bound in this workspace")
    return ToolOutcome.success(f"{len(rows)} gesture actions", count=len(rows), actions=rows)


@tool("action.unbind", "Remove a gesture action by id.",
      {"type": "object", "properties": {"id": {"type": "string"}},
       "required": ["id"]},
      side_effects="workspace", idempotent=False, permissions=("fs.write",))
async def action_unbind(args: dict, ctx: ToolContext) -> ToolOutcome:
    ident = str(args.get("id") or "").strip()
    rows, bad = _load(ctx)
    if bad:
        return bad
    keep = [row for row in rows if row.get("id") != ident]
    if len(keep) == len(rows):
        return ToolOutcome.failure(f"no action with id {ident!r}")
    _save(ctx, keep)
    return ToolOutcome.success(f"removed {ident}", remaining=len(keep))


@tool("action.fire", "Run every tool bound to a gesture.",
      {"type": "object", "properties": {"gesture": {"type": "string"}},
       "required": ["gesture"]},
      side_effects="external", idempotent=False, permissions=("shell.exec",))
async def action_fire(args: dict, ctx: ToolContext) -> ToolOutcome:
    gesture = str(args.get("gesture") or "").strip()
    rows, bad = _load(ctx)
    if bad:
        return bad
    matched = [row for row in rows if row.get("gesture") == gesture]
    if not matched:
        return ToolOutcome.failure(f"no actions bound to gesture {gesture!r}")
    results = []
    for row in matched:
        name = str(row.get("tool") or "")
        spec = _spec(name)
        if spec is None:
            results.append({"id": row.get("id"), "tool": name, "ok": False,
                            "summary": f"unknown tool {name!r}"})
            continue
        try:
            out = await handler_of(name)(dict(row.get("args") or {}), ctx)
        except Exception as exc:  # noqa: BLE001 - a binding reports, never crashes
            results.append({"id": row.get("id"), "tool": name, "ok": False,
                            "summary": f"{type(exc).__name__}: {exc}"})
            continue
        results.append({"id": row.get("id"), "tool": name, "ok": out.ok,
                        "summary": out.summary})
    good = sum(1 for row in results if row["ok"])
    if not good:
        return ToolOutcome.failure(
            f"no action for {gesture} succeeded: " + "; ".join(
                row["summary"] for row in results),
            results=results)
    return ToolOutcome.success(f"{gesture}: {good}/{len(results)} actions ran",
                               gesture=gesture, ran=good, results=results)
