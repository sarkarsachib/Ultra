"""Planning, human hand-off and tool discovery.

These are the meta-capabilities the legacy tree exposed as ``planning`` and
``ask_human``: a durable plan file, a way to block on a real person, and a way
for the agent to look up the rest of its own registry.
"""

from __future__ import annotations

import asyncio
import re
from datetime import datetime, timezone

from ultra import guard
from ultra.ports import (
    TOOLSETS,
    ToolContext,
    ToolOutcome,
    all_tools,
    tool,
)
from ultra.tools import _contained, _truncate

_CHECKBOX = re.compile(r"^\s*-\s*\[( |x|X)\]\s*(.+?)\s*$")


@tool(
    "plan.write",
    "Write a Markdown plan: goal, ordered milestones with done-criteria and risks.",
    {
        "type": "object",
        "properties": {
            "goal": {"type": "string"},
            "milestones": {
                "type": "array",
                "items": {},
                "description": "list of strings or {title, done_when, risk} objects",
            },
            "path": {"type": "string", "_required": False},
            "notes": {"type": "string", "_required": False},
        },
        "required": ["goal", "milestones"],
    },
    side_effects="workspace",
    idempotent=False,
    permissions={"fs.write"},
    domains={"planning", "general", "code-dev", "research", "data-analysis"},
)
async def plan_write(args: dict, ctx: ToolContext) -> ToolOutcome:
    goal = str(args.get("goal") or "").strip()
    if not goal:
        return ToolOutcome.failure("goal is required")
    raw = args.get("milestones")
    if not isinstance(raw, list) or not raw:
        return ToolOutcome.failure("milestones must be a non-empty list")
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [f"# Plan: {goal}", "", f"_Updated {stamp}_", "", "## Milestones", ""]
    for index, item in enumerate(raw, 1):
        if isinstance(item, dict):
            title = str(item.get("title") or item.get("name") or f"Milestone {index}").strip()
            done_when = str(item.get("done_when") or item.get("check") or "").strip()
            risk = str(item.get("risk") or "").strip()
        else:
            title, done_when, risk = str(item).strip(), "", ""
        if not title:
            continue
        lines.append(f"- [ ] {index}. {title}")
        if done_when:
            lines.append(f"  - done when: {done_when}")
        if risk:
            lines.append(f"  - risk: {risk}")
    notes = str(args.get("notes") or "").strip()
    if notes:
        lines += ["", "## Notes", "", notes]
    text = "\n".join(lines) + "\n"
    target, err = _contained(ctx, str(args.get("path") or "PLAN.md"))
    if err:
        return err
    assert target is not None
    data = text.encode("utf-8")
    await asyncio.to_thread(guard.atomic_write, target, data)
    ref = ctx.log.put_artifact(data, "text/markdown") if ctx.log else None
    rel = str(target.relative_to(ctx.workspace.resolve()))
    count = sum(1 for line in lines if line.startswith("- [ ]"))
    return ToolOutcome(
        ok=True,
        summary=f"wrote {rel} with {count} milestone(s)",
        data={"path": rel, "milestones": count, "bytes": len(data)},
        artifact=ref,
    )


@tool(
    "plan.check",
    "Read a plan file and report completed versus open milestones.",
    {
        "type": "object",
        "properties": {"path": {"type": "string", "_required": False}},
        "required": [],
    },
    permissions={"fs.read"},
    domains={"planning", "general", "code-dev", "research"},
)
async def plan_check(args: dict, ctx: ToolContext) -> ToolOutcome:
    target, err = _contained(ctx, str(args.get("path") or "PLAN.md"))
    if err:
        return err
    assert target is not None
    if not target.is_file():
        return ToolOutcome.failure(f"no plan file: {args.get('path') or 'PLAN.md'}")
    done: list[str] = []
    open_items: list[str] = []
    raw = await asyncio.to_thread(target.read_text, encoding="utf-8", errors="replace")
    for line in raw.splitlines():
        match = _CHECKBOX.match(line)
        if not match:
            continue
        (done if match.group(1).lower() == "x" else open_items).append(match.group(2))
    total = len(done) + len(open_items)
    if not total:
        return ToolOutcome.failure(f"no milestone checkboxes in {target.name}")
    body = [f"{len(done)}/{total} milestones done"]
    body += [f"- done: {item}" for item in done]
    body += [f"- open: {item}" for item in open_items]
    return ToolOutcome.success(
        _truncate("\n".join(body)),
        total=total,
        done=len(done),
        open=len(open_items),
    )


@tool(
    "ask.human",
    "Ask the operator a question and wait for the answer; blocked when nobody is attached.",
    {
        "type": "object",
        "properties": {
            "question": {"type": "string"},
            "options": {"type": "array", "items": {"type": "string"}, "_required": False},
        },
        "required": ["question"],
    },
    idempotent=False,
    max_runtime_s=600.0,
    domains={"general", "planning", "research", "code-dev", "web", "data-analysis"},
)
async def ask_human(args: dict, ctx: ToolContext) -> ToolOutcome:
    question = str(args.get("question") or "").strip()
    if not question:
        return ToolOutcome.failure("question is required")
    options = [str(o) for o in (args.get("options") or [])]
    asker = (ctx.config or {}).get("ask_human")
    if asker is None:
        return ToolOutcome(
            ok=False,
            summary=(
                "no human is attached to this run, so the question cannot be answered. "
                "Decide with the information you have, or stop and report what you need."
            ),
            data={"question": question, "options": options},
            error="no human available",
            status="blocked",
        )
    try:
        answer = await asyncio.to_thread(asker, question, options)
        if asyncio.iscoroutine(answer):
            answer = await answer
    except Exception as exc:  # noqa: BLE001 - the operator callback is foreign code
        return ToolOutcome.failure(f"human hand-off failed: {type(exc).__name__}: {exc}")
    return ToolOutcome.success(
        f"human answered: {answer}", question=question, answer=str(answer)
    )


@tool(
    "tool.search",
    "Search this agent's own tool registry by name or description.",
    {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "limit": {"type": "integer", "_required": False},
        },
        "required": ["query"],
    },
    domains={"general", "planning", "code-dev", "research", "web", "data-analysis"},
)
async def tool_search(args: dict, ctx: ToolContext) -> ToolOutcome:
    query = str(args.get("query") or "").strip()
    if not query:
        return ToolOutcome.failure("query is required")
    try:
        pattern = re.compile(query, re.IGNORECASE)
    except re.error:
        pattern = re.compile(re.escape(query), re.IGNORECASE)
    groups: dict[str, list[str]] = {}
    for group, names in TOOLSETS.items():
        for name in names:
            groups.setdefault(name, []).append(group)
    limit = guard.arg_int(args, "limit", 25, lo=1, hi=200)
    hits = [
        (name, spec)
        for name, spec in sorted(all_tools().items())
        if pattern.search(name) or pattern.search(spec.description)
    ]
    if not hits:
        return ToolOutcome.failure(f"no tool matches {query!r}")
    lines = [f"{len(hits)} tool(s) match {query!r}:"]
    for name, spec in hits[:limit]:
        where = ",".join(groups.get(name, [])) or "-"
        lines.append(f"- {name} [{where}] {spec.description}")
    if len(hits) > limit:
        lines.append(f"... {len(hits) - limit} more; raise limit to see them")
    return ToolOutcome.success(
        _truncate("\n".join(lines)),
        matches=[name for name, _ in hits[:limit]],
        total=len(hits),
    )
