"""Learned skills: distill a run, verify it, recall it next time, replay it."""

from __future__ import annotations

import asyncio

from ultra import guard, skills
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _truncate

DOMAINS = {"general", "code-dev", "planning", "data-analysis", "research"}
OBJ = {"type": "object", "properties": {}}


def _skill(ctx: ToolContext, slug: str) -> tuple[dict | None, ToolOutcome | None]:
    skill = skills._manifest(ctx, str(slug or "").strip())
    if skill is None:
        return None, ToolOutcome.failure(f"no skill {slug!r}; try skill.list")
    return skill, None


@tool(
    "skill.distill",
    "Distill this successful session into a reusable, checkable skill (script plus description).",
    {
        "type": "object",
        "properties": {
            "session": {"type": "string", "_required": False},
            "name": {"type": "string", "_required": False},
            "description": {"type": "string", "_required": False},
        },
        "required": [],
    },
    side_effects="workspace",
    idempotent=False,
    permissions={"fs.write"},
    domains=DOMAINS,
    max_runtime_s=120.0,
)
async def skill_distill(args: dict, ctx: ToolContext) -> ToolOutcome:
    skill, created, error = await asyncio.to_thread(
        skills.distill, ctx,
        session=str(args.get("session") or ""),
        name=str(args.get("name") or ""),
        description=str(args.get("description") or ""),
    )
    if skill is None:
        return ToolOutcome.failure(error)
    state = "distilled" if created else "reused existing"
    return ToolOutcome.success(
        f"{state} skill {skill['slug']}: {len(skill['steps'])} step(s) across "
        f"{len(skill['tools'])} tool(s); run skill.eval before trusting it",
        slug=skill["slug"], created=created, steps=len(skill["steps"]),
        tools=skill["tools"], verified=bool(skill.get("verified")),
    )


@tool(
    "skill.list",
    "List the skill library with verification state, uses and step count.",
    {"type": "object", "properties": {"limit": {"type": "integer", "_required": False}}},
    idempotent=True,
    domains=DOMAINS,
)
async def skill_list(args: dict, ctx: ToolContext) -> ToolOutcome:
    try:
        limit = guard.arg_int(args, "limit", 40, lo=1, hi=skills.MAX_SKILLS)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    rows = skills.listing(ctx)[-limit:]
    if not rows:
        return ToolOutcome.success("the skill library is empty", skills=[], count=0)
    lines = [
        f"{row['slug']} {'verified' if row.get('verified') else 'unverified'} "
        f"{len(row.get('steps') or [])} step(s), {row.get('uses', 0)} use(s) — "
        f"{row.get('description') or row.get('name')}"
        for row in rows
    ]
    return ToolOutcome.success("\n".join(lines), skills=rows, count=len(rows))


@tool(
    "skill.recall",
    "Rank verified skills by similarity to a task; use before inventing a plan.",
    {
        "type": "object",
        "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "_required": False}},
        "required": ["query"],
    },
    idempotent=True,
    domains=DOMAINS,
)
async def skill_recall(args: dict, ctx: ToolContext) -> ToolOutcome:
    query = str(args.get("query") or "").strip()
    if not query:
        return ToolOutcome.failure("query is required")
    try:
        limit = guard.arg_int(args, "limit", 3, lo=1, hi=20)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    rows = skills.recall(ctx, query, limit)
    if not rows:
        return ToolOutcome.success("no verified skill matches that", matches=[], count=0)
    lines = [
        f"{row['slug']} (score {row.get('score')}, {len(row.get('steps') or [])} step(s)) — "
        f"{row.get('description')}"
        for row in rows
    ]
    return ToolOutcome.success("\n".join(lines), matches=rows, count=len(rows))


@tool(
    "skill.show",
    "Show one skill's description, steps and verification errors.",
    {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    idempotent=True,
    domains=DOMAINS,
)
async def skill_show(args: dict, ctx: ToolContext) -> ToolOutcome:
    skill, bad = _skill(ctx, str(args.get("name") or ""))
    if bad:
        return bad
    return ToolOutcome.success(
        f"{skill['slug']} {'verified' if skill.get('verified') else 'unverified'}: "
        f"{skill.get('description') or skill.get('name')}",
        **{key: skill.get(key) for key in
           ("slug", "name", "description", "steps", "tools", "uses", "runs", "ok",
            "fails", "verified", "eval_errors")},
    )


@tool(
    "skill.eval",
    "Check a skill before trusting it: every tool and argument must validate and the script must compile.",
    {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    side_effects="workspace",
    idempotent=False,
    permissions={"fs.write"},
    domains=DOMAINS,
    max_runtime_s=120.0,
)
async def skill_eval(args: dict, ctx: ToolContext) -> ToolOutcome:
    skill, bad = _skill(ctx, str(args.get("name") or ""))
    if bad:
        return bad
    report = await asyncio.to_thread(skills.evaluate, ctx, skill)
    if not report["ok"]:
        return ToolOutcome.failure(
            f"skill {skill['slug']} failed evaluation: "
            + _truncate("; ".join(report["errors"]), 800),
            slug=skill["slug"], errors=report["errors"])
    return ToolOutcome.success(
        f"skill {skill['slug']} verified: {len(skill['steps'])} step(s) validate",
        slug=skill["slug"], errors=[])


@tool(
    "skill.run",
    "Replay a verified skill's steps now; it stops at the first failure.",
    {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    permissions={"fs.write"},
    domains=DOMAINS,
    max_runtime_s=300.0,
)
async def skill_run(args: dict, ctx: ToolContext) -> ToolOutcome:
    skill, bad = _skill(ctx, str(args.get("name") or ""))
    if bad:
        return bad
    if not skill.get("verified"):
        return ToolOutcome.failure(
            f"skill {skill['slug']} is not verified; run skill.eval first")
    report = await skills.run(ctx, skill)
    if not report["ok"]:
        failed = [row for row in report["steps"] if not row["ok"]]
        detail = failed[0] if failed else {}
        return ToolOutcome.failure(
            f"skill {skill['slug']} stopped at step {detail.get('step')} "
            f"({detail.get('tool')}): {_truncate(str(detail.get('summary') or ''), 500)}",
            slug=skill["slug"], steps=report["steps"])
    return ToolOutcome.success(
        f"skill {skill['slug']} replayed {report['ran']} step(s)",
        slug=skill["slug"], steps=report["steps"])


@tool(
    "skill.forget",
    "Delete a skill and its script from the library.",
    {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    side_effects="workspace",
    idempotent=False,
    permissions={"fs.write"},
    domains=DOMAINS,
)
async def skill_forget(args: dict, ctx: ToolContext) -> ToolOutcome:
    skill, bad = _skill(ctx, str(args.get("name") or ""))
    if bad:
        return bad
    dropped = await asyncio.to_thread(skills.forget, ctx, skill)
    if not dropped:
        return ToolOutcome.failure(f"cannot delete skill {skill['slug']}")
    return ToolOutcome.success(f"forgot skill {skill['slug']}", slug=skill["slug"])
