"""Tools for intentional tier routing: classify a task, inspect, tune, projects.

Nothing here calls a model. ``tier.route`` is the same deterministic router the
agent uses, exposed so an operator can see why a task would be sent where, and
``tier.project`` is where a sticky project floor lives.
"""

from __future__ import annotations

from ultra import tiers
from ultra.ports import ToolContext, ToolOutcome, tool

OBJ = {"type": "object", "properties": {}}


def _rows() -> list[dict]:
    return [{"tier": tier, "label": tiers.TIER_LABEL[tier], "use": tiers.TIER_USE[tier]}
            for tier in tiers.TIERS]


@tool(
    "tier.route",
    "Classify a task into T0-T3 with the hard gates, feature score and a note; no model call.",
    {"type": "object", "properties": {
        "task": {"type": "string"},
        "tools": {"type": "array", "items": {"type": "string"}, "_required": False},
        "project": {"type": "string", "_required": False},
        "context_tokens": {"type": "integer", "_required": False},
        "override": {"type": "string", "_required": False}},
     "required": ["task"]},
    idempotent=True,
)
async def tier_route(args: dict, ctx: ToolContext) -> ToolOutcome:
    tools = [str(item) for item in (args.get("tools") or []) if str(item).strip()]
    routing = tiers.route(
        str(args.get("task") or ""),
        {
            "workspace": ctx.workspace,
            "project": str(args.get("project") or ""),
            "tools": tools,
            "context_tokens": args.get("context_tokens"),
            "user_override": str(args.get("override") or ""),
        })
    data = routing.to_dict()
    return ToolOutcome.success(
        f"{routing.tier} ({tiers.TIER_LABEL[routing.tier]}), action {routing.action}"
        + (f": {routing.note}" if routing.note else ""),
        **data)


@tool(
    "tier.status",
    "Show the tier table, current weights, thresholds and routing statistics.",
    OBJ,
)
async def tier_status(args: dict, ctx: ToolContext) -> ToolOutcome:
    data = tiers.load(ctx.workspace)
    stats = tiers.stats(ctx.workspace)
    return ToolOutcome.success(
        f"{stats['tasks']} logged decision(s), misroute rate "
        f"{stats['misroute_rate']:.0%}",
        tiers=_rows(),
        weights=data["weights"],
        defaults=tiers.DEFAULT_WEIGHTS,
        thresholds=[{"below": bound, "tier": tier}
                    for bound, tier in tiers.THRESHOLDS],
        stats=stats,
        projects=data["projects"])


@tool(
    "tier.log",
    "List recent routing decisions with the tier each task actually finished at.",
    {"type": "object", "properties": {"limit": {"type": "integer", "_required": False}}},
)
async def tier_log(args: dict, ctx: ToolContext) -> ToolOutcome:
    limit = max(1, min(int(args.get("limit") or 20), 100))
    rows = tiers.history(ctx.workspace, limit)
    return ToolOutcome.success(f"{len(rows)} decision(s)", decisions=rows, count=len(rows))


@tool(
    "tier.tune",
    "Recompute the feature weights from logged outcomes, or reset them to the defaults.",
    {"type": "object", "properties": {"reset": {"type": "boolean", "_required": False}}},
    side_effects="workspace", permissions=("fs.write",),
)
async def tier_tune(args: dict, ctx: ToolContext) -> ToolOutcome:
    weights = tiers.tune(ctx.workspace, reset=bool(args.get("reset")))
    return ToolOutcome.success(
        "reset the weights" if args.get("reset") else "tuned the weights from the log",
        weights=weights, defaults=tiers.DEFAULT_WEIGHTS)


@tool(
    "tier.project",
    "Set a project's sticky tier floor or mark it complex; omit floor/complex to read it.",
    {"type": "object", "properties": {
        "name": {"type": "string"},
        "floor": {"type": "string", "enum": list(tiers.TIERS), "_required": False},
        "complex": {"type": "boolean", "_required": False},
        "remove": {"type": "boolean", "_required": False}},
     "required": ["name"]},
    side_effects="workspace", permissions=("fs.write",),
)
async def tier_project(args: dict, ctx: ToolContext) -> ToolOutcome:
    name = str(args.get("name") or "").strip()
    floor = args.get("floor")
    complex_ = args.get("complex")
    remove = bool(args.get("remove"))
    if floor is None and complex_ is None and not remove:
        row = tiers.projects(ctx.workspace).get(name)
        if row is None:
            return ToolOutcome.success(
                f"{name} has no floor (T0)", project={"name": name, "floor": "T0",
                                                     "complex": False})
        return ToolOutcome.success(
            f"{name}: floor {row.get('floor')}"
            + (", complex" if row.get("complex") else ""),
            project={"name": name, **row})
    try:
        row = tiers.set_project(
            ctx.workspace, name, floor=str(floor) if floor else None,
            complex=bool(complex_) if complex_ is not None else None,
            remove=remove)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    if remove:
        return ToolOutcome.success(f"removed the floor for {name}", project={"name": name})
    return ToolOutcome.success(
        f"{name}: floor {row['floor']}" + (", complex" if row["complex"] else ""),
        project={"name": name, **row})
