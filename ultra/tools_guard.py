"""Guardrail tools: check a task or a draft reply before it is trusted.

The agent screens its own turns at the kernel boundary; these tools let it (or
an operator from the CLI) look at the rules and screen one string on demand.
"""

from __future__ import annotations

from ultra import guardrails
from ultra.ports import ToolContext, ToolOutcome, tool

DOMAINS = {"general", "code-dev", "data-analysis", "research", "web", "planning"}


def profile_of(ctx: ToolContext) -> str:
    return str((ctx.config or {}).get("guardrails") or "balanced")


@tool(
    "guard.check",
    "Screen text against the guardrail rules: input (a task) or output (a draft reply). Returns findings and a verdict.",
    {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "direction": {"type": "string", "enum": ["input", "output"], "_required": False},
            "profile": {"type": "string", "enum": ["strict", "balanced", "off"], "_required": False},
        },
        "required": ["text"],
    },
    idempotent=True,
    domains=DOMAINS,
)
async def guard_check(args: dict, ctx: ToolContext) -> ToolOutcome:
    direction = str(args.get("direction") or "input").strip().lower()
    profile = str(args.get("profile") or profile_of(ctx))
    try:
        if direction == "output":
            result = guardrails.screen_output(str(args.get("text") or ""), profile)
        else:
            result = guardrails.screen_input(str(args.get("text") or ""), profile)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    if result.verdict == "block":
        return ToolOutcome.failure(result.summary(), **result.to_dict())
    return ToolOutcome.success(result.summary(), **result.to_dict())


@tool(
    "guard.rules",
    "List the guardrail rules: id, direction, severity and what each one catches.",
    {"type": "object", "properties": {}},
    idempotent=True,
    domains=DOMAINS,
)
async def guard_rules(args: dict, ctx: ToolContext) -> ToolOutcome:
    rows = guardrails.rules_table()
    text = "\n".join(f"{r['id']:<26} {r['direction']:<7} {r['severity']:<7} {r['reason']}" for r in rows)
    return ToolOutcome.success(
        text, rules=rows, count=len(rows), profile=profile_of(ctx)
    )
