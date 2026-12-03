"""Typed decisions as tools: ask a decision model, not the LLM.

``decision.decide`` takes a state and a set of typed questions and returns one
answer per question with a probability, an abstain flag and a route. Use it to
classify a message, rate urgency, gate a risky action or pick between options
without spending a generation — and without an answer that is merely fluent.
"""

from __future__ import annotations

from ultra.decisions import backends as decision_backends
from ultra.decisions import decide as run_decision
from ultra.ports import ToolContext, ToolOutcome, tool

DOMAINS = {"general", "code-dev", "data-analysis", "research", "web", "planning"}


@tool(
    "decision.decide",
    "Answer typed decisions (choice/score/yes-no) with a dedicated decision model, with probabilities, abstain and a route.",
    {
        "type": "object",
        "properties": {
            "state": {"type": "string", "description": "the text, message or situation to decide on"},
            "questions": {
                "type": "object",
                "description": (
                    'id -> {type: "choice"|"score"|"noul", instructions, '
                    'criteria: {option: description} | [levels]}'
                ),
            },
            "backend": {
                "type": "string",
                "enum": ["auto", "laya", "jev"],
                "_required": False,
            },
            "model": {
                "type": "string",
                "description": "laya reader, e.g. 4b, gemma-1b or a hub repo id",
                "_required": False,
            },
            "route_only": {
                "type": "boolean",
                "description": "return only the routing verdict, no probabilities",
                "_required": False,
            },
        },
        "required": ["state", "questions"],
    },
    idempotent=True,
    max_runtime_s=180.0,
    domains=DOMAINS,
)
async def decision_decide(args: dict, ctx: ToolContext) -> ToolOutcome:
    result = await run_decision(
        str(args.get("state") or ""),
        args.get("questions") or {},
        backend=str(args.get("backend") or "auto"),
        model=args.get("model"),
    )
    payload = result.to_dict()
    payload.pop("summary", None)
    if not result.ok:
        return ToolOutcome.failure(result.summary or "decision failed", **payload)
    if args.get("route_only"):
        routes = {name: answer.route for name, answer in result.answers.items()}
        return ToolOutcome.success(
            "; ".join(f"{k}={v}" for k, v in routes.items()),
            backend=result.backend,
            routes=routes,
        )
    return ToolOutcome.success(result.summary, **payload)


@tool(
    "decision.status",
    "Report which decision backends are available: local laya, api jev, and the default.",
    {"type": "object", "properties": {}},
    idempotent=True,
    domains=DOMAINS,
)
async def decision_status(args: dict, ctx: ToolContext) -> ToolOutcome:
    report = decision_backends()
    if report["default"] == "none":
        return ToolOutcome.failure(
            "no decision backend: pip install laya (local) or set JEV_BASE_URL + JEV_API_KEY",
            **report,
        )
    return ToolOutcome.success(
        f"decision backends: laya={'yes' if report['laya']['installed'] else 'no'}, "
        f"jev={'yes' if report['jev']['configured'] else 'no'} (default {report['default']})",
        **report,
    )
