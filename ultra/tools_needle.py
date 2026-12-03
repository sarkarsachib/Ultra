"""Cactus Needle 3: an on-device model that turns a sentence into a tool call.

Needle 3 (``cactus-compute``) runs locally and does one job well: given a set of
declared tools and a request, it emits the call -- name and arguments -- without
a datacentre round trip. That makes it the right router for system controls,
where the request is short ("free up the disk", "which service is listening on
8080") and the tool set is small and fixed.

``needle.route`` asks Needle for the call and returns it. It only executes when
``execute`` is set and the chosen tool is not destructive, so a wrong guess is
an inspection, not an action.
"""

from __future__ import annotations

import asyncio
import importlib
import json

from ultra import external, guard
from ultra.ports import ToolContext, ToolOutcome, all_tools, handler_of, tool, validate_args
from ultra.tools import _truncate

DOMAINS = {"general", "code-dev", "data-analysis", "research"}
OBJ = {"type": "object", "properties": {}}
INSTALL = "pip install -U cactus-compute"
MAX_INSTRUCTION = 4000

# The surface Needle may route to. Deliberately small: a router with 60 tools
# chooses worse than one with 12.
CONTROLS = (
    "sys.info",
    "sys.disk",
    "sys.processes",
    "sys.services",
    "sys.env",
    "net.ports",
    "net.dns",
    "net.probe",
    "apps.list",
    "pkg.query",
    "hw.list",
    "hw.sensor",
    "files.read",
    "files.list",
    "files.search",
    "shell.run",
    "headless.start",
    "headless.status",
    "headless.log",
    "headless.stop",
    "computer.status",
    "computer.screenshot",
)

_JSON_TYPES = {
    "string": str,
    "number": float,
    "integer": int,
    "boolean": bool,
    "array": list,
    "object": dict,
}


def _module():
    try:
        return importlib.import_module("cactus")
    except Exception:  # noqa: BLE001 - any import failure means "not installed"
        return None


def _install_hint() -> str:
    return f"needle is not installed; {INSTALL} (telemetry off: CACTUS_TELEMETRY=0)"


def _wrap(cactus, spec):
    """Turn a ToolSpec into a cactus tool whose only job is to echo the call."""

    async def call(**kwargs):
        return json.dumps({"tool": spec.name, "args": kwargs})

    call.__name__ = spec.name.replace(".", "_").replace("-", "_")
    call.__qualname__ = call.__name__
    call.__doc__ = spec.description
    annotations = {}
    properties = (spec.parameters or {}).get("properties", {})
    for key, rule in properties.items():
        py_type = _JSON_TYPES.get(str(rule.get("type")), str)
        annotations[key] = py_type
    annotations["return"] = str
    call.__annotations__ = annotations
    try:
        return cactus.tool(call)
    except Exception:  # noqa: BLE001 - an older cactus takes the bare function
        return call


def _calls_from(result) -> list[dict]:
    """Pull ``{tool, args}`` rows out of whatever shape the agent returned."""
    payloads: list = []
    if isinstance(result, dict):
        for key in ("results", "calls", "tool_calls", "function_calls"):
            found = result.get(key)
            if isinstance(found, list):
                payloads = found
                break
        else:
            payloads = [result]
    elif isinstance(result, list):
        payloads = result
    elif isinstance(result, str):
        parsed = external.parse_json(result)
        return _calls_from(parsed) if parsed is not None else []
    rows: list[dict] = []
    for item in payloads:
        if not isinstance(item, dict):
            continue
        name = str(item.get("tool") or item.get("name") or item.get("function") or "").strip()
        payload = item.get("args") or item.get("arguments") or {}
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except ValueError:
                payload = {}
        if name:
            rows.append({"tool": name, "args": payload if isinstance(payload, dict) else {}})
    return rows


async def _ask(instruction: str, names: tuple[str, ...]) -> tuple[list[dict] | None, str]:
    """Run Needle in a worker thread; return the calls it chose or an error."""
    cactus = _module()
    if cactus is None:
        return None, _install_hint()
    specs = [spec for spec in (all_tools().get(name) for name in names) if spec is not None]
    if not specs:
        return None, "no system-control tools are registered"

    def work() -> tuple[list[dict] | None, str]:
        try:
            built = [_wrap(cactus, spec) for spec in specs]
            with cactus.Cactus(tools=built) as agent:
                result = agent.run(instruction)
        except Exception as exc:  # noqa: BLE001 - report the real API error
            return None, f"needle failed: {type(exc).__name__}: {exc}"
        calls = _calls_from(result)
        if not calls:
            return [], "needle returned no tool call"
        return calls, ""

    return await asyncio.to_thread(work)


@tool(
    "needle.status",
    "Report whether Cactus Needle 3 is installed and which system controls it may route to.",
    OBJ,
    idempotent=True,
    domains=DOMAINS,
)
async def needle_status(args: dict, ctx: ToolContext) -> ToolOutcome:
    cactus = _module()
    names = [name for name in CONTROLS if name in all_tools()]
    if cactus is None:
        return ToolOutcome.failure(_install_hint(), installed=False, controls=names)
    version = str(getattr(cactus, "__version__", "") or "unknown")
    return ToolOutcome.success(
        f"needle {version} ready to route {len(names)} system controls",
        installed=True,
        version=version,
        controls=names,
    )


@tool(
    "needle.route",
    "Let on-device Needle 3 pick the system-control tool for a plain-language request.",
    {
        "type": "object",
        "properties": {
            "instruction": {"type": "string"},
            "execute": {"type": "boolean", "description": "run the chosen tool, not just name it", "_required": False},
            "controls": {"type": "array", "items": {"type": "string"}, "_required": False},
        },
        "required": ["instruction"],
    },
    side_effects="external",
    idempotent=False,
    permissions=("shell.exec",),
    domains=DOMAINS,
    max_runtime_s=180.0,
)
async def needle_route(args: dict, ctx: ToolContext) -> ToolOutcome:
    instruction = str(args.get("instruction") or "").strip()
    if not instruction:
        return ToolOutcome.failure("instruction is required")
    if len(instruction) > MAX_INSTRUCTION:
        return ToolOutcome.failure(
            f"instruction is {len(instruction)} characters; keep it under {MAX_INSTRUCTION}")
    requested = args.get("controls")
    if requested is None:
        names = tuple(name for name in CONTROLS if name in all_tools())
    elif isinstance(requested, list) and requested:
        if not all(isinstance(name, str) for name in requested):
            return ToolOutcome.failure("controls must be tool names as strings")
        unknown = [name for name in requested if name not in all_tools()]
        if unknown:
            return ToolOutcome.failure("unknown controls: " + ", ".join(unknown))
        names = tuple(requested)
    else:
        return ToolOutcome.failure("controls must be a non-empty array of tool names")

    calls, error = await _ask(instruction, names)
    if calls is None:
        return ToolOutcome.failure(error, controls=list(names))
    if not calls:
        return ToolOutcome.failure(f"no tool call for {instruction!r}: {error}", controls=list(names))

    chosen = calls[0]
    target = all_tools().get(str(chosen["tool"]))
    if target is None or target.name not in names:
        return ToolOutcome.failure(
            f"needle chose {chosen['tool']!r}, which is not in the allowed controls",
            calls=calls,
        )
    errors = validate_args(target, chosen["args"])
    if errors:
        return ToolOutcome.failure("needle produced bad arguments: " + "; ".join(errors), calls=calls)

    if not guard.arg_flag(args, "execute", False):
        return ToolOutcome.success(
            f"needle chose {target.name} {json.dumps(chosen['args'], default=str)[:200]}",
            calls=calls,
            tool=target.name,
            args=chosen["args"],
            executed=False,
        )
    if target.side_effects == "destructive":
        return ToolOutcome.failure(
            f"{target.name} is destructive; needle will not run it automatically",
            tool=target.name,
            args=chosen["args"],
            executed=False,
        )
    out = await handler_of(target.name)(dict(chosen["args"]), ctx)
    return ToolOutcome.success(
        f"needle routed to {target.name}: {out.summary}",
        calls=calls,
        tool=target.name,
        args=chosen["args"],
        executed=True,
        ok=out.ok,
        result=out.data,
        routed_summary=_truncate(out.summary, 2000),
    )
