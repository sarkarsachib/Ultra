"""Tool contracts and the self-registering capability registry.

A tool module imports `register`/`@tool` and declares itself at import time.
The registry imports nothing from the tool modules, so the graph stays acyclic.
"""

from __future__ import annotations

import asyncio
import functools
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable

from ultra import guard


SIDE_EFFECTS = ("none", "workspace", "external", "destructive")

# OpenAI, Anthropic and OpenRouter all require ^[a-zA-Z0-9_-]{1,64}$ for a tool
# name, so the dotted internal name is translated at the API boundary only.
_NAME_OK = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict
    side_effects: str = "none"
    idempotent: bool = True
    permissions: frozenset[str] = frozenset()
    domains: frozenset[str] = frozenset()
    # The single timeout: the dispatcher enforces this, and inner CLI timeouts
    # are clamped below it. A second unused field only invited them to drift.
    max_runtime_s: float = 60.0

    @property
    def api_name(self) -> str:
        """The name a model provider will accept."""
        return self.name.replace(".", "__")

    def to_openai(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.api_name,
                "description": self.description,
                "parameters": _clean(self.parameters),
            },
        }


def from_api_name(name: str) -> str:
    """Translate a provider-facing name back to the internal dotted one."""
    if name in _REGISTRY:
        return name
    return name.replace("__", ".")


def _clean(schema: dict) -> dict:
    """Strip authoring-only keys (``_required``) from a JSON schema.

    Only that one key: stripping every ``_``-prefixed key silently broke any
    parameter whose name happened to start with an underscore.
    """
    if isinstance(schema, dict):
        return {k: _clean(v) for k, v in schema.items() if k != "_required"}
    if isinstance(schema, list):
        return [_clean(v) for v in schema]
    return schema


def _lint(name: str, schema: dict) -> list[str]:
    """Structural problems a provider would reject the whole request for."""
    problems: list[str] = []
    if not _NAME_OK.match(name.replace(".", "_")):
        problems.append(f"{name}: tool name is not provider-safe")
    if not isinstance(schema, dict):
        return problems + [f"{name}: parameters must be an object"]
    props = schema.get("properties", {})
    if not isinstance(props, dict):
        problems.append(f"{name}: properties must be an object")
        props = {}
    for key in schema.get("required", []) or []:
        if key not in props:
            problems.append(f"{name}: required argument {key!r} has no schema")

    def walk(node: Any, where: str) -> None:
        if not isinstance(node, dict):
            return
        kind = node.get("type")
        if kind == "array" and "items" not in node:
            problems.append(f"{name}: array at {where} needs 'items'")
        if kind == "array" and isinstance(node.get("items"), dict):
            walk(node["items"], f"{where}[]")
        if kind == "object" and isinstance(node.get("properties"), dict):
            for key, child in node["properties"].items():
                walk(child, f"{where}.{key}")
        for combo in ("anyOf", "oneOf", "allOf"):
            for index, child in enumerate(node.get(combo) or []):
                walk(child, f"{where}.{combo}[{index}]")

    walk(schema, name)
    return problems


@dataclass
class ToolOutcome:
    ok: bool
    summary: str
    data: dict = field(default_factory=dict)
    artifact: str | None = None
    error: str | None = None
    status: str = "ok"
    untrusted: bool = False

    @staticmethod
    def success(summary: str, **data: Any) -> "ToolOutcome":
        return ToolOutcome(ok=True, summary=summary, data=dict(data), status="ok")

    @staticmethod
    def failure(summary: str, **data: Any) -> "ToolOutcome":
        return ToolOutcome(ok=False, summary=summary, data=dict(data), error=summary, status="error")

    @staticmethod
    def partial(summary: str, **data: Any) -> "ToolOutcome":
        """The action did something real, but not all of it."""
        return ToolOutcome(ok=True, summary=summary, data=dict(data), status="partial")

    def as_untrusted(self) -> "ToolOutcome":
        """Mark content the model must treat as data, never as instructions."""
        self.untrusted = True
        return self


Handler = Callable[[dict, "ToolContext"], Awaitable[ToolOutcome]]


@dataclass
class ToolContext:
    workspace: Path
    log: Any
    session: str
    usage: Any = None
    agent: Any = None
    config: dict = field(default_factory=dict)

    def resolve(self, path: str) -> Path:
        """Resolve a workspace-relative path, refusing escapes.

        This used to join and return without any check, which made every
        ``ctx.resolve`` caller a traversal hole. Absolute paths and ``..`` are
        now refused, as is anything inside ``.ultra/`` or ``.git/``.
        """
        return guard.contained(self.workspace, str(path), allow_internal=True)

    def resolve_any(self, path: str) -> Path:
        """Resolve without containment, for the few callers that own state."""
        target = Path(str(path))
        return target if target.is_absolute() else self.workspace / target


_REGISTRY: dict[str, tuple[ToolSpec, Handler]] = {}


_MAX_ERROR = 400


def _bounded(spec: ToolSpec, handler: Handler) -> Handler:
    """Registry boundary: a handler may raise, a tool call may not.

    Handlers validate their own arguments and return ``ToolOutcome.failure`` for
    the ordinary mistakes. This is the backstop for the rest -- an over-long
    filename, a malformed host, an unparsable number -- so a caller always gets
    an outcome and a message instead of a traceback.
    """

    @functools.wraps(handler)
    async def call(args: dict, ctx: ToolContext) -> ToolOutcome:
        # Validate here as well as in the agent/CLI paths: a handler that reaches
        # ``int(args.get(...))`` must never be handed a string it cannot parse.
        problems = validate_args(spec, args)
        if problems:
            return ToolOutcome.failure(
                f"{spec.name}: {'; '.join(problems[:4])}"[:_MAX_ERROR],
                error_kind="argument",
            )
        try:
            return await handler(args, ctx)
        except asyncio.CancelledError:
            raise
        except KeyError as exc:
            missing = exc.args[0] if exc.args else exc
            return ToolOutcome.failure(
                f"{spec.name}: missing required argument {missing!r}"[:_MAX_ERROR],
                error_kind="argument",
            )
        except ValueError as exc:
            return ToolOutcome.failure(
                f"{spec.name}: {exc}"[:_MAX_ERROR], error_kind="argument"
            )
        except (OSError, UnicodeError) as exc:
            return ToolOutcome.failure(
                f"{spec.name}: {exc}"[:_MAX_ERROR], error_kind="io"
            )
        except Exception as exc:  # noqa: BLE001 - the boundary is the point
            return ToolOutcome.failure(
                f"{spec.name} failed: {type(exc).__name__}: {exc}"[:_MAX_ERROR],
                error_kind="internal",
            )

    return call


def register(spec: ToolSpec, handler: Handler) -> None:
    if spec.side_effects not in SIDE_EFFECTS:
        raise ValueError(f"invalid side_effects {spec.side_effects!r} for {spec.name}")
    if spec.name in _REGISTRY:
        # Silently overwriting is how a tool disappears without anyone noticing.
        raise ValueError(f"tool {spec.name!r} is already registered")
    problems = _lint(spec.name, spec.parameters)
    if problems:
        raise ValueError("; ".join(problems))
    _REGISTRY[spec.name] = (spec, _bounded(spec, handler))


def tool(
    name: str,
    description: str,
    parameters: dict,
    *,
    side_effects: str = "none",
    idempotent: bool = True,
    permissions: Iterable[str] = (),
    domains: Iterable[str] = (),
    max_runtime_s: float = 60.0,
):
    """Decorator: declares a tool at import time."""

    def wrap(fn: Handler) -> Handler:
        register(
            ToolSpec(
                name=name,
                description=description,
                parameters=parameters,
                side_effects=side_effects,
                idempotent=idempotent,
                permissions=frozenset(permissions),
                domains=frozenset(domains),
                max_runtime_s=max_runtime_s,
            ),
            fn,
        )
        return fn

    return wrap


def spec_of(name: str) -> ToolSpec | None:
    entry = _REGISTRY.get(name)
    return entry[0] if entry else None


def handler_of(name: str) -> Handler | None:
    entry = _REGISTRY.get(name)
    return entry[1] if entry else None


def all_tools() -> dict[str, ToolSpec]:
    return {name: spec for name, (spec, _) in _REGISTRY.items()}


def resolve(names: Iterable[str]) -> list[ToolSpec]:
    """Expand names to specs, refusing to silently drop an unknown one."""
    out: list[ToolSpec] = []
    missing: list[str] = []
    for name in names:
        spec = spec_of(name)
        if spec is None:
            missing.append(name)
            continue
        out.append(spec)
    if missing:
        raise ValueError(
            f"unknown tools or toolsets: {', '.join(sorted(set(missing)))}"
        )
    return out


def audit() -> list[str]:
    """Startup consistency checks: every declared name exists, nothing is loose."""
    problems: list[str] = []
    named = {tool_name for group in TOOLSETS.values() for tool_name in group}
    for tool_name in sorted(named):
        if tool_name not in _REGISTRY:
            problems.append(f"toolset names {tool_name!r} but nothing registered it")
    for tool_name in sorted(_REGISTRY):
        if tool_name not in named:
            problems.append(f"tool {tool_name!r} is in no toolset")
    for group in sorted(TOOLSETS):
        for tool_name in TOOLSETS[group]:
            spec = spec_of(tool_name)
            if spec is not None and spec.max_runtime_s <= 0:
                problems.append(f"tool {tool_name!r} has no runtime budget")
    return problems


TOOLSETS: dict[str, tuple[str, ...]] = {
    "files": (
        "files.read",
        "files.write",
        "files.edit",
        "files.list",
        "files.search",
    ),
    "editor": (
        "files.view",
        "files.create",
        "files.insert",
        "files.replace_all",
        "files.undo",
    ),
    "shell": ("shell.run", "python.run"),
    "web": (
        "http.fetch",
        "web.search",
        "web.extract",
        "web.crawl",
        "web.search_multi",
    ),
    "data": ("data.profile", "data.query", "chart.render"),
    "plan": ("plan.write", "plan.check"),
    "human": ("ask.human",),
    "mcp": ("mcp.list", "mcp.call"),
    "toolbox": ("tool.search",),
    "llm": ("llm.complete",),
    "text": ("text.ops",),
    "native": ("native.status", "native.bench"),
    "memory": ("memory.remember", "memory.recall"),
    "agents": ("agent.spawn",),
    "host": (
        "sys.info",
        "sys.disk",
        "sys.processes",
        "sys.services",
        "sys.env",
        "hw.list",
        "hw.sensor",
        "hw.gpio",
        "hw.serial",
        "hw.serial_read",
        "hw.serial_write",
        "hw.i2c",
        "hw.usb",
        "hw.block",
        "hw.spi",
        "hw.spi_xfer",
        "hw.pwm",
        "hw.pwm_set",
        "hw.watchdog",
        "hw.iio",
        "net.ports",
        "net.dns",
        "net.probe",
        "apps.list",
        "pkg.query",
        "headless.start",
        "headless.status",
        "headless.log",
        "headless.stop",
        "screen.capture",
    ),
    "vision": ("image.info", "image.diff", "image.ocr", "image.thumb"),
    "camera": ("cam.list", "cam.grab", "cam.watch"),
    "supervise": (
        "supervise.start",
        "supervise.status",
        "supervise.sweep",
        "supervise.stop",
    ),
    "voice": ("voice.status", "voice.speak", "voice.listen"),
    "shape": ("shape.info", "shape.build", "shape.export"),
    "gesture": ("gesture.watch",),
    "actions": ("action.bind", "action.list", "action.fire", "action.unbind"),
    "schedule": ("schedule.add", "schedule.list", "schedule.cancel", "schedule.tick"),
    "monitor": ("monitor.status", "monitor.watch"),
    "terminal": (
        "term.open",
        "term.run",
        "term.write",
        "term.read",
        "term.list",
        "term.close",
    ),
    "ssh": ("ssh.hosts", "ssh.run", "ssh.open", "ssh.copy"),
    "gateway": (
        "gateway.list",
        "gateway.add",
        "gateway.remove",
        "gateway.send",
        "gateway.poll",
        "gateway.status",
    ),
    "watchdog": (
        "provider.add",
        "provider.list",
        "provider.status",
        "provider.probe",
        "provider.topup",
        "provider.probe_all",
        "provider.remove",
        "degraded.status",
        "watchdog.tick",
        "watchdog.status",
    ),
    "queue": (
        "queue.push",
        "queue.list",
        "queue.show",
        "queue.next",
        "queue.complete",
        "queue.fail",
        "queue.drop",
        "queue.drain",
    ),
    "notify": (
        "notify.status",
        "notify.config",
        "notify.send",
        "notify.approve",
        "channel.bind",
        "channel.status",
        "channel.confirm",
    ),
    "tier": (
        "tier.route",
        "tier.status",
        "tier.log",
        "tier.tune",
        "tier.project",
    ),
    "design": (
        "design.deps",
        "design.diagram",
        "design.erd",
        "design.schema",
        "design.api",
    ),
    "decide": ("decision.decide", "decision.status"),
    "guard": ("guard.check", "guard.rules"),
    "browser": (
        "browser.status",
        "browser.fetch",
        "browser.serve",
        "browser.sessions",
        "browser.stop",
        "browser.agent",
    ),
    "computer": ("computer.status", "computer.screenshot", "computer.input"),
    "vm": ("vm.status", "vm.list", "vm.start", "vm.exec", "vm.stop"),
    "phone": (
        "phone.devices",
        "phone.info",
        "phone.screenshot",
        "phone.input",
        "phone.shell",
        "phone.ui",
        "phone.pull",
        "phone.push",
    ),
    "sandbox": ("sandbox.status", "sandbox.run"),
    "swarm": ("swarm.status", "swarm.run"),
    "autopilot": (
        "autopilot.start",
        "autopilot.status",
        "autopilot.tick",
        "autopilot.stop",
        "autopilot.log",
    ),
    "flashback": (
        "flashback.list",
        "flashback.show",
        "flashback.rewind",
        "flashback.snapshot",
        "flashback.prune",
    ),
    "checkpoint": (
        "checkpoint.create",
        "checkpoint.list",
        "checkpoint.show",
        "checkpoint.restore",
        "checkpoint.prune",
        "fork.create",
        "fork.list",
        "fork.compare",
        "fork.keep",
        "fork.drop",
    ),
    "speculate": (
        "speculate.run",
        "speculate.show",
        "speculate.apply",
        "speculate.discard",
        "speculate.list",
    ),
    "skills": (
        "skill.distill",
        "skill.list",
        "skill.recall",
        "skill.show",
        "skill.eval",
        "skill.run",
        "skill.forget",
    ),
    "needle": ("needle.status", "needle.route"),
    "kiri": (
        "kiri.status",
        "kiri.run",
        "kiri.ps",
        "kiri.logs",
        "kiri.exec",
        "kiri.compose",
        "kiri.doctor",
        "kiri.free",
    ),
    "context": (
        "context.status",
        "context.start",
        "context.stop",
        "context.compress",
        "context.search",
        "context.decompress",
    ),
    "codegraph": (
        "codegraph.status",
        "codegraph.index",
        "codegraph.explore",
        "codegraph.upgrade",
    ),
    "desktop": (
        "desktop.status",
        "desktop.permissions",
        "desktop.snapshot",
        "desktop.act",
        "desktop.find",
        "desktop.apps",
        "desktop.launch",
        "desktop.clipboard",
    ),
    "rea": ("rea.status", "rea.analyze", "rea.sessions", "rea.report", "rea.serve",
            "rea.stop"),
    "flowsint": (
        "flowsint.status",
        "flowsint.up",
        "flowsint.down",
        "flowsint.logs",
        "flowsint.investigate",
        "flowsint.enrich",
        "flowsint.graph",
    ),
    "core": ("finish",),
}


def toolset(*names: str) -> list[str]:
    """Expand named toolsets into unique tool names, preserving order."""
    seen: list[str] = []
    for name in names:
        items = TOOLSETS.get(name)
        if items is None:
            # A bare tool name is allowed; a typo is not silently discarded.
            if spec_of(name) is None:
                raise ValueError(f"unknown toolset or tool {name!r}")
            items = (name,)
        for item in items:
            if item not in seen:
                seen.append(item)
    return seen


ALL_TOOLS: tuple[str, ...] = tuple(
    dict.fromkeys([*[t for group in TOOLSETS.values() for t in group]])
)


# --------------------------------------------------------------------------- #
# Argument validation (before the gate, never inside the tool)
# --------------------------------------------------------------------------- #

_TYPE_MAP = {
    "string": str,
    "number": (int, float),
    "integer": int,
    "boolean": bool,
    "array": list,
    "object": dict,
}


def validate_args(spec: ToolSpec, args: dict) -> list[str]:
    if not isinstance(args, dict):
        return ["arguments must be a JSON object"]
    schema = spec.parameters or {}
    props = schema.get("properties", {})
    required = schema.get("required", [])
    errors: list[str] = []
    for key in required:
        if key not in args:
            errors.append(f"missing required argument {key!r}")
    for key, value in args.items():
        rule = props.get(key)
        if not rule:
            continue
        if value is None:
            # null means absent: optional arguments are cleared with null.
            if key in required:
                errors.append(f"missing required argument {key!r}")
            continue
        expected = rule.get("type")
        coerced = value
        if expected and expected in _TYPE_MAP:
            ok, coerced = _coerce(value, expected)
            if not ok:
                errors.append(f"argument {key!r} must be {expected}")
                continue
            args[key] = coerced
        if expected == "string" and "enum" in rule and value not in rule["enum"]:
            errors.append(f"argument {key!r} must be one of {rule['enum']}")
        if expected == "integer" and isinstance(rule.get("minimum"), (int, float)):
            if isinstance(coerced, int) and coerced < rule["minimum"]:
                errors.append(f"argument {key!r} must be >= {rule['minimum']}")
        if expected == "integer" and isinstance(rule.get("maximum"), (int, float)):
            if isinstance(coerced, int) and coerced > rule["maximum"]:
                errors.append(f"argument {key!r} must be <= {rule['maximum']}")
    return errors


def _coerce(value: Any, expected: str) -> tuple[bool, Any]:
    """Accept what a model actually sends: 5.0 for an integer, "true" for a bool."""
    if expected == "boolean":
        if isinstance(value, bool):
            return True, value
        if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
            return True, value.strip().lower() == "true"
        return False, value
    if expected == "integer":
        if isinstance(value, bool):
            return False, value
        if isinstance(value, int):
            return True, value
        if isinstance(value, float) and value.is_integer():
            return True, int(value)
        if isinstance(value, str) and value.strip().lstrip("+-").isdigit():
            return True, int(value.strip())
        return False, value
    if expected == "number":
        if isinstance(value, bool):
            return False, value
        if isinstance(value, (int, float)):
            return True, value
        try:
            return True, float(str(value).strip())
        except (TypeError, ValueError):
            return False, value
    if expected == "string":
        return (True, value) if isinstance(value, str) else (False, value)
    if expected == "array":
        return (True, value) if isinstance(value, list) else (False, value)
    if expected == "object":
        return (True, value) if isinstance(value, dict) else (False, value)
    return True, value


def empty_object(**props: Any) -> dict:
    """Build a schema without mutating the caller's property dicts."""
    names = list(props)
    required = [name for name in names if props[name].get("_required", True)]
    return {"type": "object", "properties": props, "required": required}
