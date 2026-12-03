"""agent-desktop: computer use through the accessibility tree, never pixels.

Screenshot-and-guess is a bad interface: it needs a vision model, it fails on a
window that scrolls, and it cannot tell a disabled button from an enabled one.
``agent-desktop`` instead reads the platform accessibility tree -- AT-SPI on
Linux, AX on macOS, UI Automation on Windows -- and hands back nodes with stable
``ref`` ids (``@s8f3k2p9:e8``). Acting on a ref is exact.

The loop is: ``desktop.snapshot`` to read the tree, one act tool against a ref,
then snapshot again to see what changed. A stale ref is an error
(``STALE_REF``), not a guess: re-snapshot and retry.
"""

from __future__ import annotations

import re

from ultra import external, guard
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _truncate

DOMAINS = {"general", "code-dev", "data-analysis", "research", "web"}
OBJ = {"type": "object", "properties": {}}
INSTALL = "npm install -g agent-desktop (Linux needs Ubuntu 24.04 with AT-SPI)"

ERRORS = {"STALE_REF": "the ref is out of date; call desktop.snapshot again",
          "AMBIGUOUS_TARGET": "the target matches more than one node; pass a narrower selector",
          "INVALID_ARGS": "agent-desktop rejected the arguments"}


# A ref is opaque, but it is still a positional on a CLI: keep it to the shape
# agent-desktop emits (@<token>:<token>) so a ref can never be read as a flag.
REF = re.compile(r"^@?[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")


def _ref(raw: object) -> str:
    """Validate an accessibility ref. Raises ``ValueError``."""
    text = str(raw or "").strip()
    if not text:
        raise ValueError("ref is required; read one from desktop.snapshot")
    if not REF.match(text):
        raise ValueError(
            f"invalid ref {text!r}: expected a ref from desktop.snapshot, e.g. @s8f3k2p9:e8"
        )
    return text


def _binary() -> str | None:
    return external.which("agent-desktop", "AGENT_DESKTOP_BIN")


def _envelope(code: int, out: str) -> tuple[ToolOutcome | None, dict]:
    """Turn an agent-desktop JSON envelope into ``(failure, data)``."""
    payload = external.parse_json(out)
    if isinstance(payload, dict):
        data = dict(payload)
        error = payload.get("error") or payload.get("code")
        not_ok = isinstance(payload.get("ok"), bool) and not payload.get("ok")
        # Fail closed: a non-zero exit is a failure even when the JSON body has
        # neither an "error" nor an "ok" key. Requiring an error key here made
        # a crashed helper look successful.
        if code != 0 or not_ok:
            label = (payload.get("error") or payload.get("message")
                     or f"exit {code}")
            hint = ERRORS.get(str(error), "")
            return ToolOutcome.failure(
                f"agent-desktop {label}: {hint or str(payload.get('message') or '')}"[:800],
                **data,
            ), data
        return None, data
    if code != 0:
        return ToolOutcome.failure(f"agent-desktop exited {code}: {_truncate(out.strip(), 800)}"), {}
    return None, {"output": out.strip()}


async def _call(ctx: ToolContext, args: list[str], timeout: float = 60.0) -> tuple[ToolOutcome | None, dict, str]:
    binary = _binary()
    if binary is None:
        return ToolOutcome.failure(f"agent-desktop is not installed; {INSTALL}", installed=False), {}, ""
    try:
        result = await external.run([binary, *args], timeout=timeout, cwd=ctx.workspace)
    except OSError as exc:
        return ToolOutcome.failure(f"cannot run agent-desktop: {exc}", installed=True), {}, ""
    code, out = result.code, result.display
    failure, data = _envelope(code, out)
    return failure, data, out


@tool(
    "desktop.status",
    "Report whether agent-desktop is installed, its accessibility permissions and the open windows.",
    OBJ,
    idempotent=True,
    domains=DOMAINS,
)
async def desktop_status(args: dict, ctx: ToolContext) -> ToolOutcome:
    failure, data, _out = await _call(ctx, ["status"], timeout=30)
    if failure:
        return failure
    _fail, apps, _ = await _call(ctx, ["list-apps"], timeout=30)
    names = []
    if isinstance(apps, dict):
        rows = apps.get("apps") or apps.get("data") or []
        if isinstance(rows, list):
            names = [str(row.get("name") if isinstance(row, dict) else row) for row in rows][:30]
    return ToolOutcome.success(
        f"agent-desktop ready; {len(names)} app(s) visible",
        status=data, apps=names,
    )


@tool(
    "desktop.permissions",
    "Show the accessibility permissions agent-desktop needs and how to grant them.",
    OBJ,
    idempotent=True,
    domains=DOMAINS,
)
async def desktop_permissions(args: dict, ctx: ToolContext) -> ToolOutcome:
    failure, data, out = await _call(ctx, ["permissions", "--guide"], timeout=30)
    if failure:
        return failure
    return ToolOutcome.success(_truncate(out.strip(), 3000) or "permissions ok", guide=data)


@tool(
    "desktop.snapshot",
    "Read the accessibility tree of an app or window and return its nodes with ref ids.",
    {
        "type": "object",
        "properties": {
            "app": {"type": "string", "description": "application name", "_required": False},
            "window_id": {"type": "string", "_required": False},
            "root": {"type": "string", "description": "start from this ref instead of the whole window", "_required": False},
            "skeleton": {"type": "boolean", "description": "structure only, no text values", "_required": False},
            "compact": {"type": "boolean", "_required": False},
        },
    },
    idempotent=True,
    domains=DOMAINS,
    max_runtime_s=120.0,
)
async def desktop_snapshot(args: dict, ctx: ToolContext) -> ToolOutcome:
    argv = ["snapshot"]
    try:
        app = str(args.get("app") or "").strip()
        if app:
            argv += ["--app", app]
        window_id = str(args.get("window_id") or "").strip()
        if window_id:
            argv += ["--window-id", guard.no_leading_dash(window_id, "window_id")]
        root = str(args.get("root") or "").strip()
        if root:
            argv += ["--root", _ref(root)]
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    if guard.arg_flag(args, "skeleton"):
        argv.append("--skeleton")
    if guard.arg_flag(args, "compact"):
        argv.append("--compact")
    failure, data, out = await _call(ctx, argv, timeout=90)
    if failure:
        return failure
    snapshot_id = data.get("snapshot_id") if isinstance(data, dict) else ""
    tree = data.get("tree") if isinstance(data, dict) else None
    nodes = (data.get("nodes") if isinstance(data, dict) else None) or tree or []
    count = len(nodes) if isinstance(nodes, list) else 1
    return ToolOutcome.success(
        f"snapshot {snapshot_id or '(none)'} with {count} node(s); act on a ref, then snapshot again",
        snapshot_id=snapshot_id, tree=tree, nodes=nodes,
        output=_truncate(out.strip(), 20000),
    )


@tool(
    "desktop.act",
    "Act on one accessibility ref: click, type, press a key, set a value or scroll.",
    {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["click", "type", "press", "set_value", "scroll", "focus"]},
            "ref": {"type": "string", "description": "ref from desktop.snapshot, e.g. @s8f3k2p9:e8"},
            "text": {"type": "string", "_required": False},
            "key": {"type": "string", "_required": False},
            "amount": {"type": "integer", "_required": False},
            "clear": {"type": "boolean", "_required": False},
        },
        "required": ["action", "ref"],
    },
    side_effects="external",
    idempotent=False,
    permissions=("shell.exec",),
    domains=DOMAINS,
)
async def desktop_act(args: dict, ctx: ToolContext) -> ToolOutcome:
    action = str(args.get("action") or "").strip()
    try:
        ref = _ref(args.get("ref"))
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    if action == "click":
        argv = ["click", ref]
    elif action == "type":
        text = str(args.get("text") or "")
        if not text:
            return ToolOutcome.failure("type needs text")
        argv = ["type", ref, text]
        if guard.arg_flag(args, "clear"):
            argv.append("--clear")
    elif action == "press":
        key = str(args.get("key") or "").strip()
        if not key:
            return ToolOutcome.failure("press needs a key")
        try:
            argv = ["press", ref, guard.no_leading_dash(key, "key")]
        except ValueError as exc:
            return ToolOutcome.failure(str(exc))
    elif action == "set_value":
        text = str(args.get("text") or "")
        if not text:
            return ToolOutcome.failure("set_value needs text")
        argv = ["set-value", ref, text]
    elif action == "scroll":
        try:
            amount = guard.arg_int(args, "amount", 3, lo=1, hi=200)
        except ValueError as exc:
            return ToolOutcome.failure(str(exc))
        argv = ["scroll", ref, str(amount)]
    elif action == "focus":
        argv = ["focus", ref]
    else:
        return ToolOutcome.failure(f"unsupported action {action!r}")
    failure, data, out = await _call(ctx, argv, timeout=60)
    if failure:
        return failure
    return ToolOutcome.success(f"{action} on {ref} ok; snapshot again to verify",
                               action=action, ref=ref, result=data,
                               output=_truncate(out.strip(), 2000))


@tool(
    "desktop.find",
    "Find nodes in an app by role, name or text and return their refs.",
    {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "app": {"type": "string", "_required": False},
            "role": {"type": "string", "_required": False},
        },
        "required": ["query"],
    },
    idempotent=True,
    domains=DOMAINS,
)
async def desktop_find(args: dict, ctx: ToolContext) -> ToolOutcome:
    query = str(args.get("query") or "").strip()
    if not query:
        return ToolOutcome.failure("query is required")
    try:
        argv = ["find", guard.no_leading_dash(query, "query")]
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    app = str(args.get("app") or "").strip()
    if app:
        argv += ["--app", app]
    role = str(args.get("role") or "").strip()
    if role:
        try:
            argv += ["--role", guard.safe_ident(role, what="role")]
        except ValueError as exc:
            return ToolOutcome.failure(str(exc))
    failure, data, out = await _call(ctx, argv, timeout=60)
    if failure:
        return failure
    matches = data.get("matches") if isinstance(data, dict) else None
    rows = matches if isinstance(matches, list) else []
    return ToolOutcome.success(
        f"{len(rows)} match(es) for {query!r}" if rows else f"no match for {query!r}",
        matches=rows, output=_truncate(out.strip(), 6000),
    )


@tool(
    "desktop.apps",
    "List the applications and windows agent-desktop can see.",
    {"type": "object", "properties": {"windows": {"type": "boolean", "_required": False}}},
    idempotent=True,
    domains=DOMAINS,
)
async def desktop_apps(args: dict, ctx: ToolContext) -> ToolOutcome:
    listing = "list-windows" if guard.arg_flag(args, "windows") else "list-apps"
    failure, data, out = await _call(ctx, [listing], timeout=40)
    if failure:
        return failure
    return ToolOutcome.success(_truncate(out.strip(), 6000) or "(nothing visible)", windows=data)


@tool(
    "desktop.launch",
    "Launch an application by name or path so it can be inspected.",
    {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]},
    side_effects="external",
    idempotent=False,
    permissions=("shell.exec",),
    domains=DOMAINS,
)
async def desktop_launch(args: dict, ctx: ToolContext) -> ToolOutcome:
    target = str(args.get("target") or "").strip()
    if not target:
        return ToolOutcome.failure("target is required")
    try:
        target = guard.no_leading_dash(target, "target")
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    failure, data, out = await _call(ctx, ["launch", target], timeout=60)
    if failure:
        return failure
    return ToolOutcome.success(f"launched {target}", result=data,
                               output=_truncate(out.strip(), 1000))


@tool(
    "desktop.clipboard",
    "Read or write the system clipboard through agent-desktop.",
    {"type": "object", "properties": {
        "set": {"type": "string", "_required": False}}},
    side_effects="external",
    idempotent=False,
    permissions=("shell.exec",),
    domains=DOMAINS,
)
async def desktop_clipboard(args: dict, ctx: ToolContext) -> ToolOutcome:
    text = args.get("set")
    if text is not None:
        value = str(text)
        if value.startswith("-"):
            return ToolOutcome.failure(f"invalid clipboard text {value[:40]!r}")
        failure, data, _out = await _call(ctx, ["clipboard-set", value], timeout=30)
        if failure:
            return failure
        return ToolOutcome.success(f"clipboard set ({len(value)} chars)", result=data)
    failure, data, out = await _call(ctx, ["clipboard-get"], timeout=30)
    if failure:
        return failure
    value = data.get("text") if isinstance(data, dict) else out.strip()
    return ToolOutcome.success(_truncate(str(value or ""), 4000) or "(clipboard empty)", text=value)
