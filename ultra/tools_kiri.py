"""kiri: containers without Docker Desktop.

``kiri`` speaks the Docker Engine API, so it runs the images, compose files and
commands a Docker user already has -- it just does it in its own machine and
shares them over a URL. These tools prefer the ``kiri`` binary and fall back to
``docker --context kiri`` when only Docker is installed, so the same call works
on either.

The point is containers, not virtual machines: for a real kernel of its own use
the ``vm`` toolset instead.
"""

from __future__ import annotations

import shlex
import time

from ultra import external, guard, runtime
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _truncate

AREA = "kiri"
DOMAINS = {"general", "code-dev", "data-analysis"}
OBJ = {"type": "object", "properties": {}}
INSTALL = "install kiri from https://github.com/libracoder/kiri (or use Docker with `docker context create kiri ...`)"


def _base() -> list[str]:
    """``kiri`` when present, otherwise ``docker --context kiri``."""
    kiri = external.which("kiri", "KIRI_BIN")
    if kiri:
        return [kiri]
    docker = external.which("docker")
    if docker:
        return [docker, "--context", "kiri"]
    return []


def _kind() -> str:
    base = _base()
    if not base:
        return ""
    return "kiri" if base[0].endswith("kiri") else "docker+kiri-context"


@tool(
    "kiri.status",
    "Report which container backend answers (kiri, or docker against the kiri context) and its version.",
    OBJ,
    idempotent=True,
    domains=DOMAINS,
)
async def kiri_status(args: dict, ctx: ToolContext) -> ToolOutcome:
    base = _base()
    if not base:
        return ToolOutcome.failure(INSTALL, installed=False)
    code, out = await external.run([*base, "version", "--format", "{{json .}}"], timeout=30)
    if code != 0:
        code, out = await external.run([*base, "--version"], timeout=20)
    detail = _truncate(out.strip(), 400)
    if code != 0:
        return ToolOutcome.failure(
            f"kiri is installed but not answering: {detail}",
            backend=_kind(), sessions=runtime.listing(ctx, AREA),
        )
    return ToolOutcome.success(f"containers via {_kind()}: {detail}",
                               backend=_kind(), detail=detail,
                               sessions=runtime.listing(ctx, AREA))


@tool(
    "kiri.run",
    "Run a container image; returns the container id. Detached by default.",
    {
        "type": "object",
        "properties": {
            "image": {"type": "string"},
            "command": {"type": "string", "description": "command inside the container", "_required": False},
            "name": {"type": "string", "_required": False},
            "detach": {"type": "boolean", "_required": False},
            "ports": {"type": "array", "items": {"type": "string"}, "description": "host:container", "_required": False},
            "volumes": {"type": "array", "items": {"type": "string"}, "description": "host:container", "_required": False},
            "env": {"type": "object", "_required": False},
            "workdir": {"type": "string", "_required": False},
            "timeout_s": {"type": "number", "_required": False},
        },
        "required": ["image"],
    },
    side_effects="external",
    idempotent=False,
    permissions=("shell.exec", "net.out"),
    domains=DOMAINS,
    max_runtime_s=600.0,
)
async def kiri_run(args: dict, ctx: ToolContext) -> ToolOutcome:
    base = _base()
    if not base:
        return ToolOutcome.failure(INSTALL, installed=False)
    image = str(args.get("image") or "").strip()
    if not image:
        return ToolOutcome.failure("image is required")
    if image.startswith("-"):
        return ToolOutcome.failure(f"invalid image {image!r}")
    try:
        argv = [*base, "run", "--rm" if guard.arg_flag(args, "detach") is False else "-d"]
        name = str(args.get("name") or "").strip()
        if name:
            argv += ["--name", guard.safe_ident(name)]
        for port in args.get("ports") or []:
            mapped = str(port).strip()
            if mapped:
                argv += ["-p", guard.no_leading_dash(mapped, "port mapping")]
        for volume in args.get("volumes") or []:
            host, _sep, inside = str(volume).partition(":")
            if not host.strip() or not inside.strip():
                raise ValueError(
                    f"volume {volume!r} must be host:container; the host side stays "
                    "inside the workspace")
            # The host side is a workspace path: mount anything else and the
            # container can reach the whole machine through the workspace root.
            argv += ["-v", f"{guard.contained(ctx.workspace, host)}:{inside.strip()}"]
        for key, value in (args.get("env") or {}).items():
            key = guard.safe_ident(str(key), what="env var")
            if guard.is_secret(key):
                raise ValueError(
                    f"{key} looks like a credential; set it in the container's own "
                    "environment, not as a tool argument")
            argv += ["-e", f"{key}={value}"]
        if args.get("workdir"):
            argv += ["-w", str(args["workdir"])]
        argv.append(image)
        # Clamp inside the tool's own runtime budget: the dispatcher would kill
        # the call first, and a timeout larger than it can never be honoured.
        timeout = guard.arg_float(args, "timeout_s", 300.0, lo=2.0, hi=580.0)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    code, out = await external.run(argv, timeout=timeout, cwd=ctx.workspace)
    if code != 0:
        return ToolOutcome.failure(f"kiri run failed ({code}): {_truncate(out.strip(), 1500)}",
                                   exit_code=code)
    ident = out.strip().splitlines()[-1][:12] if out.strip() else ""
    return ToolOutcome.success(f"started {image} as {ident or '(no id)'}",
                               container=ident, output=_truncate(out.strip(), 1000),
                               backend=_kind())


@tool(
    "kiri.ps",
    "List containers, running by default, with their image, status and ports.",
    {"type": "object", "properties": {"all": {"type": "boolean", "_required": False}}},
    idempotent=True,
    domains=DOMAINS,
)
async def kiri_ps(args: dict, ctx: ToolContext) -> ToolOutcome:
    base = _base()
    if not base:
        return ToolOutcome.failure(INSTALL, installed=False)
    # ``-a`` belongs to ``ps``: inserting it at a fixed index broke whenever the
    # base was the longer ``docker --context kiri`` form.
    argv = [*base, "ps"]
    if guard.arg_flag(args, "all"):
        argv.append("-a")
    argv += ["--format", "{{json .}}"]
    code, out = await external.run(argv, timeout=60)
    if code != 0:
        return ToolOutcome.failure(f"kiri ps failed: {_truncate(out.strip(), 800)}", exit_code=code)
    rows = []
    for line in out.splitlines():
        parsed = external.parse_json(line)
        if isinstance(parsed, dict):
            rows.append(parsed)
    if not rows:
        return ToolOutcome.success("no containers", containers=[])
    text = "\n".join(
        f"{str(row.get('ID') or row.get('Id'))[:12]} {row.get('Image')} "
        f"{row.get('Status') or row.get('State')} {row.get('Ports') or ''} {row.get('Names') or ''}"
        for row in rows
    )
    return ToolOutcome.success(_truncate(text, 3000), containers=rows, count=len(rows))


@tool(
    "kiri.logs",
    "Read the tail of a container's logs.",
    {"type": "object", "properties": {
        "container": {"type": "string"},
        "tail": {"type": "integer", "_required": False}}},
    idempotent=True,
    domains=DOMAINS,
)
async def kiri_logs(args: dict, ctx: ToolContext) -> ToolOutcome:
    base = _base()
    if not base:
        return ToolOutcome.failure(INSTALL, installed=False)
    container = str(args.get("container") or "").strip()
    if not container:
        return ToolOutcome.failure("container is required")
    try:
        tail = guard.arg_int(args, "tail", 100, lo=1, hi=5000)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    code, out = await external.run([*base, "logs", "--tail", str(tail), container], timeout=60)
    text = _truncate(out.strip(), 6000)
    if code != 0:
        return ToolOutcome.failure(f"kiri logs failed: {text}", exit_code=code)
    return ToolOutcome.success(text or "(no output)", container=container, tail=tail)


@tool(
    "kiri.exec",
    "Run a command inside a running container and return its output.",
    {"type": "object", "properties": {
        "container": {"type": "string"},
        "command": {"type": "string"},
        "timeout_s": {"type": "number", "_required": False}}},
    side_effects="external",
    idempotent=False,
    permissions=("shell.exec",),
    domains=DOMAINS,
    max_runtime_s=300.0,
)
async def kiri_exec(args: dict, ctx: ToolContext) -> ToolOutcome:
    base = _base()
    if not base:
        return ToolOutcome.failure(INSTALL, installed=False)
    container = str(args.get("container") or "").strip()
    command = str(args.get("command") or "").strip()
    if not container or not command:
        return ToolOutcome.failure("container and command are required")
    try:
        argv = [*base, "exec", container, *shlex.split(command)]
        timeout = guard.arg_float(args, "timeout_s", 120.0, lo=1.0, hi=1800.0)
    except ValueError as exc:
        return ToolOutcome.failure(f"cannot parse command: {exc}")
    code, out = await external.run(argv, timeout=timeout)
    text = _truncate(out.strip(), 6000)
    if code != 0:
        return ToolOutcome.failure(f"exec in {container} exited {code}: {text}", exit_code=code)
    return ToolOutcome.success(text or "(no output)", container=container, exit_code=code)


@tool(
    "kiri.compose",
    "Drive a compose file with kiri: up (detached), build, ps, logs, down or pull.",
    {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["up", "build", "ps", "logs", "down", "pull", "config"]},
            "file": {"type": "string", "description": "compose file path", "_required": False},
            "service": {"type": "string", "_required": False},
            "tail": {"type": "integer", "_required": False},
        },
        "required": ["action"],
    },
    side_effects="external",
    idempotent=False,
    permissions=("shell.exec", "net.out"),
    domains=DOMAINS,
    max_runtime_s=900.0,
)
async def kiri_compose(args: dict, ctx: ToolContext) -> ToolOutcome:
    base = _base()
    if not base:
        return ToolOutcome.failure(INSTALL, installed=False)
    action = str(args.get("action") or "").strip()
    if action not in {"up", "build", "ps", "logs", "down", "pull", "config"}:
        return ToolOutcome.failure(f"unsupported compose action {action!r}")
    argv = [*base, "compose"]
    path = str(args.get("file") or "").strip()
    if path:
        # A compose file becomes host paths, images and volumes: keep it in the
        # workspace rather than letting a tool argument point anywhere.
        try:
            spot = guard.contained(ctx.workspace, path, must_exist=True)
        except ValueError as exc:
            return ToolOutcome.failure(str(exc))
        argv += ["-f", str(spot)]
    argv.append(action)
    if action == "up":
        argv.append("-d")
    if action == "logs":
        try:
            argv += ["--tail", str(guard.arg_int(args, "tail", 200, lo=1, hi=5000))]
        except ValueError as exc:
            return ToolOutcome.failure(str(exc))
    service = str(args.get("service") or "").strip()
    if service and action in {"up", "build", "ps", "logs", "down", "pull"}:
        try:
            argv.append(guard.safe_ident(service, what="service"))
        except ValueError as exc:
            return ToolOutcome.failure(str(exc))
    code, out = await external.run(argv, timeout=600, cwd=ctx.workspace)
    text = _truncate(out.strip(), 6000)
    if code != 0:
        return ToolOutcome.failure(f"compose {action} failed ({code}): {text}", exit_code=code)
    return ToolOutcome.success(text or f"compose {action} ok", action=action, exit_code=code)


@tool(
    "kiri.doctor",
    "Ask kiri to diagnose its own install, machine and networking.",
    OBJ,
    idempotent=True,
    domains=DOMAINS,
)
async def kiri_doctor(args: dict, ctx: ToolContext) -> ToolOutcome:
    base = _base()
    if not base:
        return ToolOutcome.failure(INSTALL, installed=False)
    code, out = await external.run([*base, "doctor", "--json"], timeout=120)
    parsed = external.parse_json(out)
    if code != 0 and parsed is None:
        return ToolOutcome.failure(_truncate(out.strip(), 2000), exit_code=code)
    return ToolOutcome.success(_truncate(out.strip(), 4000) or "doctor ok",
                               report=parsed, backend=_kind())


@tool(
    "kiri.free",
    "Run a one-shot container and record it as a workspace job with a log.",
    {
        "type": "object",
        "properties": {
            "image": {"type": "string"},
            "command": {"type": "string", "_required": False},
            "name": {"type": "string", "_required": False},
        },
        "required": ["image"],
    },
    side_effects="external",
    idempotent=False,
    permissions=("shell.exec",),
    domains=DOMAINS,
)
async def kiri_free(args: dict, ctx: ToolContext) -> ToolOutcome:
    base = _base()
    if not base:
        return ToolOutcome.failure(INSTALL, installed=False)
    image = str(args.get("image") or "").strip()
    if not image:
        return ToolOutcome.failure("image is required")
    if image.startswith("-"):
        return ToolOutcome.failure(f"invalid image {image!r}")
    try:
        ident = guard.safe_ident(str(args.get("name") or f"ct{int(time.time() * 1000)}"))
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    argv = [*base, "run", "--rm", image]
    command = str(args.get("command") or "").strip()
    if command:
        try:
            argv += shlex.split(command)
        except ValueError as exc:
            return ToolOutcome.failure(f"cannot parse command: {exc}")
    return runtime.start(ctx, AREA, ident, argv, name=ident, cwd=str(ctx.workspace))
