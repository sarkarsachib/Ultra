"""SSH as a connector to other machines, using the system OpenSSH client.

``ssh.hosts`` reads ``~/.ssh/config`` without touching key material,
``ssh.run`` runs one remote command in batch mode, ``ssh.copy`` moves files and
``ssh.open`` hands the host to a persistent terminal session. No ssh binary or
an unreachable host is reported as exactly that, never as success.
"""

from __future__ import annotations

import asyncio
import re
import shutil
from pathlib import Path

from ultra import external, guard
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _contained, _truncate
from ultra.tools_terminal import open_session

HOST_RE = re.compile(
    r"^(?:[A-Za-z0-9_][A-Za-z0-9_.-]*@)?[A-Za-z0-9_][A-Za-z0-9_.:-]*$"
)
MAX_OUTPUT = 20_000
OBJ = {"type": "object", "properties": {}}


def _binary(name: str) -> str:
    return shutil.which(name) or ""


def _target(host: str, user: str | None) -> str:
    host = host.strip()
    if "@" in host or not user:
        return host
    return f"{user}@{host}"


def _options(batch: bool, connect: float) -> list[str]:
    return [
        "-o", f"BatchMode={'yes' if batch else 'no'}",
        "-o", f"ConnectTimeout={max(1, int(connect))}",
        "-o", "StrictHostKeyChecking=yes",
    ]


def _parse_config(path: Path) -> list[dict]:
    rows: list[dict] = []
    current: list[dict] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return rows
    for line in lines:
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        key, _, value = text.partition(" ")
        key = key.lower()
        value = value.strip()
        if key == "host":
            current = []
            for alias in value.split():
                if any(ch in alias for ch in "*?!"):
                    continue
                row = {"host": alias}
                rows.append(row)
                current.append(row)
            continue
        if key in {"hostname", "user", "port", "identityfile"} and current:
            for row in current:
                row[key] = value
    return rows


@tool("ssh.hosts", "List Host entries from ~/.ssh/config and whether ssh is installed.", OBJ)
async def ssh_hosts(args: dict, ctx: ToolContext) -> ToolOutcome:
    config = Path.home() / ".ssh" / "config"
    rows = _parse_config(config)
    ssh = _binary("ssh")
    keys = 0
    key_dir = Path.home() / ".ssh"
    if key_dir.is_dir():
        keys = sum(1 for path in key_dir.glob("id_*") if path.is_file() and not path.name.endswith(".pub"))
    lines = [f"ssh: {ssh or 'not installed'}",
             f"config: {config if config.is_file() else 'absent'}",
             f"keys: {keys}"]
    for row in rows:
        detail = " ".join(
            part for part in (
                f"hostname={row.get('hostname')}" if row.get("hostname") else "",
                f"user={row.get('user')}" if row.get("user") else "",
                f"port={row.get('port')}" if row.get("port") else "",
            ) if part
        )
        lines.append(f"- {row['host']} {detail}".rstrip())
    return ToolOutcome.success("\n".join(lines), hosts=rows, count=len(rows),
                               ssh=ssh, config=str(config), keys=keys)


def _prepare(args: dict) -> tuple[list[str] | None, str | None, ToolOutcome | None]:
    """Build the ssh argv, or return the failure explaining what is missing."""
    host = str(args.get("host") or "").strip()
    if not HOST_RE.match(host) or host.startswith("-"):
        return None, None, ToolOutcome.failure(
            f"invalid host {host!r}: use user@name, an IP or a Host alias")
    binary = _binary("ssh")
    if not binary:
        return None, None, ToolOutcome.failure("ssh is not installed (no ssh binary on PATH)")
    command = str(args.get("command") or "").strip()
    if not command:
        return None, None, ToolOutcome.failure("no remote command given")
    try:
        connect = guard.arg_float(args, "connect_timeout", 10.0, lo=1.0, hi=120.0)
        port = guard.arg_int(args, "port", 0, lo=0, hi=65535)
    except ValueError as exc:
        return None, None, ToolOutcome.failure(str(exc))
    argv = [binary, *_options(batch=True, connect=connect)]
    if port:
        argv += ["-p", str(port)]
    identity = str(args.get("identity") or "").strip()
    if identity:
        if not Path(identity).expanduser().is_file():
            return None, None, ToolOutcome.failure(f"identity file not found: {identity}")
        argv += ["-i", str(Path(identity).expanduser())]
    argv += [_target(host, str(args.get("user") or "").strip() or None), command]
    return argv, host, None


@tool(
    "ssh.run",
    "Run one command on a remote host with OpenSSH in batch mode and capture its output.",
    {"type": "object", "properties": {
        "host": {"type": "string"},
        "command": {"type": "string"},
        "user": {"type": "string"},
        "port": {"type": "integer"},
        "identity": {"type": "string"},
        "connect_timeout": {"type": "number"},
        "timeout": {"type": "number"}},
     "required": ["host", "command"]},
    side_effects="external",
    idempotent=False,
    permissions=("shell.exec", "net.out"),
    max_runtime_s=630.0,
)
async def ssh_run(args: dict, ctx: ToolContext) -> ToolOutcome:
    argv, host, bad = _prepare(args)
    if bad is not None:
        return bad
    assert argv is not None
    try:
        timeout = guard.arg_float(args, "timeout", 60.0, lo=5.0, hi=600.0)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    done = await external.run(argv, timeout=timeout)
    if done.timed_out:
        return ToolOutcome.failure(f"ssh {host} did not finish within {timeout:.0f}s")
    stdout = _truncate(done.out, MAX_OUTPUT)
    stderr = _truncate(done.err, 4000)
    data = {"host": host, "exit_code": done.code,
            "stdout": stdout, "stderr": stderr, "command": argv[-1]}
    if done.code != 0:
        detail = (stderr or stdout).strip() or "no diagnostic"
        return ToolOutcome.failure(
            f"ssh {host} exited {done.code}: {_truncate(detail, 600)}", **data)
    return ToolOutcome.success(
        f"ssh {host} exit 0 ({len(stdout)} chars)", **data)


@tool(
    "ssh.open",
    "Open an interactive terminal session on a remote host over ssh.",
    {"type": "object", "properties": {
        "host": {"type": "string"},
        "name": {"type": "string"},
        "user": {"type": "string"},
        "port": {"type": "integer"},
        "identity": {"type": "string"},
        "connect_timeout": {"type": "number"}},
     "required": ["host"]},
    side_effects="destructive",
    idempotent=False,
    permissions=("shell.exec", "net.out"),
)
async def ssh_open(args: dict, ctx: ToolContext) -> ToolOutcome:
    host = str(args.get("host") or "").strip()
    if not HOST_RE.match(host) or host.startswith("-"):
        return ToolOutcome.failure(f"invalid host {host!r}: use user@name, an IP or a Host alias")
    binary = _binary("ssh")
    if not binary:
        return ToolOutcome.failure("ssh is not installed (no ssh binary on PATH)")
    try:
        connect = guard.arg_float(args, "connect_timeout", 10.0, lo=1.0, hi=120.0)
        port = guard.arg_int(args, "port", 0, lo=0, hi=65535)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    argv = [binary, *_options(batch=False, connect=connect)]
    if port:
        argv += ["-p", str(port)]
    identity = str(args.get("identity") or "").strip()
    if identity:
        if not Path(identity).expanduser().is_file():
            return ToolOutcome.failure(f"identity file not found: {identity}")
        argv += ["-i", str(Path(identity).expanduser())]
    argv += [_target(host, str(args.get("user") or "").strip() or None)]
    name = str(args.get("name") or re.sub(r"[^A-Za-z0-9._-]+", "-", host))[:40] or "ssh"
    if not name[0].isalnum():
        name = "ssh-" + name.lstrip("._-")
    return await open_session(ctx, argv, name=name, cwd=str(ctx.workspace.resolve()))


@tool(
    "ssh.copy",
    "Copy a file or directory to or from a remote host with scp.",
    {"type": "object", "properties": {
        "host": {"type": "string"},
        "source": {"type": "string"},
        "dest": {"type": "string"},
        "direction": {"type": "string", "enum": ["push", "pull"]},
        "user": {"type": "string"},
        "port": {"type": "integer"},
        "recursive": {"type": "boolean"},
        "timeout": {"type": "number"}},
     "required": ["host", "source", "dest"]},
    side_effects="destructive",
    idempotent=False,
    permissions=("shell.exec", "net.out"),
    max_runtime_s=630.0,
)
async def ssh_copy(args: dict, ctx: ToolContext) -> ToolOutcome:
    host = str(args.get("host") or "").strip()
    if not HOST_RE.match(host) or host.startswith("-"):
        return ToolOutcome.failure(f"invalid host {host!r}: use user@name, an IP or a Host alias")
    direction = str(args.get("direction") or "push").strip().lower()
    if direction not in {"push", "pull"}:
        return ToolOutcome.failure("direction must be push or pull")
    binary = _binary("scp")
    if not binary:
        return ToolOutcome.failure("scp is not installed (no scp binary on PATH)")
    local_raw = str(args.get("source" if direction == "push" else "dest") or "")
    local, bad = _contained(ctx, local_raw)
    if bad is not None:
        return ToolOutcome.failure(bad.summary)
    assert local is not None
    if direction == "push" and not local.exists():
        return ToolOutcome.failure(f"source not found: {local_raw}")
    if direction == "pull":
        local.parent.mkdir(parents=True, exist_ok=True)
    target = _target(host, str(args.get("user") or "").strip() or None)
    remote = str(args.get("dest" if direction == "push" else "source"))
    argv = [binary, "-q",
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=yes"]
    if args.get("recursive"):
        argv.append("-r")
    try:
        port = guard.arg_int(args, "port", 0, lo=0, hi=65535)
        timeout = guard.arg_float(args, "timeout", 120.0, lo=5.0, hi=600.0)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    if port:
        argv += ["-P", str(port)]
    argv += ([str(local), f"{target}:{remote}"] if direction == "push"
             else [f"{target}:{remote}", str(local)])
    done = await external.run(argv, timeout=timeout)
    if done.timed_out:
        return ToolOutcome.failure(f"scp did not finish within {timeout:.0f}s")
    data = {"host": host, "direction": direction, "local": str(local),
            "remote": remote, "exit_code": done.code,
            "stderr": _truncate(done.err, 4000)}
    if done.code != 0:
        detail = (done.err or done.out or "no diagnostic").strip()
        return ToolOutcome.failure(f"scp {direction} exited {done.code}: {_truncate(detail, 600)}", **data)
    return ToolOutcome.success(f"copied {direction} to {host}: {remote}", **data)
