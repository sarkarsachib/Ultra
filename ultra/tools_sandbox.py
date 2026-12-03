"""A sandbox for untrusted work: fenced runs with limits, not a promise.

``shell.run`` trusts the command because the operator asked for it. This is the
opposite: a run that is expected to be hostile or merely broken, so it gets a
private directory, a wall-clock ceiling, a CPU and memory rlimit, no network by
default and a scrubbed environment.

Two fences, picked by what the host can actually enforce:

- ``bwrap`` (bubblewrap) when it is installed: a new user/mount/pid namespace,
  the workspace mounted read-only, one writable scratch directory, ``--unshare-net``
  unless the run is allowed a network.
- ``ulimit`` in a subshell otherwise: still bounded, weaker isolation, and it
  says so.

An audit record for each run is kept under ``.ultra/sandbox`` so a later turn can
read what happened without rerunning it.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import time
from pathlib import Path

from ultra import guard, runtime
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _truncate

AREA = "sandbox"
DOMAINS = {"general", "code-dev", "data-analysis", "web"}
OBJ = {"type": "object", "properties": {}}
MAX_OUTPUT = 20_000
DEFAULT_LIMITS = {"wall_s": 60.0, "cpu_s": 30, "memory_mb": 512, "processes": 64, "file_mb": 64}


def _limits(args: dict) -> dict:
    out = dict(DEFAULT_LIMITS)
    for key, cast in (("wall_s", float), ("cpu_s", int), ("memory_mb", int)):
        if args.get(key) is not None:
            out[key] = cast(args[key])
    out["wall_s"] = min(max(out["wall_s"], 1.0), 600.0)
    out["cpu_s"] = min(max(out["cpu_s"], 1), 600)
    out["memory_mb"] = min(max(out["memory_mb"], 64), 8192)
    return out


def _scratch(ctx: ToolContext, ident: str) -> Path:
    path = runtime.folder(ctx, AREA) / "runs" / ident
    (path / "work").mkdir(parents=True, exist_ok=True)
    return path


def _bwrap(ctx: ToolContext, scratch: Path, command: str, net: bool, limits: dict) -> list[str]:
    argv = [
        "bwrap",
        "--die-with-parent",
        "--new-session",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--ro-bind", "/usr", "/usr",
        "--ro-bind", "/bin", "/bin",
        "--ro-bind-try", "/lib", "/lib",
        "--ro-bind-try", "/lib64", "/lib64",
        "--ro-bind-try", "/etc/alternatives", "/etc/alternatives",
        "--proc", "/proc",
        "--dev", "/dev",
        "--tmpfs", "/tmp",
        "--bind", str(scratch / "work"), "/work",
        "--ro-bind", str(ctx.workspace.resolve()), "/workspace",
        "--chdir", "/work",
        "--clearenv",
        "--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin",
        "--setenv", "HOME", "/work",
        "--setenv", "TMPDIR", "/tmp",
        "--setenv", "ULTRA_SANDBOX", "bwrap",
    ]
    if not net:
        argv.append("--unshare-net")
    argv += ["--", "/bin/sh", "-c", f"ulimit -t {limits['cpu_s']}; ulimit -f {limits['file_mb'] * 1024}; "
                                    f"ulimit -v {limits['memory_mb'] * 1024}; exec /bin/sh -c \"$0\"", command]
    return argv


def _fallback(command: str, limits: dict) -> list[str]:
    script = (
        f"ulimit -t {limits['cpu_s']} 2>/dev/null; "
        f"ulimit -f {limits['file_mb'] * 1024} 2>/dev/null; "
        f"ulimit -v {limits['memory_mb'] * 1024} 2>/dev/null; "
        f"exec /bin/sh -c \"$0\""
    )
    return ["/bin/sh", "-c", script, command]


@tool(
    "sandbox.status",
    "Report which sandbox fence is available: bubblewrap, or only rlimits.",
    OBJ,
    idempotent=True,
    domains=DOMAINS,
)
async def sandbox_status(args: dict, ctx: ToolContext) -> ToolOutcome:
    bwrap = shutil.which("bwrap")
    fence = "bwrap" if bwrap else ("ulimit" if Path("/bin/sh").exists() else "none")
    runs = runtime.listing(ctx, f"{AREA}/runs") if Path(ctx.workspace / ".ultra" / AREA / "runs").is_dir() else []
    data = {"fence": fence, "bwrap": bwrap or "", "limits": DEFAULT_LIMITS, "runs": len(runs)}
    if fence == "none":
        return ToolOutcome.failure("no /bin/sh: this host cannot run a sandboxed command at all", **data)
    note = ""
    if not bwrap:
        note = "; bubblewrap is not installed, so only rlimits and a private cwd apply"
    return ToolOutcome.success(f"sandbox fence: {fence}{note}", **data)


@tool(
    "sandbox.run",
    "Run a command in a fenced sandbox: private workdir, rlimits, no network unless allowed.",
    {
        "type": "object",
        "properties": {
            "command": {"type": "string"},
            "net": {"type": "boolean", "description": "allow network access", "_required": False},
            "wall_s": {"type": "number", "_required": False},
            "cpu_s": {"type": "integer", "_required": False},
            "memory_mb": {"type": "integer", "_required": False},
            "stdin": {"type": "string", "_required": False},
        },
        "required": ["command"],
    },
    side_effects="destructive",
    idempotent=False,
    permissions=("shell.exec",),
    domains=DOMAINS,
    max_runtime_s=620.0,
)
async def sandbox_run(args: dict, ctx: ToolContext) -> ToolOutcome:
    command = str(args.get("command") or "").strip()
    if not command:
        return ToolOutcome.failure("command is empty")
    limits = _limits(args)
    ident = "sb%d" % int(time.time() * 1000)
    scratch = _scratch(ctx, ident)
    bwrap = shutil.which("bwrap")
    net = bool(args.get("net"))
    if bwrap:
        argv = _bwrap(ctx, scratch, command, net, limits)
        fence = "bwrap"
    else:
        argv = _fallback(command, limits)
        fence = "ulimit"

    record: dict = {
        "id": ident,
        "fence": fence,
        "command": command,
        "net": net,
        "limits": limits,
        "work": str((scratch / "work").relative_to(ctx.workspace.resolve())),
        "started": time.time(),
    }
    started = time.time()
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(scratch / "work") if not bwrap else None,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            stdin=asyncio.subprocess.PIPE if args.get("stdin") else asyncio.subprocess.DEVNULL,
            env={} if bwrap else {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(scratch / "work")},
        )
    except OSError as exc:
        record.update(ok=False, error=str(exc), duration_s=0.0)
        _save(ctx, ident, record)
        return ToolOutcome.failure(f"cannot start the sandbox: {exc}")

    payload = str(args.get("stdin") or "").encode("utf-8") if args.get("stdin") else None
    timed_out = False
    try:
        out, _ = await asyncio.wait_for(proc.communicate(payload), timeout=limits["wall_s"])
    except asyncio.TimeoutError:
        timed_out = True
        proc.kill()
        out, _ = await proc.communicate()
    body = out.decode("utf-8", "replace") if out else ""
    duration = round(time.time() - started, 2)
    code = proc.returncode
    record.update(
        ok=not timed_out and code == 0,
        exit_code=code,
        duration_s=duration,
        timed_out=timed_out,
        output=_truncate(body, 4000),
        work_exists=(scratch / "work").exists(),
    )
    _save(ctx, ident, record)

    summary = (
        f"sandbox {ident} ({fence}) "
        + ("timed out" if timed_out else f"exit {code}")
        + f" in {duration}s"
    )
    data = {
        "id": ident,
        "fence": fence,
        "exit_code": code,
        "duration_s": duration,
        "timed_out": timed_out,
        "work": record["work"],
        "output": _truncate(body, MAX_OUTPUT),
        "net": net,
    }
    if timed_out:
        return ToolOutcome.failure(summary + f" (wall limit {limits['wall_s']:.0f}s)", **data)
    if code != 0:
        return ToolOutcome.failure(f"{summary}: {_truncate(body.strip(), 1500) or '(no output)'}", **data)
    return ToolOutcome.success(summary, **data)


def _save(ctx: ToolContext, ident: str, record: dict) -> None:
    path = runtime.folder(ctx, AREA) / f"{ident}.json"
    guard.atomic_write_text(path, json.dumps(record, default=str))
