"""Built-in terminal sessions: a real PTY behind a detached host process.

A session is a folder under ``.ultra/terminal/<name>`` holding a FIFO for input,
an append-only log for output and the pids of the host and the shell. The kernel
is pull-based, so nothing runs here between calls: ``term.run`` writes a line
and reads the log until its end marker, ``term.read`` streams what is new, and
``term.write`` types raw bytes into the running program.
"""

from __future__ import annotations

import asyncio

import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

from ultra import guard
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _truncate
from ultra.tools_supervision import _alive

STATE = ".ultra/terminal"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,39}$")
ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07")
PKG_ROOT = Path(__file__).resolve().parents[1]
MAX_OUTPUT = 60_000
OBJ = {"type": "object", "properties": {}}


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #


def _folder(ctx: ToolContext, name: str) -> Path:
    return ctx.workspace.resolve() / STATE / name


def _meta(folder: Path) -> dict | None:
    path = folder / "meta.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _save_meta(folder: Path, meta: dict) -> None:
    guard.atomic_write_text(folder / "meta.json", json.dumps(meta, indent=2))


def _int(path: Path) -> int:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError:
        return 0
    return int(raw) if raw.lstrip("-").isdigit() else 0


def _text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _clean(raw: str) -> str:
    return ANSI.sub("", raw).replace("\r", "")


def _inside(ctx: ToolContext, raw: str) -> Path | None:
    target = ctx.resolve(raw).resolve()
    root = ctx.workspace.resolve()
    return target if target == root or root in target.parents else None


def _view(folder: Path, meta: dict) -> dict:
    pid = _int(folder / "pid")
    alive = _alive(pid)
    created = float(meta.get("created") or 0)
    try:
        size = (folder / "out.log").stat().st_size
    except OSError:
        size = 0
    return {
        "name": meta.get("name") or folder.name,
        "pid": pid,
        "host_pid": _int(folder / "host.pid"),
        "alive": alive,
        "closed": bool(meta.get("closed")),
        "command": meta.get("command") or [],
        "cwd": meta.get("cwd") or "",
        "uptime_s": round(time.time() - created, 1) if alive and created else 0.0,
        "output_bytes": size,
        "exit": _text(folder / "exit").strip() or None,
    }


def _load(ctx: ToolContext, name: str) -> tuple[Path, dict] | tuple[None, None]:
    if not NAME_RE.match(name or ""):
        return None, None
    folder = _folder(ctx, name)
    meta = _meta(folder)
    return (folder, meta) if meta is not None else (None, None)


async def _write(folder: Path, data: bytes, timeout: float = 2.0) -> None:
    """Write every byte to the FIFO without blocking the event loop."""
    fifo = folder / "in.fifo"
    deadline = time.monotonic() + timeout
    while True:
        try:
            fd = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
            break
        except OSError as exc:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"the session is not reading input: {exc}") from None
            await asyncio.sleep(0.05)
    try:
        view = memoryview(data)
        while view:
            try:
                written = os.write(fd, view)
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        "the session is not reading input: its buffer is full"
                    ) from None
                await asyncio.sleep(0.02)
                continue
            if written <= 0:
                raise RuntimeError("the session closed its input while writing")
            view = view[written:]
    finally:
        os.close(fd)


def _read_from(path: Path, offset: int, cap: int = 1 << 20) -> bytes:
    """Read at most cap bytes from offset instead of loading the whole log."""
    try:
        with open(path, "rb") as handle:
            handle.seek(offset)
            return handle.read(cap)
    except OSError:
        return b""


# --------------------------------------------------------------------------- #
# Opening a session (also used by ssh.open)
# --------------------------------------------------------------------------- #


async def open_session(
    ctx: ToolContext, command: list[str], name: str = "main", cwd: str | None = None
) -> ToolOutcome:
    if os.name != "posix":
        return ToolOutcome.failure("terminal sessions need a POSIX pty; this platform has none")
    if not NAME_RE.match(name or ""):
        return ToolOutcome.failure("session name must be letters, digits, dot, dash or underscore (max 40)")
    command = [str(part) for part in command if str(part)]
    if not command:
        return ToolOutcome.failure("no command for the session")
    folder = _folder(ctx, name)
    old = _meta(folder)
    old_pid = _int(folder / "pid")
    if old is not None and old_pid and _alive(old_pid) and not old.get("closed"):
        return ToolOutcome.failure(f"session {name!r} is already running (pid {old_pid})")

    workdir = cwd or str(ctx.workspace.resolve())
    try:
        folder.mkdir(parents=True, exist_ok=True)
        for filename in ("in.fifo", "out.log", "pid", "host.pid", "exit", ".read", "host.log"):
            (folder / filename).unlink(missing_ok=True)
        os.mkfifo(folder / "in.fifo")
    except OSError as exc:
        return ToolOutcome.failure(f"cannot prepare the session folder: {exc}")

    await asyncio.to_thread(_save_meta, folder, {
        "name": name,
        "command": command,
        "cwd": workdir,
        "created": time.time(),
        "closed": False,
    })

    env = guard.safe_env()
    path = [str(PKG_ROOT)]
    if env.get("PYTHONPATH"):
        path.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(path)
    log = open(folder / "host.log", "ab")
    try:
        host = subprocess.Popen(
            [sys.executable, "-m", "ultra.termsession", str(folder)],
            cwd=workdir,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
        )
    except OSError as exc:
        return ToolOutcome.failure(f"cannot start the session host: {exc}")
    finally:
        log.close()
    await asyncio.to_thread(guard.atomic_write_text, folder / "host.pid", str(host.pid))

    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and not (folder / "pid").is_file():
        if host.poll() is not None:
            break
        await asyncio.sleep(0.05)
    pid = _int(folder / "pid")
    if not pid:
        return ToolOutcome.failure(
            "session host did not start: " + _truncate(_text(folder / "host.log"), 500)
        )
    return ToolOutcome.success(
        f"terminal {name} running pid {pid} ({command[0]})",
        session={
            "name": name,
            "pid": pid,
            "host_pid": host.pid,
            "command": command,
            "cwd": workdir,
            "path": str(folder.relative_to(ctx.workspace.resolve())),
        },
    )


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #


@tool(
    "term.open",
    "Open a persistent PTY terminal session (default shell or a given command).",
    {"type": "object", "properties": {
        "name": {"type": "string"},
        "command": {"type": "string"},
        "shell": {"type": "string"},
        "cwd": {"type": "string"}}},
    side_effects="destructive",
    idempotent=False,
    permissions=("shell.exec",),
)
async def term_open(args: dict, ctx: ToolContext) -> ToolOutcome:
    name = str(args.get("name") or "main").strip()
    cwd = _inside(ctx, str(args.get("cwd") or "."))
    if cwd is None:
        return ToolOutcome.failure("cwd must stay inside the workspace")
    raw = str(args.get("command") or "").strip()
    if raw:
        try:
            command = shlex.split(raw)
        except ValueError as exc:
            return ToolOutcome.failure(f"cannot parse command: {exc}")
    else:
        command = [str(args.get("shell") or os.environ.get("SHELL") or "/bin/sh")]
    return await open_session(ctx, command, name=name, cwd=str(cwd))


@tool(
    "term.run",
    "Run one command in a terminal session and return its output and exit code.",
    {"type": "object", "properties": {
        "name": {"type": "string"},
        "command": {"type": "string"},
        "timeout": {"type": "number"}},
     "required": ["name", "command"]},
    side_effects="destructive",
    idempotent=False,
    permissions=("shell.exec",),
    max_runtime_s=310.0,
)
async def term_run(args: dict, ctx: ToolContext) -> ToolOutcome:
    name = str(args.get("name") or "").strip()
    command = str(args.get("command") or "").strip()
    if not command:
        return ToolOutcome.failure("no command given")
    if "\n" in command or "\r" in command:
        return ToolOutcome.failure("command must be a single line; use term.write for multi-line input")
    folder, meta = _load(ctx, name)
    if folder is None:
        return ToolOutcome.failure(f"unknown terminal session {name!r}")
    if not _alive(_int(folder / "pid")):
        return ToolOutcome.failure(f"session {name!r} is not running")
    timeout = guard.arg_float(args, "timeout", 30.0, lo=1.0, hi=300.0)

    nonce = "%x" % (time.time_ns() & 0xFFFFFFFFFFFF)
    probe = folder / f"run-{nonce}.out"
    line = (
        f"{{ {command} ; }} > {shlex.quote(str(probe))} 2>&1; "
        f"code=$?; printf '\\n__ULTRA_{nonce}__BEGIN__\\n'; "
        f"cat {shlex.quote(str(probe))}; echo; "
        f"printf '__ULTRA_{nonce}__END__%s\\n' \"$code\"; "
        f"rm -f {shlex.quote(str(probe))}\n"
    )
    log = folder / "out.log"
    start = log.stat().st_size if log.is_file() else 0
    try:
        await _write(folder, line.encode("utf-8"))
    except (OSError, RuntimeError) as exc:
        return ToolOutcome.failure(f"cannot write to {name}: {exc}")

    pattern = re.compile(
        rf"__ULTRA_{nonce}__BEGIN__\r?\n(.*?)__ULTRA_{nonce}__END__(-?\d+)", re.S
    )
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        chunk = (await asyncio.to_thread(_read_from, log, start)).decode("utf-8", "replace")
        found = pattern.search(chunk)
        if found:
            body = _clean(found.group(1))
            if body.endswith("\n"):
                body = body[:-1]
            code = int(found.group(2))
            output = _truncate(body, MAX_OUTPUT)
            state = "ok" if code == 0 else f"exit {code}"
            return ToolOutcome(
                ok=code == 0,
                summary=f"{name} {state}: {_truncate(body.strip().splitlines()[-1] if body.strip() else '(no output)', 300)}",
                data={"session": name, "command": command, "output": output,
                      "exit_code": code, "alive": _alive(_int(folder / "pid"))},
                error=None if code == 0 else f"exit {code}",
                status="ok" if code == 0 else "error",
            )
        await asyncio.sleep(0.05)

    raw = await asyncio.to_thread(_read_from, log, start, 4 << 20)
    partial = _truncate(_clean(raw.decode("utf-8", "replace")), 4000)
    return ToolOutcome.failure(
        f"{name}: no completion within {timeout:.0f}s; the session is still running",
        output=partial, timed_out=True)


@tool(
    "term.write",
    "Type raw bytes into a terminal session (for prompts and interactive programs).",
    {"type": "object", "properties": {
        "name": {"type": "string"},
        "data": {"type": "string"},
        "newline": {"type": "boolean"}},
     "required": ["name", "data"]},
    side_effects="destructive",
    idempotent=False,
    permissions=("shell.exec",),
)
async def term_write(args: dict, ctx: ToolContext) -> ToolOutcome:
    name = str(args.get("name") or "").strip()
    data = str(args.get("data") or "")
    if not data:
        return ToolOutcome.failure("no data to write")
    folder, _meta_row = _load(ctx, name)
    if folder is None:
        return ToolOutcome.failure(f"unknown terminal session {name!r}")
    if not _alive(_int(folder / "pid")):
        return ToolOutcome.failure(f"session {name!r} is not running")
    payload = data + ("\n" if args.get("newline", True) else "")
    try:
        await _write(folder, payload.encode("utf-8"))
    except (OSError, RuntimeError) as exc:
        return ToolOutcome.failure(f"cannot write to {name}: {exc}")
    return ToolOutcome.success(f"wrote {len(payload)} byte(s) to {name}",
                               session=name, bytes=len(payload))


@tool(
    "term.read",
    "Read output a terminal session produced since the last read.",
    {"type": "object", "properties": {
        "name": {"type": "string"}, "chars": {"type": "integer"}},
     "required": ["name"]},
)
async def term_read(args: dict, ctx: ToolContext) -> ToolOutcome:
    name = str(args.get("name") or "").strip()
    folder, _meta_row = _load(ctx, name)
    if folder is None:
        return ToolOutcome.failure(f"unknown terminal session {name!r}")
    log = folder / "out.log"
    try:
        size = log.stat().st_size
    except OSError:
        size = 0
    cursor = folder / ".read"
    offset = _int(cursor)
    if offset > size:
        offset = 0
    try:
        chunk = (await asyncio.to_thread(log.read_bytes))[offset:]
    except OSError:
        chunk = b""
    guard.atomic_write_text(cursor, str(size))
    limit = guard.arg_int(args, "chars", 20_000, lo=200, hi=MAX_OUTPUT)
    text = _truncate(_clean(chunk.decode("utf-8", "replace")), limit)
    return ToolOutcome.success(
        f"{name}: {len(chunk)} new byte(s)" if chunk else f"{name}: nothing new",
        session=name, output=text, bytes=len(chunk),
        alive=_alive(_int(folder / "pid")))


@tool("term.list", "List terminal sessions with liveness, command and output size.", OBJ)
async def term_list(args: dict, ctx: ToolContext) -> ToolOutcome:
    root = ctx.workspace.resolve() / STATE

    def scan() -> list[dict]:
        # meta, pid and exit reads are per-session syscalls: keep them off the loop.
        found = []
        if root.is_dir():
            for folder in sorted(root.iterdir()):
                meta = _meta(folder)
                if meta is not None:
                    found.append(_view(folder, meta))
        return found

    try:
        rows = await asyncio.to_thread(scan)
    except OSError:
        rows = []
    alive = sum(1 for row in rows if row["alive"])
    return ToolOutcome.success(f"{len(rows)} session(s), {alive} running",
                               sessions=rows, count=len(rows), running=alive)


@tool(
    "term.close",
    "Close a terminal session and end its shell.",
    {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    side_effects="destructive",
    idempotent=False,
    permissions=("shell.exec",),
)
async def term_close(args: dict, ctx: ToolContext) -> ToolOutcome:
    name = str(args.get("name") or "").strip()
    folder, meta = _load(ctx, name)
    if folder is None:
        return ToolOutcome.failure(f"unknown terminal session {name!r}")
    assert meta is not None
    pid = _int(folder / "pid")
    host = _int(folder / "host.pid")
    used = "none"
    for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGKILL):
        if not _alive(pid):
            break
        try:
            os.kill(pid, sig)
        except OSError:
            break
        used = sig.name.lower().replace("sig", "")
        for _ in range(20):
            if not _alive(pid):
                break
            await asyncio.sleep(0.05)
    if _alive(host):
        try:
            os.kill(host, signal.SIGTERM)
        except OSError:
            pass
    meta["closed"] = True
    meta["closed_ts"] = time.time()
    _save_meta(folder, meta)
    (folder / "in.fifo").unlink(missing_ok=True)
    return ToolOutcome.success(f"terminal {name} closed (SIG{used.upper()})",
                               session=name, signal=used, alive=_alive(pid))
