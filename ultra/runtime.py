"""Detached process records, shared by the toolsets that launch real programs.

Browser servers, virtual machines and sandboxes all need the same three moves:
start something that outlives the turn, ask whether it is still up, and stop it
by the id it was given. The record is a small JSON file under the workspace, so
a later turn (or a later process) can find what an earlier one started.

Two rules keep that safe. An identifier becomes a filename, so it is validated
once here instead of in every caller. A pid becomes a signal target, so
liveness checks the process start time as well: a recycled pid must never be
reported as "our" process, and ``stop`` must never signal a stranger.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path

from ultra import guard
from ultra.ports import ToolContext, ToolOutcome

# A process this record owns may not be pid 1 or our own group: signalling
# either takes down the machine or the agent itself.
FORBIDDEN_PIDS = {0, 1}
CAP = 5


def folder(ctx: ToolContext, area: str) -> Path:
    """The state folder for ``area``, refusing anything but a plain name path."""
    text = str(area or "").strip().strip("/")
    if not text or ".." in text.split("/") or "\\" in text or "\x00" in text:
        raise ValueError(f"invalid state area {area!r}")
    path = ctx.workspace.resolve() / ".ultra" / text
    path.mkdir(parents=True, exist_ok=True)
    return path


def _ident(ident: str) -> str:
    try:
        return guard.safe_ident(ident, what="process id")
    except ValueError as exc:
        raise ValueError(str(exc)) from None


def inside(ctx: ToolContext, raw: str) -> Path | None:
    """The contained path for ``raw``, or None when it escapes the workspace.

    Agent state is allowed: the callers writing into ``.ultra`` (screen shots,
    downloads) are the owner of that state, not a model naming a file.
    """
    try:
        return guard.contained(ctx.workspace, raw, allow_internal=True)
    except ValueError:
        return None


def _start_time(pid: int) -> str:
    """Field 22 of /proc/<pid>/stat: when the process started, in clock ticks."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return ""
    fields = stat.rpartition(")")[2].split()
    # After the comm field, field 3 is state, so starttime (22) is index 19.
    return fields[19] if len(fields) > 19 else ""


def alive(pid: int, started: str = "") -> bool:
    """Liveness that treats an unreaped zombie as dead.

    With ``started`` from the record, a recycled pid is also reported dead: the
    kernel reuses pids, and signalling a stranger's process would be worse than
    missing a restart.
    """
    if pid <= 0:
        return False
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    fields = stat.rpartition(")")[2].split()
    if not fields or fields[0] == "Z":
        return False
    if started and (fields[19] if len(fields) > 19 else "") != started:
        return False
    return True


def _reap(pid: int) -> None:
    """Collect a finished child we started, so the table does not fill up."""
    if pid <= 0:
        return
    try:
        os.waitpid(pid, os.WNOHANG)
    except (OSError, ChildProcessError):
        pass


def _save(path: Path, data: dict) -> None:
    guard.atomic_write_text(path, json.dumps(data, default=str))
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _records(ctx: ToolContext, area: str) -> list[Path]:
    return sorted(folder(ctx, area).glob("*.json"))


def _pid(meta: dict) -> int:
    """The recorded pid as an int, or 0 for a corrupt record."""
    try:
        return int(meta.get("pid") or 0)
    except (TypeError, ValueError):
        return 0


def _live(ctx: ToolContext, area: str) -> list[dict]:
    rows = []
    for path in _records(ctx, area):
        try:
            meta = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(meta, dict) and alive(_pid(meta),
                                           str(meta.get("started_ticks") or "")):
            rows.append(meta)
    return rows


def start(
    ctx: ToolContext,
    area: str,
    ident: str,
    argv: list[str],
    *,
    name: str = "",
    cwd: str | None = None,
    env: dict | None = None,
) -> ToolOutcome:
    """Launch ``argv`` in its own session with output captured to a log file.

    The child gets the allowlisted environment only: a detached process that
    outlives the turn has no business holding the agent's API keys.
    """
    try:
        ident = _ident(ident)
        spot = folder(ctx, area)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    argv = [str(item) for item in (argv or [])]
    if not argv or not argv[0].strip():
        return ToolOutcome.failure("a command is required")
    if any("\x00" in item for item in argv):
        return ToolOutcome.failure("a command argument contains a null byte")
    live = _live(ctx, area)
    if any(row.get("id") == ident for row in live):
        # Overwriting the record would orphan the process it described: the pid
        # would be gone from disk and nothing could stop it.
        return ToolOutcome.failure(
            f"{ident} is already running in {area}; stop it first")
    if len(live) >= CAP:
        return ToolOutcome.failure(
            f"{len(live)} live processes already recorded in {area}; stop one first "
            f"(cap is {CAP})")
    workdir = Path(cwd).resolve() if cwd else ctx.workspace.resolve()
    if not workdir.is_dir():
        return ToolOutcome.failure(f"working directory does not exist: {workdir}")
    log = spot / f"{ident}.log"
    try:
        handle = open(log, "ab")
    except OSError as exc:
        return ToolOutcome.failure(f"cannot open log for {ident}: {exc}")
    try:
        proc = subprocess.Popen(
            argv,
            cwd=str(workdir),
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=guard.safe_env(env),
        )
    except (OSError, ValueError) as exc:
        handle.close()
        return ToolOutcome.failure(f"cannot start {argv[0]}: {exc}")
    handle.close()
    ticks = _start_time(proc.pid)
    # start_new_session makes the child the leader of its own group, so the
    # group id is its pid. Reading the group from the live process would only
    # invite a later record to name someone else's group.
    pgid = proc.pid
    meta = {
        "id": ident,
        "name": name or ident,
        "argv": argv,
        "pid": proc.pid,
        "pgid": pgid,
        "started_ticks": ticks,
        "cwd": str(workdir),
        "log": guard.relative(ctx.workspace, log),
        "started": round(time.time(), 3),
    }
    try:
        _save(spot / f"{ident}.json", meta)
    except OSError as exc:
        # A child with no record can never be found or stopped again: kill it
        # now rather than leave an orphan behind.
        try:
            os.killpg(pgid, signal.SIGKILL)
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
        _reap(proc.pid)
        return ToolOutcome.failure(f"could not record pid {proc.pid}; it was stopped: {exc}")
    state = "running" if alive(proc.pid, ticks) else "exited"
    if state == "exited":
        _reap(proc.pid)
    return ToolOutcome.success(
        f"{meta['name']} {state} pid {proc.pid}, log {meta['log']}",
        **meta,
        state=state,
    )


def record(ctx: ToolContext, area: str, ident: str) -> tuple[dict | None, ToolOutcome | None]:
    """Load one record, refusing identifiers that could name another file."""
    try:
        path = folder(ctx, area) / f"{_ident(ident)}.json"
    except ValueError as exc:
        return None, ToolOutcome.failure(str(exc))
    if not path.is_file():
        return None, ToolOutcome.failure(f"unknown {area} process {ident!r}")
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        return None, ToolOutcome.failure(f"corrupt record for {ident}: {exc}")
    if not isinstance(data, dict):
        return None, ToolOutcome.failure(f"corrupt record for {ident}: not an object")
    return data, None


def status(ctx: ToolContext, area: str, ident: str) -> ToolOutcome:
    """Report one process: whether it is up, how big it is, and the log tail."""
    meta, bad = record(ctx, area, ident)
    if bad is not None:
        return bad
    assert meta is not None
    pid = _pid(meta)
    up = alive(pid, str(meta.get("started_ticks") or ""))
    if not up:
        _reap(pid)
    started = meta.get("started")
    uptime = 0.0
    if up and isinstance(started, (int, float)):
        uptime = max(0.0, round(time.time() - float(started), 1))
    log = ctx.workspace.resolve() / str(meta.get("log") or "")
    return ToolOutcome.success(
        f"{meta.get('name') or ident}: {'running' if up else 'stopped'} (pid {pid})",
        id=str(meta.get("id") or ident),
        name=str(meta.get("name") or ident),
        pid=pid,
        alive=up,
        uptime=uptime,
        argv=[str(item) for item in meta.get("argv") or []],
        log=str(meta.get("log") or ""),
        log_tail=guard.tail(log, lines=20) if up else guard.tail(log, lines=40),
    )


def listing(ctx: ToolContext, area: str) -> list[dict]:
    """Every live process recorded for ``area``, as plain rows for a tool result."""
    rows = []
    for meta in _live(ctx, area):
        started = meta.get("started")
        rows.append({
            "id": str(meta.get("id") or ""),
            "name": str(meta.get("name") or meta.get("id") or ""),
            "pid": _pid(meta),
            "log": str(meta.get("log") or ""),
            "started": started if isinstance(started, (int, float)) else 0,
        })
    return rows


def _signal(meta: dict, force: bool = False) -> str:
    """Signal the recorded process group, refusing targets we must not touch.

    A detached child leads its own session, so its group id is its pid. Killing
    the group is what stops the servers a wrapper script spawned as well.
    """
    pid = _pid(meta)
    # The group is derived from the pid, never trusted from the file. A
    # tampered record naming an unrelated group would otherwise turn "stop"
    # into a signal to someone else's process tree.
    pgid = pid
    if pid <= 0 or pgid in FORBIDDEN_PIDS or pgid == os.getpgrp():
        return "refused"
    try:
        os.killpg(pgid, signal.SIGKILL if force else signal.SIGTERM)
    except ProcessLookupError:
        return "gone"
    except OSError as exc:
        return f"failed: {exc}"
    return "signalled"


def _finite_wait(meta: dict, seconds: float) -> bool:
    """Poll briefly for the process to go; True once it is gone.

    Bounded on purpose: a stop that hangs is worse than a stop that reports the
    process is still winding down, and the caller gets that fact back.
    """
    pid = _pid(meta)
    ticks = str(meta.get("started_ticks") or "")
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        _reap(pid)
        if not alive(pid, ticks):
            return True
        time.sleep(0.05)
    return not alive(pid, ticks)


def stop(ctx: ToolContext, area: str, ident: str) -> ToolOutcome:
    """Terminate a recorded process group, escalating only if it ignores TERM."""
    meta, bad = record(ctx, area, ident)
    if bad is not None:
        return bad
    assert meta is not None
    pid = _pid(meta)
    if not alive(pid, str(meta.get("started_ticks") or "")):
        _reap(pid)
        return ToolOutcome.failure(f"{meta.get('name') or ident} is not running (pid {pid})")
    note = _signal(meta)
    if note.startswith("failed") or note == "refused":
        return ToolOutcome.failure(f"cannot stop {ident}: {note}")
    forced = False
    gone = _finite_wait(meta, 3.0)
    if not gone:
        forced = True
        _signal(meta, force=True)
        gone = _finite_wait(meta, 2.0)
    if gone:
        _reap(pid)
        try:
            _save(folder(ctx, area) / f"{_ident(ident)}.json",
                  {**meta, "stopped_at": round(time.time(), 3)})
        except (OSError, ValueError):
            pass
    return ToolOutcome.success(
        f"{meta.get('name') or ident} stopped (pid {pid})",
        id=str(meta.get("id") or ident),
        pid=pid,
        alive=not gone,
        forced=forced,
    )
