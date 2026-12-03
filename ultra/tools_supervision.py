"""Pull-based process supervision: declared intent, reconciled on demand.

A supervised process is a record that says how a long-lived program should run:
command, working directory, restart policy and restart ceiling. Nothing runs in
the background here. Every ``supervise.status`` or ``supervise.sweep`` call
compares the record with reality and relaunches what policy allows, with
exponential backoff. The exit status of a detached child is captured by a small
sh wrapper, so ``on-failure`` can tell a clean exit from a crash.
"""

from __future__ import annotations

import asyncio

import json
import os
import shlex
import signal
import subprocess
import time
from pathlib import Path

from ultra import guard
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _truncate

STATE = ".ultra/supervise"
POLICIES = ("never", "on-failure", "always")
OBJ = {"type": "object", "properties": {}}
NOBODY = ToolOutcome.failure


def _folder(ctx: ToolContext) -> Path:
    path = ctx.workspace.resolve() / STATE
    path.mkdir(parents=True, exist_ok=True)
    return path


def _inside(ctx: ToolContext, raw: str) -> Path | None:
    target = ctx.resolve(raw).resolve()
    root = ctx.workspace.resolve()
    return target if target == root or root in target.parents else None


def _alive(pid: int) -> bool:
    """Liveness, treating an unreaped zombie as already dead.

    A detached child is never waited on by this process, so its entry survives
    in /proc as a zombie until reaped. Reading the state field keeps ``on-failure``
    from believing a crashed process is still up.
    """
    if pid <= 0:
        return False
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    tail = stat.rpartition(")")[2].split()
    return bool(tail) and tail[0] != "Z"


def _reap(pid: int) -> None:
    """Collect a finished child we started, so it does not linger as a zombie."""
    if pid <= 0:
        return
    try:
        os.waitpid(pid, os.WNOHANG)
    except (OSError, ChildProcessError):
        pass


def _rss_mb(pid: int) -> int:
    try:
        pages = int(Path(f"/proc/{pid}/statm").read_text().split()[1])
    except (OSError, IndexError, ValueError):
        return 0
    return pages * os.sysconf("SC_PAGE_SIZE") // 2**20


def _path(ctx: ToolContext, ident: str) -> Path:
    return _folder(ctx) / f"{ident}.json"


def _load(ctx: ToolContext, ident: str) -> dict | None:
    path = _path(ctx, ident)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _save(ctx: ToolContext, record: dict) -> None:
    guard.atomic_write_text(_path(ctx, str(record["id"])), json.dumps(record, indent=2))


def _exit_code(record: dict) -> int | None:
    try:
        raw = Path(str(record.get("exit_file") or "")).read_text().strip()
    except OSError:
        return None
    return int(raw) if raw.lstrip("-").isdigit() else None


def _spawn(ctx: ToolContext, record: dict) -> dict:
    folder = _folder(ctx)
    log = folder / f"{record['id']}.log"
    status = folder / f"{record['id']}.exit"
    status.unlink(missing_ok=True)
    # An EXIT trap records the status even when the child ends the shell itself
    # (``exit 3`` never reaches a trailing command), which is what makes
    # ``on-failure`` able to tell a crash from a clean exit.
    action = f'printf "%s" "$?" > {shlex.quote(str(status))}'
    wrapped = f"trap {shlex.quote(action)} EXIT\n{record['command']}\n"
    handle = open(log, "ab")
    try:
        proc = subprocess.Popen(
            ["/bin/sh", "-c", wrapped],
            cwd=str(record["cwd"]),
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=guard.safe_env(),
        )
    finally:
        handle.close()
    record.update(
        pid=proc.pid,
        pgid=os.getpgid(proc.pid),
        started=time.time(),
        log=str(log.relative_to(ctx.workspace.resolve())),
        exit_file=str(status),
        state="running",
        next_attempt=0.0,
    )
    return record


def _view(ctx: ToolContext, record: dict) -> dict:
    pid = int(record.get("pid") or 0)
    alive = _alive(pid)
    if not alive:
        _reap(pid)
    started = float(record.get("started") or 0)
    last_exit = record.get("last_exit")
    if last_exit is None:
        last_exit = _exit_code(record)
    row = dict(record)
    row.update(
        alive=alive,
        uptime_s=round(time.time() - started, 1) if alive and started else 0.0,
        rss_mb=_rss_mb(pid),
        last_exit=last_exit,
    )
    tail = _inside(ctx, str(record.get("log") or ""))
    text = ""
    if tail and tail.is_file():
        try:
            text = "\n".join(tail.read_text(errors="replace").splitlines()[-6:])
        except OSError:
            text = ""
    row["log_tail"] = _truncate(text, 2000)
    return row


def _records(ctx: ToolContext, ident: str) -> tuple[list[dict], ToolOutcome | None]:
    if ident:
        record = _load(ctx, ident)
        if record is None:
            return [], NOBODY(f"unknown supervised process {ident}")
        return [record], None
    out: list[dict] = []
    for path in sorted(_folder(ctx).glob("*.json")):
        try:
            out.append(json.loads(path.read_text()))
        except (OSError, ValueError):
            continue
    return out, None


@tool("supervise.start", "Supervise a long-lived process: detached start plus a restart policy.",
      {"type": "object", "properties": {
          "command": {"type": "string"},
          "name": {"type": "string"},
          "cwd": {"type": "string"},
          "policy": {"type": "string", "enum": list(POLICIES)},
          "max_restarts": {"type": "integer"},
          "backoff_s": {"type": "number"}},
       "required": ["command"]},
      side_effects="destructive", idempotent=False, permissions=("shell.exec",))
async def supervise_start(args: dict, ctx: ToolContext) -> ToolOutcome:
    command = str(args.get("command") or "").strip()
    if not command:
        return NOBODY("no command given")
    policy = str(args.get("policy") or "on-failure").strip().lower()
    if policy not in POLICIES:
        return NOBODY(f"policy must be one of {list(POLICIES)}")
    cwd = _inside(ctx, str(args.get("cwd") or "."))
    if cwd is None:
        return NOBODY("cwd must stay inside the workspace")
    ident = "s%d" % int(time.time() * 1000)
    record = {
        "id": ident,
        "name": str(args.get("name") or ident),
        "command": command,
        "cwd": str(cwd),
        "policy": policy,
        "max_restarts": guard.arg_int(args, "max_restarts", 3, lo=0, hi=50),
        "backoff_s": guard.arg_float(args, "backoff_s", 1.0, lo=0.1, hi=300.0),
        "restarts": 0,
        "last_exit": None,
        "stopped": False,
    }
    try:
        _spawn(ctx, record)
    except OSError as exc:
        return NOBODY(f"cannot start: {exc}")
    _save(ctx, record)
    await asyncio.sleep(0.05)
    row = _view(ctx, record)
    state = "running" if row["alive"] else "exited"
    return ToolOutcome.success(
        f"{record['name']} {state} pid {record['pid']} policy {policy}", **row)


@tool("supervise.status", "Health of supervised processes: liveness, restarts, due restarts, log tail.",
      {"type": "object", "properties": {"id": {"type": "string"}, "tail": {"type": "integer"}}})
async def supervise_status(args: dict, ctx: ToolContext) -> ToolOutcome:
    ident = str(args.get("id") or "").strip()
    records, bad = _records(ctx, ident)
    if bad:
        return bad
    if not records:
        return NOBODY("no supervised processes recorded")
    rows = [_view(ctx, record) for record in records]
    if ident:
        row = rows[0]
        state = "running" if row["alive"] else str(row.get("state") or "exited")
        return ToolOutcome.success(
            f"{row.get('name')} is {state} ({row['uptime_s']}s, "
            f"{row['restarts']} restarts)", process=row, count=1)
    up = sum(1 for row in rows if row["alive"])
    return ToolOutcome.success(f"{len(rows)} supervised, {up} running",
                               processes=rows, count=len(rows), running=up)


@tool("supervise.sweep", "Reconcile supervised processes: restart dead ones per policy with backoff.",
      {"type": "object", "properties": {"id": {"type": "string"}}},
      side_effects="destructive", idempotent=False, permissions=("shell.exec",))
async def supervise_sweep(args: dict, ctx: ToolContext) -> ToolOutcome:
    ident = str(args.get("id") or "").strip()
    records, bad = _records(ctx, ident)
    if bad:
        return bad
    if not records:
        return NOBODY("no supervised processes recorded")
    now = time.time()
    actions: list[str] = []
    restarted = failed = 0
    for record in records:
        name = str(record.get("name") or record.get("id"))
        if record.get("stopped"):
            actions.append(f"{name}: stopped by operator")
            continue
        if _alive(int(record.get("pid") or 0)):
            continue
        _reap(int(record.get("pid") or 0))
        code = _exit_code(record)
        record["last_exit"] = code
        policy = str(record.get("policy") or "on-failure")
        wanted = policy == "always" or (policy == "on-failure" and code != 0)
        if not wanted:
            record["state"] = "exited"
            _save(ctx, record)
            actions.append(f"{name}: exited {code}, policy {policy} leaves it down")
            continue
        if int(record.get("restarts") or 0) >= int(record.get("max_restarts") or 0):
            record["state"] = "failed"
            _save(ctx, record)
            failed += 1
            actions.append(f"{name}: restart ceiling reached, marked failed")
            continue
        due = float(record.get("next_attempt") or 0)
        if now < due:
            actions.append(f"{name}: restart in {round(due - now, 1)}s")
            continue
        delay = min(float(record.get("backoff_s") or 1.0)
                    * (2 ** int(record.get("restarts") or 0)), 300.0)
        record["restarts"] = int(record.get("restarts") or 0) + 1
        try:
            _spawn(ctx, record)
        except OSError as exc:
            record["state"] = "failed"
            _save(ctx, record)
            failed += 1
            actions.append(f"{name}: restart failed: {exc}")
            continue
        record["next_attempt"] = time.time() + delay
        _save(ctx, record)
        restarted += 1
        actions.append(f"{name}: restarted attempt {record['restarts']} pid {record['pid']}")
    summary = f"{len(actions)} actions ({restarted} restarted, {failed} failed)"
    return ToolOutcome.success(summary, actions=actions, restarted=restarted, failed=failed,
                              checked=len(records))


@tool("supervise.stop", "Stop a supervised process group and mark it stopped.",
      {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
      side_effects="destructive", idempotent=False, permissions=("shell.exec",))
async def supervise_stop(args: dict, ctx: ToolContext) -> ToolOutcome:
    ident = str(args.get("id") or "").strip()
    record = _load(ctx, ident)
    if record is None:
        return NOBODY(f"unknown supervised process {ident}")
    pid = int(record.get("pid") or 0)
    pgid = int(record.get("pgid") or pid)
    used = "term"
    if _alive(pid):
        try:
            os.killpg(pgid, signal.SIGTERM)
            for _ in range(20):
                if not _alive(pid):
                    break
                await asyncio.sleep(0.1)
            if _alive(pid):
                os.killpg(pgid, signal.SIGKILL)
                used = "kill"
                await asyncio.sleep(0.1)
        except OSError as exc:
            return NOBODY(f"cannot stop {ident}: {exc}")
    record["stopped"] = True
    record["state"] = "stopped"
    _save(ctx, record)
    return ToolOutcome.success(f"{record.get('name')} stopped with SIG{used.upper()}",
                               id=ident, stopped=True, signal=used, alive=_alive(pid))
