"""Speculative execution: run first in a throwaway copy, commit afterwards.

A risky command should be allowed to fail somewhere that is not the real
workspace. ``speculate.run`` copies the workspace into
``.ultra/speculate/<id>/work``, runs a shell command or a workspace tool there,
and records the exit code, output and file diff. Nothing touches the real
workspace until ``speculate.apply`` adopts the changes a human (or the agent)
decided to keep.

The overlay is a real directory copy, not a mount trick, so it works on every
host the kernel runs on. Tools with external or destructive side effects are
refused: a copy can replay a file write, it cannot replay an HTTP POST.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import secrets
import shutil
import subprocess
import time
from pathlib import Path

from ultra import checkpoint, guard
from ultra.ports import ToolContext, handler_of, spec_of

AREA = "speculate"
MAX_FILES = 4000
MAX_FILE_BYTES = 2_000_000
MAX_DIFF = 500


def root(ctx: ToolContext) -> Path:
    return ctx.workspace.resolve() / ".ultra" / AREA


def _record_path(ctx: ToolContext, ident: str) -> Path:
    return root(ctx) / f"{ident}.json"


def load(ctx: ToolContext, ident: str) -> dict | None:
    text = str(ident or "").strip()
    try:
        text = guard.safe_ident(text, what="speculation id")
    except ValueError:
        return None
    path = _record_path(ctx, text)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def listing(ctx: ToolContext, limit: int = 20) -> list[dict]:
    folder = root(ctx)
    if not folder.is_dir():
        return []
    rows: list[dict] = []
    for path in sorted(folder.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and data.get("id"):
            rows.append(data)
    return rows[-limit:]


def _save(ctx: ToolContext, record: dict) -> None:
    root(ctx).mkdir(parents=True, exist_ok=True)
    guard.atomic_write_text(_record_path(ctx, str(record["id"])),
                            json.dumps(record, indent=2, default=str))


def _digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _copy(ctx: ToolContext, work: Path) -> tuple[dict[str, dict], list[str]]:
    """Copy the tracked workspace into ``work``; returns the base manifest."""
    base: dict[str, dict] = {}
    skipped: list[str] = []
    work.mkdir(parents=True, exist_ok=True)
    total = 0
    for target in checkpoint.iter_files(ctx.workspace.resolve()):
        rel = guard.relative(ctx.workspace, target)
        try:
            size = target.stat().st_size
        except OSError as exc:
            skipped.append(f"{rel}: {exc}")
            continue
        if size > MAX_FILE_BYTES:
            skipped.append(f"{rel}: {size} bytes, too large to speculate on")
            continue
        if total + size > MAX_FILES * MAX_FILE_BYTES or len(base) >= MAX_FILES:
            skipped.append("workspace is larger than the speculation cap")
            break
        try:
            dest = work / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, dest)
            base[rel] = {"digest": _digest(target), "bytes": size}
            total += size
        except OSError as exc:
            skipped.append(f"{rel}: {exc}")
    return base, skipped


def _diff(work: Path, base: dict[str, dict]) -> list[dict]:
    rows: list[dict] = []
    seen: set[str] = set()
    for target in checkpoint.iter_files(work):
        rel = target.relative_to(work).as_posix()
        seen.add(rel)
        try:
            digest = _digest(target)
            size = target.stat().st_size
        except OSError:
            continue
        before = base.get(rel)
        if before is None:
            rows.append({"path": rel, "state": "added", "bytes": size})
        elif before.get("digest") != digest:
            rows.append({"path": rel, "state": "changed", "bytes": size})
        if len(rows) >= MAX_DIFF:
            break
    for rel in base:
        if rel not in seen:
            rows.append({"path": rel, "state": "removed"})
    rows.sort(key=lambda row: row["path"])
    return rows[:MAX_DIFF]


def _shell(work: Path, command: str, timeout: float) -> tuple[int, str, bool]:
    try:
        proc = subprocess.run(
            ["/bin/sh", "-c", command],
            cwd=str(work),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            env=guard.safe_env(),
        )
    except subprocess.TimeoutExpired as exc:
        body = (exc.output or b"").decode("utf-8", "replace")
        return 124, body, True
    except OSError as exc:
        return 127, str(exc), False
    return proc.returncode, proc.stdout.decode("utf-8", "replace"), False


async def run(
    ctx: ToolContext,
    *,
    command: str = "",
    tool: str = "",
    args: dict | None = None,
    timeout: float = 30.0,
) -> tuple[dict | None, str]:
    """Run once in an overlay and record the diff. Returns ``(record, error)``."""
    command = str(command or "").strip()
    tool = str(tool or "").strip()
    if not command and not tool:
        return None, "give a command or a tool to run"

    spec = None
    if tool:
        spec = spec_of(tool)
        if spec is None:
            return None, f"unknown tool {tool!r}"
        if spec.side_effects not in {"none", "workspace"}:
            return None, (
                f"{tool} has {spec.side_effects} side effects; an overlay copy "
                "cannot undo those, so it cannot be speculated"
            )

    stamp = int(time.time() * 1000)
    ident = f"sp{stamp}-{secrets.token_hex(3)}"
    work = root(ctx) / ident / "work"
    try:
        base, skipped = await asyncio.to_thread(_copy, ctx, work)
    except OSError as exc:
        shutil.rmtree(root(ctx) / ident, ignore_errors=True)
        return None, f"cannot build the overlay: {exc}"

    code = 0
    output = ""
    timed_out = False
    if command:
        code, output, timed_out = await asyncio.to_thread(
            _shell, work, command, max(1.0, min(timeout, 300.0)))
    else:
        assert spec is not None
        overlay = ToolContext(
            workspace=work,
            log=None,
            session=f"{getattr(ctx, 'session', '') or 'spec'}:{ident}",
            config=dict(getattr(ctx, "config", {}) or {}),
        )
        try:
            outcome = await handler_of(tool)(dict(args or {}), overlay)
        except Exception as exc:  # noqa: BLE001 - a speculative run reports failures
            outcome = None
            code, output = 1, f"{type(exc).__name__}: {exc}"
        if outcome is not None:
            code = 0 if outcome.ok else 1
            output = outcome.summary

    rows = await asyncio.to_thread(_diff, work, base)
    record = {
        "id": ident,
        "at": time.time(),
        "command": command,
        "tool": tool,
        "args": dict(args or {}),
        "exit_code": code,
        "timed_out": timed_out,
        "ok": code == 0 and not timed_out,
        "output": output[:8000],
        "files": rows,
        "changed": len(rows),
        "work": str(work.relative_to(ctx.workspace.resolve())),
        "skipped": skipped,
        "status": "open",
    }
    try:
        _save(ctx, record)
    except OSError as exc:
        return None, f"cannot record the speculation: {exc}"
    return record, ""


def apply(ctx: ToolContext, record: dict,
          paths: list[str] | None = None) -> tuple[dict | None, str]:
    """Copy the chosen diff into the real workspace."""
    work = ctx.workspace.resolve() / str(record.get("work") or "")
    if not work.is_dir():
        return None, "the overlay is gone"
    wanted = {str(p) for p in paths or []}
    kept: list[str] = []
    removed: list[str] = []
    problems: list[str] = []
    for row in record.get("files") or []:
        rel = str(row.get("path") or "")
        state = str(row.get("state") or "")
        if wanted and rel not in wanted:
            continue
        try:
            dest = guard.contained(ctx.workspace, rel)
            if state == "removed":
                if dest.is_file():
                    dest.unlink()
                    removed.append(rel)
                continue
            source = work / rel
            if not source.is_file():
                problems.append(f"{rel}: missing from the overlay")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            guard.atomic_write(dest, source.read_bytes())
            kept.append(rel)
        except (OSError, ValueError) as exc:
            problems.append(f"{rel}: {exc}")
    record["status"] = "applied"
    record["applied"] = {"kept": kept, "removed": removed, "problems": problems,
                         "at": time.time()}
    try:
        _save(ctx, record)
    except OSError as exc:
        problems.append(f"record: {exc}")
    return {"kept": kept, "removed": removed, "problems": problems}, ""


def discard(ctx: ToolContext, record: dict) -> bool:
    target = (root(ctx) / str(record.get("id") or "")).resolve()
    if root(ctx).resolve() not in target.parents:
        return False
    shutil.rmtree(target, ignore_errors=True)
    record["status"] = "discarded"
    try:
        _save(ctx, record)
    except OSError:
        return False
    return True
