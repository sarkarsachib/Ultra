"""Whole-task checkpoints: files, state, memory and conversation at one step.

Flashback snapshots the files one action is about to touch; this is the other
half. A checkpoint captures everything a *task* is made of -- the workspace
files, the process and agent records under ``.ultra``, durable memory, and the
conversation position (session plus event sequence) -- so a run can be put back
exactly where it was, or continued from that point down a second path.

Blobs are content addressed and shared between checkpoints, so taking one
before every step is cheap: an unchanged file costs a manifest line, not a
copy. A fork is a checkpoint plus a private workspace materialised from it and
a new session whose event log is a re-chained prefix of the parent's. Two forks
can be run independently and the better one kept; ``keep`` copies only what a
fork changed back into the main workspace.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
import secrets
from pathlib import Path

from ultra import guard
from ultra.core import new_id
from ultra.ports import ToolContext

AREA = "checkpoints"
INDEX = "index.json"
MAX_CHECKPOINTS = 40
MAX_FILES = 4000
MAX_FILE_BYTES = 2_000_000
MAX_STATE_BYTES = 512_000
# Directories that are rebuildable or agent state: never part of a task snapshot.
SKIP_DIRS = {
    ".ultra", ".git", "node_modules", "__pycache__", ".venv", "venv", ".tox",
    "dist", "build", "target", ".next", ".mypy_cache", ".pytest_cache",
    ".ruff_cache", ".idea", ".gradle", ".cache",
}
# Agent state we must not snapshot into itself (the blob store lives there).
STATE_SKIP = {"checkpoints", "flashback"}
STATE_MAX = 400


def root(ctx: ToolContext) -> Path:
    return ctx.workspace.resolve() / ".ultra" / AREA


def blobs_root(ctx: ToolContext) -> Path:
    return root(ctx) / "blobs"


def forks_root(ctx: ToolContext) -> Path:
    return root(ctx) / "forks"


def index_path(ctx: ToolContext) -> Path:
    return root(ctx) / INDEX


# --------------------------------------------------------------------------- #
# Index
# --------------------------------------------------------------------------- #


def load(ctx: ToolContext) -> dict:
    """Read the checkpoint and fork index, recovering from a damaged file."""
    path = index_path(ctx)
    empty = {"checkpoints": [], "forks": []}
    if not path.is_file():
        return empty
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        try:
            path.replace(path.with_name(f"{INDEX}.corrupt-{int(time.time())}"))
        except OSError:
            pass
        return empty
    if not isinstance(data, dict):
        return empty
    for key in empty:
        rows = data.get(key)
        if isinstance(rows, list):
            empty[key] = [row for row in rows if isinstance(row, dict) and row.get("id")]
    return empty


def save(ctx: ToolContext, data: dict) -> None:
    root(ctx).mkdir(parents=True, exist_ok=True)
    guard.atomic_write_text(index_path(ctx), json.dumps(data, indent=2))


def find(rows: list[dict], ident: str) -> dict | None:
    """Resolve an id or unique prefix against a list of entries."""
    text = str(ident or "").strip()
    if not text:
        return None
    for row in rows:
        if str(row.get("id")) == text:
            return row
    near = [row for row in rows if str(row.get("id") or "").startswith(text)]
    return near[0] if len(near) == 1 else None


# --------------------------------------------------------------------------- #
# Blob store
# --------------------------------------------------------------------------- #


def _blob(ctx: ToolContext, digest: str) -> Path:
    text = str(digest or "").strip()
    if len(text) != 64 or any(ch not in "0123456789abcdef" for ch in text):
        return root(ctx) / "blobs" / "invalid"
    return blobs_root(ctx) / text[:2] / text


def _digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _store(ctx: ToolContext, digest: str, source: Path) -> bool:
    """Copy a file into the shared blob store; True when it was new."""
    target = _blob(ctx, digest)
    if target.is_file():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    guard.atomic_write(target, source.read_bytes())
    return True


def _gc(ctx: ToolContext) -> int:
    """Delete blobs no remaining checkpoint references."""
    data = load(ctx)
    live: set[str] = set()
    for entry in data["checkpoints"]:
        for key in ("files", "state"):
            for item in entry.get(key) or []:
                digest = str(item.get("digest") or "")
                if digest:
                    live.add(digest)
    base = blobs_root(ctx)
    if not base.is_dir():
        return 0
    freed = 0
    for path in base.rglob("*"):
        if path.is_file() and path.name not in live:
            try:
                path.unlink()
                freed += 1
            except OSError:
                continue
    return freed


# --------------------------------------------------------------------------- #
# Snapshot
# --------------------------------------------------------------------------- #


def iter_files(base: Path, paths: list[str] | None = None):
    """Every regular file under ``base``, or the ones named, in sorted order."""
    def walk(start: Path):
        try:
            if start.is_symlink():
                return
            if start.is_dir():
                for child in sorted(start.iterdir()):
                    if child.name in SKIP_DIRS:
                        continue
                    yield from walk(child)
            elif start.is_file():
                yield start
        except OSError:
            return

    seen: set[str] = set()
    roots: list[Path] = []
    if paths:
        for raw in paths:
            try:
                roots.append(guard.contained(base, raw))
            except ValueError:
                continue
    else:
        roots = [base]
    for start in roots:
        for path in walk(start):
            try:
                rel = path.relative_to(base).as_posix()
            except ValueError:
                continue
            if rel in seen:
                continue
            seen.add(rel)
            yield path


def _snapshot_files(ctx: ToolContext, paths: list[str] | None = None):
    rows: list[dict] = []
    skipped: list[str] = []
    fresh = 0
    total = 0
    files = list(iter_files(ctx.workspace.resolve(), paths))
    if len(files) > MAX_FILES:
        skipped.append(f"{len(files) - MAX_FILES} file(s) beyond the {MAX_FILES} file cap")
        files = files[:MAX_FILES]
    for target in files:
        rel = guard.relative(ctx.workspace, target)
        if guard.is_secret(target):
            skipped.append(f"{rel}: credential file, not copied")
            continue
        try:
            size = target.stat().st_size
            if size > MAX_FILE_BYTES:
                skipped.append(f"{rel}: {size} bytes, larger than {MAX_FILE_BYTES}")
                continue
            digest = _digest(target)
            created = _store(ctx, digest, target)
        except OSError as exc:
            skipped.append(f"{rel}: {exc}")
            continue
        rows.append({"path": rel, "digest": digest, "bytes": size})
        total += size
        if created:
            fresh += size
    return rows, skipped, fresh, total


def _snapshot_state(ctx: ToolContext) -> list[dict]:
    """Process records and other JSON state under ``.ultra``, minus our own."""
    base = ctx.workspace.resolve() / ".ultra"
    rows: list[dict] = []
    if not base.is_dir():
        return rows
    for path in sorted(base.rglob("*.json")):
        parts = path.relative_to(base).parts
        if not parts or parts[0] in STATE_SKIP:
            continue
        if len(rows) >= STATE_MAX:
            break
        try:
            size = path.stat().st_size
            if size > MAX_STATE_BYTES:
                continue
            digest = _digest(path)
            _store(ctx, digest, path)
        except OSError:
            continue
        rows.append({"path": ".ultra/" + path.relative_to(base).as_posix(),
                     "digest": digest, "bytes": size})
    return rows


# --------------------------------------------------------------------------- #
# Conversation
# --------------------------------------------------------------------------- #


def _events(log, session: str, upto: int = 0) -> list:
    if log is None or not session:
        return []
    try:
        events = log.read(session)
    except Exception:  # noqa: BLE001 - a missing store is not a crash
        return []
    return [ev for ev in events if not upto or ev.seq <= upto]


def seq_for_step(log, session: str, step: int) -> int:
    """The event seq of the N-th completed model step (0 means "from the top")."""
    step = int(step)
    if step <= 0:
        return 0
    count = 0
    for event in _events(log, session):
        if event.kind == "step.llm.finished":
            count += 1
            if count == step:
                return event.seq
    raise ValueError(f"session {session!r} has only {count} step(s)")


def step_at(log, session: str, seq: int) -> int:
    return sum(1 for ev in _events(log, session, seq) if ev.kind == "step.llm.finished")


# --------------------------------------------------------------------------- #
# Create / diff / restore
# --------------------------------------------------------------------------- #


def create(
    ctx: ToolContext,
    *,
    session: str = "",
    label: str = "",
    step: int | None = None,
    paths: list[str] | None = None,
    note: str = "",
) -> tuple[dict | None, str]:
    """Capture full state now (or at ``step``). Returns ``(entry, error)``."""
    log = getattr(ctx, "log", None)
    session = session or str(getattr(ctx, "session", "") or "")
    try:
        if step is not None:
            cutoff = seq_for_step(log, session, int(step))
        elif session and log is not None:
            cutoff = int(log.last_seq(session))
        else:
            cutoff = 0
    except (ValueError, AttributeError) as exc:
        return None, str(exc)

    files, skipped, fresh, total = _snapshot_files(ctx, paths)
    if paths and not files:
        return None, "; ".join(skipped) or "no files to capture"
    state = _snapshot_state(ctx)
    memory: list[dict] = []
    if log is not None:
        try:
            memory = log.snapshot_memories()
        except Exception:  # noqa: BLE001 - memory is optional
            memory = []

    data = load(ctx)
    stamp = int(time.time() * 1000)
    ident = f"cp{stamp}-{secrets.token_hex(3)}"
    while any(row.get("id") == ident for row in data["checkpoints"]):
        ident = f"cp{stamp}-{secrets.token_hex(3)}"
    entry = {
        "id": ident,
        "at": time.time(),
        "session": session,
        "step": step_at(log, session, cutoff) if session else 0,
        "events_upto": cutoff,
        "label": label,
        "note": note,
        "files": files,
        "state": state,
        "memory": memory,
        "skipped": skipped,
        "bytes": total,
        "fresh_bytes": fresh,
        "full": paths is None,
    }
    data["checkpoints"].append(entry)
    dropped = (
        data["checkpoints"][:-MAX_CHECKPOINTS]
        if len(data["checkpoints"]) > MAX_CHECKPOINTS
        else []
    )
    try:
        save(ctx, {**data, "checkpoints": data["checkpoints"][-MAX_CHECKPOINTS:]})
    except OSError as exc:
        return None, f"cannot write the checkpoint index: {exc}"
    if dropped:
        _gc(ctx)
    return entry, ""


def diff(ctx: ToolContext, entry: dict) -> list[dict]:
    """Compare a checkpoint's files with what is on disk now."""
    rows: list[dict] = []
    known: set[str] = set()
    for item in entry.get("files") or []:
        path = str(item.get("path") or "")
        known.add(path)
        try:
            target = guard.contained(ctx.workspace, path)
        except ValueError:
            rows.append({"path": path, "state": "outside"})
            continue
        if not target.is_file():
            rows.append({"path": path, "state": "missing"})
            continue
        try:
            same = _digest(target) == str(item.get("digest") or "")
            size = target.stat().st_size
        except OSError as exc:
            rows.append({"path": path, "state": "unreadable", "error": str(exc)})
            continue
        rows.append({"path": path, "state": "unchanged" if same else "changed",
                     "bytes": size, "bytes_then": item.get("bytes")})
    if entry.get("full"):
        for target in iter_files(ctx.workspace.resolve()):
            rel = guard.relative(ctx.workspace, target)
            if rel in known:
                continue
            try:
                rows.append({"path": rel, "state": "created", "bytes": target.stat().st_size})
            except OSError:
                rows.append({"path": rel, "state": "created"})
    return rows


def restore(
    ctx: ToolContext,
    entry: dict,
    *,
    files: bool = True,
    state: bool = True,
    memory: bool = True,
) -> dict:
    """Put files, agent state and memory back. The event log stays append-only."""
    restored: list[str] = []
    removed: list[str] = []
    problems: list[str] = []
    known: set[str] = set()

    if files:
        for item in entry.get("files") or []:
            path = str(item.get("path") or "")
            known.add(path)
            try:
                target = guard.contained(ctx.workspace, path)
            except ValueError:
                problems.append(f"{path}: outside the workspace")
                continue
            blob = _blob(ctx, str(item.get("digest") or ""))
            if not blob.is_file():
                problems.append(f"{path}: snapshot blob is gone")
                continue
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                guard.atomic_write(target, blob.read_bytes())
                restored.append(path)
            except OSError as exc:
                problems.append(f"{path}: {exc}")
        if entry.get("full"):
            for target in list(iter_files(ctx.workspace.resolve())):
                rel = guard.relative(ctx.workspace, target)
                if rel in known:
                    continue
                try:
                    target.unlink()
                    removed.append(rel)
                except OSError as exc:
                    problems.append(f"{rel}: {exc}")

    if state:
        base = (ctx.workspace.resolve() / ".ultra").resolve()
        for item in entry.get("state") or []:
            path = str(item.get("path") or "")
            if not path.startswith(".ultra/"):
                problems.append(f"{path}: not agent state")
                continue
            target = (ctx.workspace.resolve() / path).resolve()
            if base not in target.parents:
                problems.append(f"{path}: escapes agent state")
                continue
            blob = _blob(ctx, str(item.get("digest") or ""))
            if not blob.is_file():
                problems.append(f"{path}: state blob is gone")
                continue
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                guard.atomic_write(target, blob.read_bytes())
            except OSError as exc:
                problems.append(f"{path}: {exc}")

    memories = 0
    if memory and getattr(ctx, "log", None) is not None:
        try:
            memories = int(ctx.log.restore_memories(entry.get("memory") or []))
        except Exception as exc:  # noqa: BLE001 - a store failure is reported
            problems.append(f"memory: {exc}")

    return {"restored": restored, "removed": removed, "problems": problems,
            "memory": memories, "state": len(entry.get("state") or [])}


# --------------------------------------------------------------------------- #
# Forks
# --------------------------------------------------------------------------- #


def fork(ctx: ToolContext, entry: dict, *, label: str = "") -> tuple[dict | None, str]:
    """Materialise a private workspace from a checkpoint and branch its session."""
    data = load(ctx)
    stamp = int(time.time() * 1000)
    ident = f"fk{stamp}-{secrets.token_hex(3)}"
    while any(row.get("id") == ident for row in data["forks"]):
        ident = f"fk{stamp}-{secrets.token_hex(3)}"
    work = forks_root(ctx) / ident / "work"
    try:
        work.mkdir(parents=True, exist_ok=True)
        for item in entry.get("files") or []:
            rel = str(item.get("path") or "")
            try:
                target = guard.contained(work, rel)
            except ValueError:
                continue
            blob = _blob(ctx, str(item.get("digest") or ""))
            if not blob.is_file():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            guard.atomic_write(target, blob.read_bytes())
    except OSError as exc:
        shutil.rmtree(forks_root(ctx) / ident, ignore_errors=True)
        return None, f"cannot materialise the fork workspace: {exc}"

    session = ""
    parent = str(entry.get("session") or "")
    copied = 0
    if parent and getattr(ctx, "log", None) is not None:
        session = new_id("s")
        try:
            copied = int(ctx.log.fork_session(parent, session,
                                              int(entry.get("events_upto") or 0)))
            ctx.log.append(session, "fork.created", {
                "from": parent, "checkpoint": entry.get("id"),
                "at_step": entry.get("step"), "events": copied,
            })
        except Exception as exc:  # noqa: BLE001 - fork without history still works
            session = ""
            copied = 0
            del exc

    record = {
        "id": ident,
        "at": time.time(),
        "label": label or str(entry.get("label") or ""),
        "checkpoint": entry.get("id"),
        "parent_session": parent,
        "session": session,
        "work": str(work.relative_to(ctx.workspace.resolve())),
        "step": entry.get("step") or 0,
        "files": len(entry.get("files") or []),
        "events": copied,
    }
    data["forks"].append(record)
    try:
        save(ctx, data)
    except OSError as exc:
        shutil.rmtree(forks_root(ctx) / ident, ignore_errors=True)
        return None, f"cannot write the fork index: {exc}"
    return record, ""


def _work(ctx: ToolContext, record: dict) -> Path | None:
    raw = str(record.get("work") or "")
    if not raw:
        return None
    path = (ctx.workspace.resolve() / raw).resolve()
    base = forks_root(ctx).resolve()
    if base not in path.parents:
        return None
    return path if path.is_dir() else None


def compare(ctx: ToolContext, record: dict, entry: dict) -> dict:
    """Diff a fork's workspace against the checkpoint it was cut from."""
    work = _work(ctx, record)
    if work is None:
        return {"fork": record.get("id"), "files": [], "changed": 0,
                "error": "fork workspace is gone"}
    base = {str(item.get("path")): str(item.get("digest"))
            for item in entry.get("files") or []}
    rows: list[dict] = []
    for path, digest in base.items():
        target = work / path
        if not target.is_file():
            rows.append({"path": path, "state": "removed"})
            continue
        try:
            now = _digest(target)
            size = target.stat().st_size
        except OSError as exc:
            rows.append({"path": path, "state": "unreadable", "error": str(exc)})
            continue
        rows.append({"path": path, "state": "unchanged" if now == digest else "changed",
                     "bytes": size})
    for target in iter_files(work):
        rel = target.relative_to(work).as_posix()
        if rel in base:
            continue
        try:
            rows.append({"path": rel, "state": "added", "bytes": target.stat().st_size})
        except OSError:
            rows.append({"path": rel, "state": "added"})
    rows.sort(key=lambda row: row["path"])
    changed = [row for row in rows if row.get("state") != "unchanged"]
    return {"fork": record.get("id"), "session": record.get("session"),
            "work": record.get("work"), "files": rows, "changed": len(changed)}


def keep(ctx: ToolContext, record: dict, entry: dict,
         paths: list[str] | None = None) -> tuple[dict | None, str]:
    """Copy a fork's changed files back into the real workspace."""
    work = _work(ctx, record)
    if work is None:
        return None, "fork workspace is gone"
    wanted = {str(p) for p in paths or []}
    base = {str(item.get("path")): str(item.get("digest"))
            for item in entry.get("files") or []}
    kept: list[str] = []
    removed: list[str] = []
    problems: list[str] = []

    for target in iter_files(work):
        rel = target.relative_to(work).as_posix()
        if wanted and rel not in wanted:
            continue
        try:
            digest = _digest(target)
        except OSError as exc:
            problems.append(f"{rel}: {exc}")
            continue
        if base.get(rel) == digest:
            continue
        try:
            dest = guard.contained(ctx.workspace, rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            guard.atomic_write(dest, target.read_bytes())
            kept.append(rel)
        except (OSError, ValueError) as exc:
            problems.append(f"{rel}: {exc}")

    if not wanted:
        for rel in base:
            if (work / rel).is_file():
                continue
            try:
                dest = guard.contained(ctx.workspace, rel)
                if dest.is_file():
                    dest.unlink()
                    removed.append(rel)
            except (OSError, ValueError) as exc:
                problems.append(f"{rel}: {exc}")

    return {"kept": kept, "removed": removed, "problems": problems}, ""


def drop(ctx: ToolContext, record: dict) -> bool:
    """Remove a fork's workspace and index row."""
    base = forks_root(ctx).resolve()
    target = (ctx.workspace.resolve() / str(record.get("work") or "")).resolve()
    if base not in target.parents:
        return False
    shutil.rmtree(base / str(record.get("id")), ignore_errors=True)
    data = load(ctx)
    data["forks"] = [row for row in data["forks"] if row.get("id") != record.get("id")]
    try:
        save(ctx, data)
    except OSError:
        return False
    return True


def prune(ctx: ToolContext, keep_n: int) -> int:
    """Drop the oldest checkpoints beyond ``keep_n``; returns how many went."""
    data = load(ctx)
    rows = data["checkpoints"]
    if len(rows) <= keep_n:
        return 0
    dropped = rows[: len(rows) - keep_n]
    data["checkpoints"] = rows[len(rows) - keep_n:]
    save(ctx, data)
    _gc(ctx)
    return len(dropped)
