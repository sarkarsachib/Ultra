"""Flashback: a rewindable record of what a change touched.

An agent that rewrites the wrong file, or rewrites five things when it meant to
touch one, has no way back unless the bytes existed somewhere first. Flashback
copies each file an action is about to change into ``.ultra/flashback`` before
the action runs, keyed by the action, and can restore any one of them.

It is deliberately not a VCS: no history rewriting, no branches, no index. One
entry per action, pruned to the most recent ``MAX_ENTRIES``, with a blob per
file so a rewind is a file copy and never a merge.
"""

from __future__ import annotations

import contextlib
import json
import secrets
import shutil
import threading
import time
from pathlib import Path

from ultra import guard
from ultra.ports import ToolContext

AREA = "flashback"
MAX_ENTRIES = 200
MAX_FILE_BYTES = 2_000_000
INDEX = "index.json"


def root(ctx: ToolContext) -> Path:
    return ctx.workspace.resolve() / ".ultra" / AREA


def index_path(ctx: ToolContext) -> Path:
    return root(ctx) / INDEX


def _rows_from(data: object) -> list[dict]:
    rows = data.get("entries") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict) and str(row.get("id") or "")]


def load(ctx: ToolContext) -> list[dict]:
    """Read the index.

    A damaged index is moved aside rather than treated as empty: the blobs are
    still on disk, and overwriting the index on the next capture would throw
    away the only map to them.
    """
    path = index_path(ctx)
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        try:
            path.replace(path.with_name(f"{INDEX}.corrupt-{int(time.time())}"))
        except OSError:
            pass
        return []
    return _rows_from(data)


_INDEX_LOCK = threading.RLock()


@contextlib.contextmanager
def locked(ctx: ToolContext):
    """Serialise an index read-modify-write across threads and processes.

    Two captures at once used to load the same rows, append their own entry and
    save; the second save silently dropped the first snapshot.
    """
    with _INDEX_LOCK:
        handle = None
        try:
            root(ctx).mkdir(parents=True, exist_ok=True)
            handle = open(root(ctx) / "index.lock", "a+b")
            try:
                import fcntl  # noqa: PLC0415 - POSIX only, optional

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            except (ImportError, OSError):
                pass
        except OSError:
            handle = None
        try:
            yield
        finally:
            if handle is not None:
                try:
                    import fcntl  # noqa: PLC0415

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                except (ImportError, OSError):
                    pass
                handle.close()


def save(ctx: ToolContext, rows: list[dict]) -> None:
    """Write the index atomically: a crash must not leave half a history."""
    root(ctx).mkdir(parents=True, exist_ok=True)
    guard.atomic_write_text(index_path(ctx), json.dumps({"entries": rows}, indent=2))


def inside(ctx: ToolContext, raw: str) -> Path | None:
    """A workspace file flashback may read or restore, or None.

    Agent state is refused: a rewind must never write into ``.ultra`` itself.
    """
    try:
        return guard.contained(ctx.workspace, raw)
    except ValueError:
        return None


def rel(ctx: ToolContext, target: Path) -> str:
    return guard.relative(ctx.workspace, target)


def _blob(ctx: ToolContext, item: dict) -> Path | None:
    """The blob an item points at, only when it really is one of our blobs."""
    raw = str(item.get("blob") or "")
    if not raw:
        return None
    base = (root(ctx) / "blobs").resolve()
    try:
        path = (root(ctx) / raw).resolve()
    except (OSError, RuntimeError):
        return None
    if base not in path.parents:
        return None
    return path if path.is_file() else None


def capture(
    ctx: ToolContext,
    paths: list[str],
    *,
    session: str = "",
    tool: str = "",
    label: str = "",
    extra: dict | None = None,
) -> tuple[dict | None, str]:
    """Snapshot ``paths`` before they change. Returns ``(entry, error)``."""
    with locked(ctx):
        return _capture(ctx, paths, session=session, tool=tool, label=label,
                        extra=extra)


def _capture(
    ctx: ToolContext,
    paths: list[str],
    *,
    session: str = "",
    tool: str = "",
    label: str = "",
    extra: dict | None = None,
) -> tuple[dict | None, str]:
    recorded: list[dict] = []
    skipped: list[str] = []
    try:
        existing = {str(row.get("id")) for row in load(ctx)}
    except OSError:
        existing = set()
    stamp = int(time.time() * 1000)
    ident = f"fb{stamp}-{secrets.token_hex(3)}"
    while ident in existing:
        ident = f"fb{stamp}-{secrets.token_hex(3)}"
    spot = root(ctx) / "blobs" / ident
    for raw in paths:
        target = inside(ctx, raw)
        if target is None:
            skipped.append(f"{raw}: outside the workspace")
            continue
        if not target.is_file():
            if target.exists():
                # A directory or device is not something a rewind can restore;
                # recording it as "did not exist" would make rewind try to
                # delete it.
                skipped.append(f"{raw}: not a regular file")
            else:
                recorded.append({"path": rel(ctx, target), "existed": False,
                                 "blob": "", "bytes": 0})
            continue
        try:
            size = target.stat().st_size
        except OSError as exc:
            skipped.append(f"{raw}: {exc}")
            continue
        if size > MAX_FILE_BYTES:
            skipped.append(f"{raw}: {size} bytes, larger than {MAX_FILE_BYTES}")
            continue
        try:
            spot.mkdir(parents=True, exist_ok=True)
            blob = spot / f"f{len(recorded)}-{secrets.token_hex(2)}.bin"
            shutil.copy2(target, blob)
        except OSError as exc:
            skipped.append(f"{raw}: {exc}")
            continue
        recorded.append({"path": rel(ctx, target), "existed": True,
                         "blob": str(blob.relative_to(root(ctx))), "bytes": size})
    if not recorded:
        return None, "; ".join(skipped) or "nothing to capture"
    rows = load(ctx)
    entry = {
        # Caller extras first: an ``extra`` key must never be able to rewrite
        # the id, files or timestamp of the entry it is decorating.
        **(extra or {}),
        "id": ident,
        "at": time.time(),
        "session": session,
        "tool": tool,
        "label": label,
        "files": recorded,
        "skipped": skipped,
    }
    rows.append(entry)
    dropped = rows[:-MAX_ENTRIES] if len(rows) > MAX_ENTRIES else []
    try:
        save(ctx, rows[-MAX_ENTRIES:])
    except OSError as exc:
        shutil.rmtree(spot, ignore_errors=True)
        return None, f"cannot write the flashback index: {exc}"
    # Prune only after the index is safely written: a blob with no entry is
    # wasted space, an entry with no blob is a rewind that cannot be honoured.
    drop_blobs(ctx, dropped)
    return entry, ""


def drop_blobs(ctx: ToolContext, rows: list[dict]) -> int:
    """Delete the blob folders of removed entries; returns how many were freed."""
    base = (root(ctx) / "blobs").resolve()
    freed = 0
    for row in rows:
        ident = str(row.get("id") or "")
        try:
            ident = guard.safe_ident(ident, what="entry id")
        except ValueError:
            continue
        target = (base / ident).resolve()
        if base in target.parents and target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
            freed += 1
    return freed



def _same_bytes(left: Path, right: Path, chunk: int = 262_144) -> bool:
    """Compare two files in chunks: a diff must not load two copies in memory."""
    try:
        with open(left, "rb") as a, open(right, "rb") as b:
            while True:
                one = a.read(chunk)
                two = b.read(chunk)
                if one != two:
                    return False
                if not one:
                    return True
    except OSError:
        return False


def diff(ctx: ToolContext, entry: dict) -> list[dict]:
    """Compare the snapshot with what is on disk now."""
    rows = []
    for item in entry.get("files") or []:
        target = inside(ctx, str(item.get("path") or ""))
        if target is None:
            continue
        if not target.is_file():
            state = "missing" if item.get("existed") else "absent"
            rows.append({"path": item.get("path"), "state": state})
            continue
        if not item.get("existed"):
            rows.append({"path": item.get("path"), "state": "created"})
            continue
        blob = _blob(ctx, item)
        if blob is None:
            rows.append({"path": item.get("path"), "state": "no-blob"})
            continue
        try:
            size = target.stat().st_size
            same = size == blob.stat().st_size and _same_bytes(blob, target)
        except OSError as exc:
            rows.append({"path": item.get("path"), "state": "unreadable", "error": str(exc)})
            continue
        rows.append({"path": item.get("path"),
                     "state": "unchanged" if same else "changed",
                     "bytes_now": size})
    return rows


def rewind(ctx: ToolContext, entry: dict) -> tuple[list[str], list[str]]:
    """Restore every file in ``entry``. Returns ``(restored, problems)``."""
    restored: list[str] = []
    problems: list[str] = []
    for item in entry.get("files") or []:
        target = inside(ctx, str(item.get("path") or ""))
        if target is None:
            problems.append(f"{item.get('path')}: outside the workspace")
            continue
        if not item.get("existed"):
            try:
                if target.is_file():
                    target.unlink()
                    restored.append(f"{item['path']}: removed (did not exist before)")
            except OSError as exc:
                problems.append(f"{item.get('path')}: {exc}")
            continue
        blob = _blob(ctx, item)
        if blob is None:
            problems.append(f"{item.get('path')}: snapshot blob is gone")
            continue
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            # Restore through a copy: an interrupted rewind must not leave a
            # half-written file where the original used to be.
            guard.atomic_write(target, blob.read_bytes())
            shutil.copystat(blob, target)
            restored.append(str(item.get("path")))
        except OSError as exc:
            problems.append(f"{item.get('path')}: {exc}")
    return restored, problems
