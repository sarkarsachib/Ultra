"""A persisted task queue for work a weak model must not attempt.

Items are pushed when a provider is down or when a degraded run hits a step it
cannot do safely. Draining is explicit and capped: a renewal must not burn the
whole new allowance in one pass.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from ultra import guard

STATE = ".ultra/queue.json"
MAX_ITEMS = 500
STATUSES = ("waiting", "running", "done", "failed", "dropped")
PRIORITIES = {"high": 0, "normal": 1, "low": 2}


def _path(workspace: str | Path) -> Path:
    return Path(workspace).resolve() / STATE


def load(workspace: str | Path) -> list[dict]:
    try:
        data = json.loads(_path(workspace).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    return [row for row in data if isinstance(row, dict) and row.get("id")]


def save(workspace: str | Path, rows: list[dict]) -> None:
    path = _path(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    guard.atomic_write_text(path, json.dumps(rows, indent=2))


def push(workspace: str | Path, task: str, *, priority: str = "normal",
         needs: str = "strong", note: str = "", source: str = "") -> dict:
    task = str(task or "").strip()
    if not task:
        raise ValueError("task is empty")
    priority = str(priority or "normal").lower()
    if priority not in PRIORITIES:
        raise ValueError(f"priority must be one of {', '.join(PRIORITIES)}")
    rows = load(workspace)
    if len([row for row in rows if row.get("status") == "waiting"]) >= MAX_ITEMS:
        raise ValueError(f"queue is full ({MAX_ITEMS} waiting)")
    item = {"id": f"q-{uuid.uuid4().hex[:8]}", "task": task[:4000],
            "priority": priority, "needs": str(needs or "strong"),
            "note": str(note or "")[:500], "source": str(source or "")[:100],
            "status": "waiting", "attempts": 0, "created": time.time(),
            "started": 0.0, "finished": 0.0, "summary": "", "last_error": ""}
    rows.append(item)
    save(workspace, rows)
    return item


def listing(workspace: str | Path, status: str | None = None,
            limit: int = 50) -> list[dict]:
    rows = load(workspace)
    if status:
        rows = [row for row in rows if row.get("status") == status]
    rows.sort(key=lambda row: (PRIORITIES.get(str(row.get("priority")), 9),
                               float(row.get("created") or 0)))
    return rows[:max(1, int(limit))]


def find(workspace: str | Path, ident: str) -> dict | None:
    return next((row for row in load(workspace) if row.get("id") == ident), None)


def _update(workspace: str | Path, ident: str, **changes) -> dict | None:
    rows = load(workspace)
    found = None
    for row in rows:
        if row.get("id") == ident:
            row.update(changes)
            found = dict(row)
            break
    if found is not None:
        save(workspace, rows)
    return found


def claim_next(workspace: str | Path, needs: str = "strong") -> dict | None:
    """Take the highest-priority waiting item and mark it running."""
    rows = load(workspace)
    waiting = [row for row in rows if row.get("status") == "waiting"
               and row.get("needs") in {needs, "any"}]
    if not waiting:
        return None
    waiting.sort(key=lambda row: (PRIORITIES.get(str(row.get("priority")), 9),
                                  float(row.get("created") or 0)))
    chosen = waiting[0]
    now = time.time()
    chosen.update({"status": "running", "started": now,
                   "attempts": int(chosen.get("attempts") or 0) + 1})
    save(workspace, rows)
    return dict(chosen)


def release(workspace: str | Path, ident: str) -> dict | None:
    return _update(workspace, ident, status="waiting", started=0.0)


def complete(workspace: str | Path, ident: str, summary: str = "") -> dict | None:
    return _update(workspace, ident, status="done", summary=str(summary)[:2000],
                   finished=time.time())


def fail(workspace: str | Path, ident: str, error: str = "",
         retry: bool = True) -> dict | None:
    item = find(workspace, ident)
    if item is None:
        return None
    attempts = int(item.get("attempts") or 0)
    status = "waiting" if retry and attempts < 3 else "failed"
    return _update(workspace, ident, status=status, last_error=str(error)[:500],
                   finished=0.0 if status == "waiting" else time.time())


def drop(workspace: str | Path, ident: str) -> dict | None:
    return _update(workspace, ident, status="dropped", finished=time.time())


def waiting_count(workspace: str | Path, needs: str = "strong") -> int:
    return len([row for row in load(workspace) if row.get("status") == "waiting"
                and row.get("needs") in {needs, "any"}])


async def drain(workspace: str | Path, runner, *, max_items: int = 2,
                token_budget: int = 50_000, needs: str = "strong") -> dict:
    """Run queued tasks through ``runner(task)``, highest priority first.

    Stops when the item cap or the token budget for this drain is reached; the
    rest stay waiting. This is the spend guard: a renewal does not entitle one
    drain to the whole new allowance.
    """
    done: list[str] = []
    failed: list[str] = []
    tokens = 0
    budget_hit = False
    for _ in range(max(1, int(max_items))):
        if tokens >= max(0, int(token_budget)):
            budget_hit = True
            break
        item = claim_next(workspace, needs=needs)
        if item is None:
            break
        try:
            result = await runner(str(item["task"]))
        except Exception as exc:  # noqa: BLE001 - a failed task is queued data
            fail(workspace, item["id"], f"{type(exc).__name__}: {exc}")
            failed.append(item["id"])
            continue
        if not isinstance(result, dict):
            result = {"status": "finished", "summary": str(result or "")}
        tokens += int(result.get("tokens") or 0)
        if str(result.get("status")) in {"finished", "ok", "done"}:
            complete(workspace, item["id"], str(result.get("summary") or ""))
            done.append(item["id"])
        else:
            fail(workspace, item["id"], str(result.get("summary") or "task failed"))
            failed.append(item["id"])
    return {"done": done, "failed": failed, "tokens": tokens,
            "budget_hit": budget_hit, "waiting": waiting_count(workspace, needs)}
