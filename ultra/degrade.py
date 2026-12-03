"""The low-power ladder: strong, cheap, another provider, then a local floor.

Capability follows model strength. The local rung gets a positive allowlist of
safe tools (notes, reminders, reading, summaries, schedules) and nothing else:
no shell, no writes, no sends, no deletes. A step that needs more is queued for
the strong model instead of being attempted by a weak one.
"""

from __future__ import annotations

import asyncio
import os
import socket
import time
from pathlib import Path
from urllib.parse import urlparse

from ultra import watchdog
from ultra.models import OpenAICompatModel

TIER_ORDER = ("strong", "cheap", "alt", "local")
LOCAL_BASE = os.environ.get("ULTRA_LOCAL_BASE") or "http://127.0.0.1:11434/v1"
LOCAL_MODEL = os.environ.get("ULTRA_LOCAL_MODEL") or "qwen2.5:3b"
CAPABILITIES = ("notes, reminders, summaries, schedule lookups, file reading and "
                "simple lookups")

# A positive allowlist, not a denylist: anything unlisted stays out of reach.
RESTRICTED_TOOLS = frozenset({
    "files.read",
    "files.list",
    "files.search",
    "text.ops",
    "memory.remember",
    "memory.recall",
    "schedule.add",
    "schedule.list",
    "schedule.cancel",
    "schedule.tick",
    "ask.human",
    "web.search",
    "finish",
    "queue.push",
    "queue.list",
    "queue.show",
    "degraded.status",
    "provider.status",
    "tier.route",
    "tier.status",
    "tier.log",
    "skill.recall",
})

_LOCAL_CACHE: dict[str, tuple[float, bool]] = {}


def restricted(tier: str) -> bool:
    return str(tier or "") == "local"


def allowed(tool_name: str, tier: str) -> bool:
    """Whether a tool may run on this rung."""
    return not restricted(tier) or str(tool_name) in RESTRICTED_TOOLS


def notice(tier: str, reason: str = "") -> str:
    why = f" ({reason})" if reason else ""
    return (
        f"Degraded mode: running on the {tier} model{why}. "
        f"I can still do {CAPABILITIES}. Anything that needs the strong model "
        f"(shell, writes, sends, deletes) is queued for when it is back; I will "
        f"not attempt those with a weaker model."
    )


def local_row() -> dict:
    return {"name": "local", "tier": "local", "model": LOCAL_MODEL,
            "base_url": LOCAL_BASE, "key_env": "", "note": "local floor"}


def client(row: dict):
    """Build a client for a row, or None when the row cannot make calls."""
    if row.get("client") is not None:
        return row["client"]
    model = str(row.get("model") or "").strip()
    base_url = str(row.get("base_url") or "").strip()
    if not model:
        return None
    if not base_url:
        if str(row.get("tier") or "") != "local":
            return None
        base_url = LOCAL_BASE
    key_env = str(row.get("key_env") or "").strip()
    key = os.environ.get(key_env) if key_env else None
    try:
        return OpenAICompatModel(model=model, base_url=base_url, api_key=key)
    except ValueError:
        return None


def _local_alive(base_url: str, timeout: float = 0.25) -> bool:
    base_url = str(base_url or LOCAL_BASE)
    cached = _LOCAL_CACHE.get(base_url)
    now = time.monotonic()
    if cached and cached[0] > now:
        return cached[1]
    parsed = urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            alive = True
    except OSError:
        alive = False
    _LOCAL_CACHE[base_url] = (now + 30.0, alive)
    return alive


def floor(workspace: str | Path, now: float | None = None) -> dict | None:
    """The local rung, only if its endpoint answers. Checked lazily."""
    row = local_row()
    if watchdog.state(workspace, "local", now)["state"] != "ok":
        return None
    if not _local_alive(str(row["base_url"])):
        return None
    row["state"] = "ok"
    return row


def candidates(workspace: str | Path, primary: dict | None = None,
               extra: list[dict] | None = None,
               now: float | None = None,
               include_local: bool = True) -> list[dict]:
    """Every provider that is usable now, best rung first.

    Each row gains ``state`` and, when unusable, ``reason``. The local floor is
    always considered; if nothing answers at its address it is left out, and
    the caller reports that no model is available.
    """
    now = time.time() if now is None else float(now)
    rows: list[dict] = []
    if primary:
        rows.append(dict(primary))
    rows.extend(dict(row) for row in watchdog.rows(workspace))
    rows.extend(dict(row) for row in (extra or []))
    if include_local and not any(str(row.get("tier")) == "local" for row in rows):
        rows.append(local_row())

    seen: set[str] = set()
    out: list[dict] = []
    for row in rows:
        name = str(row.get("name") or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        row.setdefault("tier", "strong")
        state = watchdog.state(workspace, name, now)
        row["state"] = state["state"]
        if state["state"] != "ok":
            row["reason"] = f"{state['state']} until renewal/backoff"
            continue
        if row.get("client") is None and client(row) is None:
            row["reason"] = "no model or base_url configured"
            continue
        if str(row.get("tier")) == "local" and row.get("client") is None:
            if not _local_alive(str(row.get("base_url") or LOCAL_BASE)):
                row["reason"] = f"no local model at {row.get('base_url') or LOCAL_BASE}"
                continue
        out.append(row)
    out.sort(key=lambda row: TIER_ORDER.index(str(row.get("tier")))
             if str(row.get("tier")) in TIER_ORDER else len(TIER_ORDER))
    return out


async def probe(row: dict, timeout: float = 20.0) -> tuple[bool, str]:
    """One-token health probe. Any answer counts; an exception does not."""
    model = client(row)
    if model is None:
        return False, "no model or base_url configured"
    try:
        reply = await asyncio.wait_for(
            model.complete([{"role": "user", "content": "ping"}], (),
                           "Reply with the single word: ok"),
            timeout=timeout)
    except Exception as exc:  # noqa: BLE001 - a failed probe is data
        return False, f"{type(exc).__name__}: {exc}"
    return bool((reply.content or "").strip()), "answered"


async def tick(workspace: str | Path, now: float | None = None,
               limit: int = 3) -> dict:
    """Probe providers whose renewal time has passed; promote the ones that answer."""
    now = time.time() if now is None else float(now)
    promoted: list[str] = []
    failed: list[str] = []
    due = 0
    for row in watchdog.rows(workspace):
        name = str(row["name"])
        state = watchdog.state(workspace, name, now)
        if state["state"] != "due":
            continue
        due += 1
        if len(promoted) + len(failed) >= max(1, limit):
            continue
        ok, detail = await probe(row)
        if ok:
            watchdog.note_success(workspace, name, now)
            promoted.append(name)
        else:
            watchdog.note_failure(workspace, name, RuntimeError(detail), now)
            failed.append(name)
    return {"promoted": promoted, "failed": failed,
            "due_remaining": max(0, due - len(promoted) - len(failed))}


def mode(workspace: str | Path) -> dict:
    return dict(watchdog.load(workspace)["mode"])


def enter(workspace: str | Path, tier: str, reason: str = "",
          now: float | None = None) -> tuple[dict, bool]:
    """Record the current rung. Returns (mode, changed)."""
    now = time.time() if now is None else float(now)
    current = mode(workspace)
    if current.get("tier") == tier:
        return current, False
    data = watchdog.load(workspace)
    data["mode"] = {"tier": str(tier), "since": now, "reason": str(reason)[:300]}
    watchdog.save(workspace, data)
    return dict(data["mode"]), True


def recover(workspace: str | Path, now: float | None = None) -> tuple[dict, bool]:
    return enter(workspace, "strong", "", now)
