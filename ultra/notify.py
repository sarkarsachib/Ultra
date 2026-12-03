"""Outbound messages with a draft-first default.

A weak model sending messages as the operator, unsupervised, is the riskiest
part of a degraded mode. So ``send`` drafts and queues by default. Auto-send
happens only when all three are true: auto-send is enabled, the category is
pre-approved, and the recipient is on the whitelist. Everything else waits for
an explicit ``notify.approve``.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from ultra import guard

STATE = ".ultra/notify.json"
CATEGORIES = ("status", "running_late", "reminder", "summary", "custom")
MAX_DRAFTS = 200


def _path(workspace: str | Path) -> Path:
    return Path(workspace).resolve() / STATE


def _blank() -> dict:
    return {"connector": "", "chat": "", "autosend": False, "whitelist": [],
            "categories": [], "drafts": []}


def load(workspace: str | Path) -> dict:
    try:
        data = json.loads(_path(workspace).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    out = _blank()
    out.update({key: data.get(key) for key in out if key in data})
    out["autosend"] = bool(out.get("autosend"))
    out["whitelist"] = [str(item) for item in out.get("whitelist") or []]
    out["categories"] = [str(item) for item in out.get("categories") or []]
    out["drafts"] = [row for row in out.get("drafts") or [] if isinstance(row, dict)]
    return out


def save(workspace: str | Path, data: dict) -> None:
    path = _path(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    guard.atomic_write_text(path, json.dumps(data, indent=2, sort_keys=True))


def configure(workspace: str | Path, *, connector: str | None = None,
              chat: str | None = None, autosend: bool | None = None,
              whitelist: list[str] | None = None,
              categories: list[str] | None = None) -> dict:
    data = load(workspace)
    if connector is not None:
        data["connector"] = str(connector).strip()
    if chat is not None:
        data["chat"] = str(chat).strip()
    if autosend is not None:
        data["autosend"] = bool(autosend)
    if whitelist is not None:
        data["whitelist"] = [str(item).strip() for item in whitelist if str(item).strip()]
    if categories is not None:
        bad = [item for item in categories if item not in CATEGORIES]
        if bad:
            raise ValueError(f"unknown categor(y/ies): {', '.join(bad)}")
        data["categories"] = list(dict.fromkeys(categories))
    save(workspace, data)
    return data


def can_autosend(workspace: str | Path, category: str, recipient: str) -> bool:
    data = load(workspace)
    return (data["autosend"]
            and str(category) in data["categories"]
            and bool(str(recipient or "").strip())
            and str(recipient) in data["whitelist"])


def draft(workspace: str | Path, text: str, *, category: str = "custom",
          recipient: str = "", connector: str = "") -> dict:
    text = str(text or "").strip()
    if not text:
        raise ValueError("text is empty")
    if category not in CATEGORIES:
        raise ValueError(f"category must be one of {', '.join(CATEGORIES)}")
    data = load(workspace)
    item = {"id": f"n-{uuid.uuid4().hex[:8]}", "text": text[:4000],
            "category": category, "recipient": str(recipient or data["chat"]),
            "connector": str(connector or data["connector"]),
            "status": "queued", "created": time.time(), "sent": 0.0,
            "error": ""}
    data["drafts"] = (data["drafts"] + [item])[-MAX_DRAFTS:]
    save(workspace, data)
    return item


def pending(workspace: str | Path, limit: int = 50) -> list[dict]:
    return [row for row in load(workspace)["drafts"]
            if row.get("status") == "queued"][-max(1, int(limit)):]


def find(workspace: str | Path, ident: str) -> dict | None:
    return next((row for row in load(workspace)["drafts"]
                 if row.get("id") == ident), None)


def mark(workspace: str | Path, ident: str, status: str, error: str = "") -> dict | None:
    data = load(workspace)
    found = None
    for row in data["drafts"]:
        if row.get("id") == ident:
            row["status"] = status
            row["error"] = str(error)[:300]
            if status == "sent":
                row["sent"] = time.time()
            found = dict(row)
            break
    if found is not None:
        save(workspace, data)
    return found


async def submit(ctx, text: str, *, category: str = "custom",
                 recipient: str = "", connector: str = "") -> dict:
    """Draft, then auto-send only if the rules allow it. Returns the record."""
    from ultra.tools_gateway import send_text

    workspace = ctx.workspace
    data = load(workspace)
    recipient = str(recipient or data["chat"])
    connector = str(connector or data["connector"])
    item = draft(workspace, text, category=category, recipient=recipient,
                 connector=connector)
    if not can_autosend(workspace, category, recipient):
        return item
    if not connector:
        return mark(workspace, item["id"], "queued", "no connector configured") or item
    sent = await send_text(ctx, connector, item["text"], chat=recipient or None)
    if sent.ok:
        return mark(workspace, item["id"], "sent") or item
    return mark(workspace, item["id"], "queued", sent.summary) or item


async def approve(ctx, ident: str) -> tuple[dict | None, str]:
    """Send one queued draft through its connector."""
    from ultra.tools_gateway import send_text

    item = find(ctx.workspace, ident)
    if item is None:
        return None, f"unknown draft {ident!r}"
    if item.get("status") != "queued":
        return item, f"draft {ident} is {item.get('status')}"
    if not item.get("connector"):
        return item, "no connector on this draft; configure one with notify.config"
    sent = await send_text(ctx, str(item["connector"]), str(item["text"]),
                           chat=str(item.get("recipient") or "") or None)
    if not sent.ok:
        mark(ctx.workspace, ident, "queued", sent.summary)
        return find(ctx.workspace, ident), sent.summary
    return mark(ctx.workspace, ident, "sent"), "sent"
