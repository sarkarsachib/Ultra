"""Chat-channel authentication and the second confirmation for risky tools.

A bot that anyone can message is remote control for the machine. This module
keeps the trust rules explicit:

- a pinned user id, and a private chat: group, supergroup and channel traffic is
  untrusted, as is anything forwarded;
- a per-device key, stored only as a salted hash, for programmatic callers;
- a single-use confirmation token, bound to a tool (optionally to its exact
  arguments), for destructive or external actions.

Local file spools count as trusted: they are on this machine already.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import time
from pathlib import Path

from ultra import guard
from ultra.ports import spec_of

STATE = ".ultra/channel_auth.json"
TTL_DEFAULT = 600.0
TOOL_RE = re.compile(r"^[a-z][a-z0-9_.]{1,80}$")

RISKY_TOOLS = frozenset({
    "shell.run",
    "python.run",
    "files.write",
    "files.edit",
    "files.create",
    "files.insert",
    "files.replace_all",
    "files.undo",
    "files.delete",
    "ssh.run",
    "ssh.copy",
    "term.run",
    "term.write",
    "computer.input",
    "desktop.act",
    "phone.input",
    "phone.shell",
    "phone.push",
    "sandbox.run",
    "vm.exec",
    "vm.stop",
    "kiri.run",
    "gateway.send",
    "notify.send",
    "schedule.add",
    "autopilot.start",
    "checkpoint.restore",
    "flashback.rewind",
})


def _path(workspace: str | Path) -> Path:
    return Path(workspace).resolve() / STATE


def _blank() -> dict:
    return {"pinned_user": "", "devices": {}, "grants": {},
            "confirm_ttl_s": TTL_DEFAULT}


def load(workspace: str | Path) -> dict:
    try:
        data = json.loads(_path(workspace).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    out = _blank()
    out.update({key: data.get(key) for key in out if key in data})
    if not isinstance(out["devices"], dict):
        out["devices"] = {}
    if not isinstance(out["grants"], dict):
        out["grants"] = {}
    out["pinned_user"] = str(out.get("pinned_user") or "")
    return out


def save(workspace: str | Path, data: dict) -> None:
    path = _path(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    guard.atomic_write_text(path, json.dumps(data, indent=2, sort_keys=True))


def _hash(device: str, key: str, salt: str) -> str:
    return hashlib.sha256(f"{device}:{salt}:{key}".encode("utf-8")).hexdigest()


def bind(workspace: str | Path, user: str, device: str | None = None,
         ttl_s: float | None = None) -> dict:
    """Pin a user and mint a device key. The key is returned once, never stored."""
    user = str(user or "").strip()
    if not user:
        raise ValueError("user is required")
    device = str(device or "default").strip() or "default"
    if not TOOL_RE.match(device):
        raise ValueError("device must be letters, digits, dot, dash or underscore")
    key = secrets.token_urlsafe(24)
    salt = secrets.token_hex(8)
    data = load(workspace)
    data["pinned_user"] = user
    data["devices"][device] = {"hash": _hash(device, key, salt), "salt": salt,
                               "created": time.time()}
    if ttl_s is not None:
        data["confirm_ttl_s"] = max(30.0, float(ttl_s))
    save(workspace, data)
    return {"user": user, "device": device, "key": key}


def verify(workspace: str | Path, user: str, device: str, key: str) -> bool:
    data = load(workspace)
    if not data["pinned_user"] or str(user or "") != data["pinned_user"]:
        return False
    row = data["devices"].get(str(device or ""))
    if not isinstance(row, dict) or not row.get("salt"):
        return False
    expected = str(row.get("hash") or "")
    actual = _hash(str(device), str(key or ""), str(row["salt"]))
    return bool(expected) and hmac.compare_digest(expected, actual)


def trusted(workspace: str | Path, message: dict) -> bool:
    """Whether an inbound message may drive a run at all."""
    kind = str(message.get("connector_kind") or "")
    if kind == "file":
        return True  # a local spool is already on this machine
    if message.get("group") or message.get("forwarded"):
        return False
    data = load(workspace)
    pinned = data["pinned_user"]
    return bool(pinned) and str(message.get("sender") or "") == pinned


def risky(tool_name: str) -> bool:
    """A tool that needs a second factor on a remote channel."""
    name = str(tool_name or "")
    if name in RISKY_TOOLS:
        return True
    spec = spec_of(name)
    if spec is not None and spec.side_effects in {"destructive", "external"}:
        return True
    return False


def _digest(args: dict) -> str:
    payload = json.dumps(args or {}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def confirm(workspace: str | Path, *, user: str, device: str, key: str,
            tool: str, args: dict | None = None,
            ttl_s: float | None = None) -> dict:
    """Issue a single-use token for one risky tool call."""
    tool = str(tool or "").strip()
    if not TOOL_RE.match(tool):
        raise ValueError("tool name is not valid")
    if not risky(tool):
        raise ValueError(f"{tool} is not a risky tool; no confirmation is needed")
    if not verify(workspace, user, device, key):
        raise ValueError("device authentication failed")
    data = load(workspace)
    ttl = float(ttl_s if ttl_s is not None else data.get("confirm_ttl_s") or TTL_DEFAULT)
    token = "cf-" + secrets.token_hex(12)
    now = time.time()
    data["grants"] = {name: row for name, row in data["grants"].items()
                      if float((row or {}).get("expires") or 0) > now}
    data["grants"][token] = {"tool": tool,
                             "args_digest": _digest(args) if args is not None else "",
                             "expires": now + max(30.0, ttl),
                             "created": now}
    save(workspace, data)
    return {"token": token, "tool": tool, "expires_in_s": round(max(30.0, ttl), 1)}


def consume(workspace: str | Path, token: str, tool: str,
            args: dict | None = None, now: float | None = None) -> bool:
    """Check a confirmation token.

    An argument-bound token is spent on first use. A tool-scoped token (no
    arguments were given at confirmation time) stays valid for its TTL, so one
    explicit approval can cover a multi-step run of that tool.
    """
    token = str(token or "").strip()
    if not token:
        return False
    now = time.time() if now is None else float(now)
    data = load(workspace)
    row = data["grants"].get(token)
    if not isinstance(row, dict):
        return False
    if float(row.get("expires") or 0) <= now:
        data["grants"].pop(token, None)
        save(workspace, data)
        return False
    if str(row.get("tool")) != str(tool):
        return False
    wanted = str(row.get("args_digest") or "")
    if wanted and wanted != _digest(args or {}):
        return False
    if wanted:
        data["grants"].pop(token, None)
        save(workspace, data)
    return True


def grants(workspace: str | Path, now: float | None = None) -> list[dict]:
    now = time.time() if now is None else float(now)
    data = load(workspace)
    return [{"token": token, **row} for token, row in data["grants"].items()
            if isinstance(row, dict) and float(row.get("expires") or 0) > now]


def status(workspace: str | Path) -> dict:
    data = load(workspace)
    return {"pinned_user": data["pinned_user"],
            "devices": sorted(data["devices"]),
            "grants": grants(workspace),
            "confirm_ttl_s": data.get("confirm_ttl_s", TTL_DEFAULT)}
