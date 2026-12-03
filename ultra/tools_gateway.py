"""Gateways and connectors: one record, one send/poll shape.

A connector is an entry in ``.ultra/gateways.json``. It names a transport and
where its credential lives; the credential value never enters the file, the
event log or a tool summary. Transports are stdlib only:

- ``file`` spools to ``.ultra/gateway`` so a whole loop can run offline
- ``command`` pipes the text into a local program's stdin
- ``webhook``, ``slack`` and ``discord`` POST JSON to a URL
- ``telegram`` speaks the Bot API in both directions

``gateway.poll`` is pull-based: the operator or ``python -m ultra gateway serve``
asks what arrived, and a cursor only advances when the call succeeds. Each
connector may carry an ``allow`` list. Non-Telegram messages from other senders
are returned marked, never silently dropped. Telegram messages from senders not
on the allowlist are not returned to callers; the connector cursor still
advances and the poll reports them as skipped.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import time
import urllib.error
import urllib.request
from pathlib import Path

from ultra import channel, external, guard
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _truncate

STATE = ".ultra/gateway"
CONFIG = ".ultra/gateways.json"
KINDS = ("file", "webhook", "slack", "discord", "telegram", "command")
INBOUND = ("file", "telegram")
SECRET_FIELDS = ("token", "secret", "password", "api_key", "apikey", "access_token")
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,39}$")
ENV_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
UA = "ultra-gateway/1.0"
OBJ = {"type": "object", "properties": {}}


class GatewayError(RuntimeError):
    """A transport failed; the message is safe to show the operator."""


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #


def _folder(ctx: ToolContext) -> Path:
    return ctx.workspace.resolve() / STATE


def _config_path(ctx: ToolContext) -> Path:
    return ctx.workspace.resolve() / CONFIG


def connectors(ctx: ToolContext) -> list[dict]:
    path = _config_path(ctx)
    if not path.is_file():
        return []
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict) and row.get("name")]


def _save(ctx: ToolContext, rows: list[dict]) -> None:
    guard.atomic_write_text(_config_path(ctx), json.dumps(rows, indent=2))


def _find(rows: list[dict], name: str) -> dict | None:
    return next((row for row in rows if row.get("name") == name), None)


def ready(conn: dict) -> tuple[bool, str]:
    """Whether a connector can act now, and the reason it cannot."""
    kind = str(conn.get("kind") or "")
    if kind == "file":
        return True, "local spool"
    if kind == "command":
        return (bool(str(conn.get("command") or "").strip()),
                "local command" if conn.get("command") else "no command configured")
    if kind in {"webhook", "slack", "discord"}:
        url = str(conn.get("url") or "")
        if not url:
            return False, "no url configured"
        return (url.startswith(("http://", "https://")), "url configured"
                if url.startswith(("http://", "https://")) else "url must start with http")
    if kind == "telegram":
        env = str(conn.get("token_env") or "")
        if not env:
            return False, "no token_env configured"
        if not os.environ.get(env):
            return False, f"no token: set {env}"
        return True, f"token from {env}"
    return False, f"unknown kind {kind!r}"


def _secrets(conn: dict) -> list[str]:
    name = str(conn.get("token_env") or "")
    value = os.environ.get(name) if name else None
    return [value] if value else []


def _scrub(text: str, conn: dict) -> str:
    for value in _secrets(conn):
        text = text.replace(value, "***")
    return text


# --------------------------------------------------------------------------- #
# Transports
# --------------------------------------------------------------------------- #


def _short(body: str, limit: int = 300) -> str:
    return _truncate(" ".join(body.split()), limit)


def _post_json(url: str, payload: dict) -> tuple[int, str]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/json", "User-Agent": UA},
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return int(response.status), response.read(4000).decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        raise GatewayError(f"HTTP {exc.code}: {_short(exc.read(1000).decode('utf-8', 'replace'))}") from None
    except urllib.error.URLError as exc:
        raise GatewayError(f"network error: {exc.reason}") from None
    except OSError as exc:
        raise GatewayError(f"request failed: {exc}") from None


def _get_json(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            raw = response.read(400_000)
    except urllib.error.HTTPError as exc:
        raise GatewayError(f"HTTP {exc.code}") from None
    except urllib.error.URLError as exc:
        raise GatewayError(f"network error: {exc.reason}") from None
    try:
        data = json.loads(raw.decode("utf-8", "replace"))
    except ValueError:
        raise GatewayError("endpoint returned no JSON") from None
    return data if isinstance(data, dict) else {"value": data}


def _send_file(ctx: ToolContext, conn: dict, text: str, chat: str | None) -> ToolOutcome:
    folder = _folder(ctx) / str(conn["name"])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "outbox.jsonl"
    row = {"ts": round(time.time(), 3), "text": text, "chat": chat or ""}
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    lines = _count(path)
    return ToolOutcome.success(
        f"spooled to {conn['name']} outbox ({lines} message(s) queued)",
        connector=conn["name"], transport="file", delivered=True, queued=lines,
        path=str(path.relative_to(ctx.workspace.resolve())))


async def _send_command(ctx: ToolContext, conn: dict, text: str) -> ToolOutcome:
    try:
        argv = shlex.split(str(conn.get("command") or ""))
    except ValueError as exc:
        raise GatewayError(f"cannot parse command: {exc}") from None
    if not argv:
        raise GatewayError("no command configured")
    done = await external.run(argv, timeout=30, input=text,
                              cwd=str(ctx.workspace.resolve()), cap=256 * 1024)
    if done.timed_out:
        raise GatewayError("command did not finish within 30s")
    if done.code == 127:
        raise GatewayError(f"command not found: {argv[0]}")
    output = done.out.strip()
    if done.code != 0:
        raise GatewayError(
            f"command exited {done.code}: {_short(done.err or output, 300)}")
    return ToolOutcome.success(
        f"delivered to {conn['name']} command (exit 0)",
        connector=conn["name"], transport="command", delivered=True,
        output=_truncate(output, 2000), exit_code=done.code)


async def _send_webhook(conn: dict, text: str, kind: str) -> ToolOutcome:
    payload = {"content": text} if kind == "discord" else {"text": text}
    if kind == "discord" and conn.get("username"):
        payload["username"] = str(conn["username"])
    status, body = await asyncio.to_thread(_post_json, str(conn["url"]), payload)
    if not 200 <= status < 300:
        raise GatewayError(f"HTTP {status}: {_short(body)}")
    return ToolOutcome.success(
        f"delivered to {conn['name']} via {kind} (HTTP {status})",
        connector=conn["name"], transport=kind, delivered=True, status=status)


async def _send_telegram(conn: dict, text: str, chat: str | None) -> ToolOutcome:
    env = str(conn.get("token_env") or "")
    token = os.environ.get(env) if env else None
    if not token:
        raise GatewayError(f"no token: set {env or 'token_env'}")
    target = str(chat or conn.get("chat") or "").strip()
    if not target:
        raise GatewayError("no chat id: pass chat or configure chat")
    base = str(conn.get("base") or "https://api.telegram.org").rstrip("/")
    status, body = await asyncio.to_thread(
        _post_json, f"{base}/bot{token}/sendMessage", {"chat_id": target, "text": text})
    try:
        data = json.loads(body)
    except ValueError:
        data = {}
    if isinstance(data, dict) and data.get("ok") is False:
        raise GatewayError(f"telegram refused: {data.get('description') or 'no description'}")
    message_id = None
    if isinstance(data, dict) and isinstance(data.get("result"), dict):
        message_id = data["result"].get("message_id")
    return ToolOutcome.success(
        f"delivered to {conn['name']} via telegram (chat {target})",
        connector=conn["name"], transport="telegram", delivered=True,
        chat=target, status=status, message_id=message_id)


async def send_text(ctx: ToolContext, name: str, text: str,
                    chat: str | None = None) -> ToolOutcome:
    rows = connectors(ctx)
    conn = _find(rows, name)
    if conn is None:
        return ToolOutcome.failure(f"unknown connector {name!r}")
    text = str(text)
    if not text.strip():
        return ToolOutcome.failure(f"{name}: empty message")
    ok, reason = ready(conn)
    if not ok:
        return ToolOutcome.failure(f"{name}: {reason}")
    kind = str(conn.get("kind") or "")
    try:
        if kind == "file":
            return _send_file(ctx, conn, text, chat)
        if kind == "command":
            return await _send_command(ctx, conn, text)
        if kind == "telegram":
            return await _send_telegram(conn, text, chat)
        if kind in {"webhook", "slack", "discord"}:
            return await _send_webhook(conn, text, kind)
        return ToolOutcome.failure(f"{name}: unknown kind {kind!r}")
    except GatewayError as exc:
        return ToolOutcome.failure(_scrub(f"{name}: {exc}", conn))


# --------------------------------------------------------------------------- #
# Inbound
# --------------------------------------------------------------------------- #


def _row(conn: dict, raw: dict, sender: str, chat: str, text: str,
         ts: float, ident: str, workspace: Path) -> dict:
    allow = {str(item) for item in conn.get("allow") or []}
    if str(conn.get("kind") or "") == "telegram":
        allowed = bool(allow) and sender in allow
    else:
        allowed = (not allow) or sender in allow
    raw_chat = raw.get("chat") if isinstance(raw.get("chat"), dict) else {}
    group = str(raw_chat.get("type") or "") in {"group", "supergroup", "channel"}
    forwarded = bool(raw.get("forward_origin") or raw.get("forward_from")
                     or raw.get("forward_from_chat") or raw.get("forward_date"))
    trusted = channel.trusted(workspace, {
        "connector_kind": str(conn.get("kind") or ""),
        "sender": sender, "group": group, "forwarded": forwarded})
    return {
        "id": ident,
        "connector": conn["name"],
        "sender": sender,
        "chat": chat,
        "text": text,
        "ts": ts,
        "allowed": allowed,
        "trusted": trusted,
        "group": group,
        "forwarded": forwarded,
        "session": str(conn.get("session") or conn["name"]),
    }


def _poll_file(ctx: ToolContext, conn: dict, limit: int) -> list[dict]:
    folder = _folder(ctx) / str(conn["name"])
    folder.mkdir(parents=True, exist_ok=True)
    inbox = folder / "inbox.jsonl"
    cursor = folder / "cursor"
    try:
        offset = int(cursor.read_text(encoding="utf-8").strip() or 0)
    except (OSError, ValueError):
        offset = 0
    try:
        data = inbox.read_bytes()
    except OSError:
        return []
    if offset > len(data):
        offset = 0
    chunk = data[offset:]
    end = chunk.rfind(b"\n")
    if end < 0:
        return []
    consumed = end + 1
    lines = chunk[:consumed].split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    out: list[dict] = []
    position = offset
    for line in lines:
        if len(out) >= limit:
            break
        if not line.strip():
            position += len(line) + 1
            continue
        try:
            raw = json.loads(line.decode("utf-8", "replace"))
        except ValueError:
            position += len(line) + 1
            continue
        if not isinstance(raw, dict):
            position += len(line) + 1
            continue
        text = str(raw.get("text") or raw.get("message") or "").strip()
        if not text:
            position += len(line) + 1
            continue
        sender = str(raw.get("sender") or raw.get("from") or "local")
        chat = str(raw.get("chat") or "")
        stamp = float(raw.get("ts") or time.time())
        ident = str(raw.get("id") or f"{conn['name']}:{position}")
        out.append(_row(conn, raw, sender, chat, text, stamp, ident, ctx.workspace))
        position += len(line) + 1
    guard.atomic_write_text(cursor, str(position))
    return out


async def _poll_telegram(ctx: ToolContext, conn: dict, limit: int) -> list[dict]:
    env = str(conn.get("token_env") or "")
    token = os.environ.get(env) if env else None
    if not token:
        raise GatewayError(f"no token: set {env or 'token_env'}")
    folder = _folder(ctx)
    folder.mkdir(parents=True, exist_ok=True)
    cursor = folder / f"{conn['name']}.cursor"
    try:
        offset = int((await asyncio.to_thread(cursor.read_text, encoding="utf-8")).strip() or 0)
    except (OSError, ValueError):
        offset = 0
    base = str(conn.get("base") or "https://api.telegram.org").rstrip("/")
    data = await asyncio.to_thread(
        _get_json, f"{base}/bot{token}/getUpdates?offset={offset}&limit={limit}&timeout=0")
    if data.get("ok") is False:
        raise GatewayError(f"telegram refused: {data.get('description') or 'no description'}")
    out: list[dict] = []
    next_offset = offset
    for update in data.get("result") or []:
        if not isinstance(update, dict):
            continue
        update_id = int(update.get("update_id") or 0)
        next_offset = max(next_offset, update_id + 1)
        message = update.get("message") or update.get("edited_message") or {}
        if not isinstance(message, dict):
            continue
        text = str(message.get("text") or message.get("caption") or "").strip()
        if not text:
            continue
        sender = str((message.get("from") or {}).get("id") or "")
        chat = str((message.get("chat") or {}).get("id") or "")
        out.append(_row(conn, message, sender, chat, text,
                        float(message.get("date") or time.time()),
                        str(message.get("message_id") or update_id),
                        ctx.workspace))
        if len(out) >= limit:
            break
    guard.atomic_write_text(cursor, str(next_offset))
    return out


async def poll_messages(ctx: ToolContext, only: str | None = None,
                        limit: int = 20) -> tuple[list[dict], list[str], int]:
    rows = connectors(ctx)
    if only:
        rows = [row for row in rows if row.get("name") == only]
        if not rows:
            return [], [f"unknown connector {only!r}"], 0
    messages: list[dict] = []
    notes: list[str] = []
    skipped = 0
    for conn in rows:
        name = str(conn["name"])
        ok, reason = ready(conn)
        if not ok:
            notes.append(f"{name}: {reason}")
            continue
        kind = str(conn.get("kind") or "")
        if kind not in INBOUND:
            notes.append(f"{name}: {kind} has no inbound transport (send only)")
            continue
        try:
            batch = (await asyncio.to_thread(_poll_file, ctx, conn, limit) if kind == "file"
                     else await _poll_telegram(ctx, conn, limit))
        except GatewayError as exc:
            notes.append(_scrub(f"{name}: {exc}", conn))
            continue
        if kind == "telegram":
            allowed = [row for row in batch if row.get("allowed")]
            skipped += len(batch) - len(allowed)
            messages.extend(allowed)
        else:
            messages.extend(batch)
    messages.sort(key=lambda row: row["ts"])
    selected = messages[:limit]
    skipped += sum(1 for row in selected if not row.get("allowed"))
    return selected, notes, skipped


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #


@tool("gateway.list", "List configured connectors with readiness; secrets stay in the environment.", OBJ)
async def gateway_list(args: dict, ctx: ToolContext) -> ToolOutcome:
    rows = connectors(ctx)
    if not rows:
        return ToolOutcome.success("no connectors configured", connectors=[], count=0, ready=0)
    out = []
    for conn in rows:
        ok, reason = ready(conn)
        out.append({**conn, "ready": ok, "reason": reason})
    ok_count = sum(1 for row in out if row["ready"])
    lines = [f"{row['name']} ({row['kind']}): {row['reason']}" for row in out]
    return ToolOutcome.success(
        f"{len(out)} connector(s), {ok_count} ready\n" + "\n".join(lines),
        connectors=out, count=len(out), ready=ok_count)


@tool(
    "gateway.status",
    "Per-connector counts: queued outbox, inbound spool, cursor and readiness.",
    OBJ,
)
async def gateway_status(args: dict, ctx: ToolContext) -> ToolOutcome:
    rows = connectors(ctx)
    folder = _folder(ctx)
    out = []
    for conn in rows:
        ok, reason = ready(conn)
        base = folder / str(conn["name"])
        outbox = base / "outbox.jsonl"
        inbox = base / "inbox.jsonl"
        out.append({
            "name": conn["name"],
            "kind": conn.get("kind"),
            "ready": ok,
            "reason": reason,
            "outbox": _count(outbox),
            "inbox": _count(inbox),
            "cursor": _cursor(base),
        })
    return ToolOutcome.success(f"{len(out)} connector(s)", connectors=out, count=len(out))


def _count(path: Path) -> int:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            return sum(1 for _ in handle)
    except OSError:
        return 0


def _cursor(folder: Path) -> int:
    try:
        raw = (folder / "cursor").read_text(encoding="utf-8").strip()
    except OSError:
        return 0
    return int(raw) if raw.isdigit() else 0


@tool(
    "gateway.add",
    "Register or update a connector. Credentials are env var names, never literal values.",
    {"type": "object", "properties": {
        "name": {"type": "string"},
        "kind": {"type": "string", "enum": list(KINDS)},
        "url": {"type": "string"},
        "token_env": {"type": "string"},
        "chat": {"type": "string"},
        "allow": {"type": "array", "items": {"type": "string"}, "_required": False},
        "session": {"type": "string"},
        "command": {"type": "string"},
        "username": {"type": "string"},
        "base": {"type": "string"}},
     "required": ["name", "kind"]},
    side_effects="workspace",
    permissions=("fs.write",),
)
async def gateway_add(args: dict, ctx: ToolContext) -> ToolOutcome:
    name = str(args.get("name") or "").strip()
    kind = str(args.get("kind") or "").strip().lower()
    if not NAME_RE.match(name):
        return ToolOutcome.failure("connector name must be letters, digits, dot, dash or underscore (max 40)")
    if kind not in KINDS:
        return ToolOutcome.failure(f"kind must be one of {list(KINDS)}")
    for field in SECRET_FIELDS:
        if str(args.get(field) or "").strip():
            return ToolOutcome.failure(
                f"refusing to store a literal {field}; set {field.upper()}_ENV in the environment "
                f"and pass token_env")
    token_env = str(args.get("token_env") or "").strip()
    if token_env and not ENV_RE.match(token_env):
        return ToolOutcome.failure("token_env must be an environment variable name")
    url = str(args.get("url") or "").strip()
    if kind in {"webhook", "slack", "discord"}:
        if not url:
            return ToolOutcome.failure(f"{kind} needs a url")
        if not url.startswith(("http://", "https://")):
            return ToolOutcome.failure("url must start with http:// or https://")
    if kind == "command" and not str(args.get("command") or "").strip():
        return ToolOutcome.failure("command connector needs a command")
    if kind == "telegram" and not token_env:
        return ToolOutcome.failure("telegram needs token_env naming the bot token variable")

    rows = connectors(ctx)
    conn = _find(rows, name) or {"name": name}
    conn["kind"] = kind
    for key in ("url", "token_env", "chat", "session", "command", "username", "base"):
        if args.get(key) is not None:
            conn[key] = str(args[key]).strip()
    allow = args.get("allow")
    if allow is not None:
        if isinstance(allow, str):
            allow = allow.split(",")
        conn["allow"] = [str(item).strip() for item in allow if str(item).strip()]
    conn.setdefault("allow", [])
    if _find(rows, name) is None:
        rows.append(conn)
    _save(ctx, rows)
    ok, reason = ready(conn)
    return ToolOutcome.success(f"connector {name} ({kind}): {reason}",
                               connector=conn, ready=ok, reason=reason)


@tool(
    "gateway.remove",
    "Remove a connector from the config; its spool files stay for inspection.",
    {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    side_effects="workspace",
    permissions=("fs.write",),
    idempotent=False,
)
async def gateway_remove(args: dict, ctx: ToolContext) -> ToolOutcome:
    name = str(args.get("name") or "").strip()
    rows = connectors(ctx)
    kept = [row for row in rows if row.get("name") != name]
    if len(kept) == len(rows):
        return ToolOutcome.failure(f"unknown connector {name!r}")
    _save(ctx, kept)
    return ToolOutcome.success(f"removed connector {name}", name=name, remaining=len(kept))


@tool(
    "gateway.send",
    "Deliver one message through a connector (file, command, webhook, slack, discord, telegram).",
    {"type": "object", "properties": {
        "name": {"type": "string"},
        "text": {"type": "string"},
        "chat": {"type": "string"}},
     "required": ["name", "text"]},
    side_effects="external",
    idempotent=False,
    permissions=("net.out",),
)
async def gateway_send(args: dict, ctx: ToolContext) -> ToolOutcome:
    name = str(args.get("name") or "").strip()
    text = str(args.get("text") or "")
    chat = str(args.get("chat") or "").strip() or None
    return await send_text(ctx, name, text, chat)


@tool(
    "gateway.poll",
    "Pull new inbound messages from every readable connector and advance its cursor.",
    {"type": "object", "properties": {
        "name": {"type": "string"}, "limit": {"type": "integer"}}},
)
async def gateway_poll(args: dict, ctx: ToolContext) -> ToolOutcome:
    only = str(args.get("name") or "").strip() or None
    limit = guard.arg_int(args, "limit", 20, lo=1, hi=100)
    messages, notes, skipped = await poll_messages(ctx, only, limit)
    if not messages:
        if skipped:
            notes = [*notes, f"skipped {skipped} message(s) not on an allowlist"]
        detail = "; ".join(notes) or "every connector is quiet"
        return ToolOutcome.failure(f"no new messages: {detail}", notes=notes, messages=[], skipped=skipped)
    return ToolOutcome.success(
        f"{len(messages)} message(s), {skipped} not on an allowlist",
        messages=messages, notes=notes, skipped=skipped)
