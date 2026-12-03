"""Tools for the provider watchdog, degraded ladder, queue, notifications, auth.

These are ordinary tools: the operator (or the agent) can inspect the provider
state, probe a recovered provider, queue work for a strong model, approve a
drafted message and bind a chat channel. Nothing here runs in the background;
``watchdog.tick`` is meant to be scheduled.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from ultra import channel, degrade, guard, notify, taskqueue, watchdog
from ultra.ports import ToolContext, ToolOutcome, tool

OBJ = {"type": "object", "properties": {}}


def _primary(ctx: ToolContext) -> dict | None:
    provider = ctx.config.get("provider") if isinstance(ctx.config, dict) else None
    return dict(provider) if isinstance(provider, dict) and provider.get("name") else None


def _row(ctx: ToolContext, name: str) -> dict | None:
    return next((row for row in watchdog.rows(ctx.workspace)
                 if row.get("name") == name), None)


def _cancel_renewals(ctx: ToolContext, names: list[str]) -> None:
    """Drop the wake-up jobs whose providers just came back."""
    if not names:
        return
    try:
        from ultra.tools_schedule import _load, _save

        rows, bad = _load(ctx)
        if bad:
            return
        drop = {f"watchdog-{name}" for name in names}
        keep = [row for row in rows if row.get("id") not in drop]
        if len(keep) != len(rows):
            _save(ctx, keep)
    except Exception:  # noqa: BLE001 - cleanup is best effort
        pass


async def _probe_into(ctx: ToolContext, row: dict) -> dict:
    ok, detail = await degrade.probe(row)
    name = str(row["name"])
    if ok:
        state = watchdog.note_success(ctx.workspace, name)
    else:
        state = watchdog.note_failure(ctx.workspace, name, RuntimeError(detail))
    return {"name": name, "ok": ok, "detail": detail, **state}


# --------------------------------------------------------------------------- #
# Providers
# --------------------------------------------------------------------------- #

@tool(
    "provider.add",
    "Register a model provider (tier strong/cheap/alt/local); credentials are env var names.",
    {"type": "object", "properties": {
        "name": {"type": "string"},
        "model": {"type": "string"},
        "tier": {"type": "string", "enum": list(watchdog.TIERS), "_required": False},
        "base_url": {"type": "string", "_required": False},
        "key_env": {"type": "string", "_required": False},
        "note": {"type": "string", "_required": False}},
     "required": ["name", "model"]},
    side_effects="workspace", permissions=("fs.write",),
)
async def provider_add(args: dict, ctx: ToolContext) -> ToolOutcome:
    try:
        row = watchdog.register(
            ctx.workspace, name=args.get("name"), model=args.get("model"),
            tier=args.get("tier") or "strong", base_url=args.get("base_url") or "",
            key_env=args.get("key_env") or "", note=args.get("note") or "")
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    state = watchdog.state(ctx.workspace, row["name"])
    return ToolOutcome.success(
        f"registered {row['name']} as {row['tier']} ({row['model']}), state {state['state']}",
        provider=row, state=state["state"])


@tool("provider.list", "List registered providers and their current state.", OBJ)
async def provider_list(args: dict, ctx: ToolContext) -> ToolOutcome:
    rows = watchdog.statuses(ctx.workspace)
    if not rows:
        return ToolOutcome.success(
            "no providers registered; the built-in model is still watched when it runs",
            count=0, providers=[])
    return ToolOutcome.success(f"{len(rows)} provider(s)", count=len(rows), providers=rows)


@tool(
    "provider.status",
    "Show one provider's state, failure count and next retry/renewal.",
    {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
)
async def provider_status(args: dict, ctx: ToolContext) -> ToolOutcome:
    name = str(args.get("name") or "").strip()
    row = watchdog.state(ctx.workspace, name)
    known = _row(ctx, name) or {}
    if not known and not watchdog.load(ctx.workspace)["states"].get(name):
        return ToolOutcome.failure(f"no provider named {name!r}")
    return ToolOutcome.success(
        f"{name}: {row['state']}" + (f" ({row['last_error']})" if row["last_error"] else ""),
        provider={**known, **row})


@tool(
    "provider.probe",
    "Probe one provider with a one-token call; a success promotes it back to ok.",
    {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    side_effects="external", permissions=("net.out",), max_runtime_s=60.0,
)
async def provider_probe(args: dict, ctx: ToolContext) -> ToolOutcome:
    name = str(args.get("name") or "").strip()
    named = _row(ctx, name)
    primary = _primary(ctx)
    row = named or (primary if primary and primary.get("name") == name else None)
    if row is None:
        return ToolOutcome.failure(f"no provider named {name!r}")
    result = await _probe_into(ctx, row)
    if not result["ok"]:
        return ToolOutcome.failure(
            f"{name}: probe failed: {result['detail']}", **result)
    return ToolOutcome.success(f"{name}: answered; promoted to ok", **result)


@tool(
    "provider.topup",
    "After a manual top-up, probe now instead of waiting for the renewal timer.",
    {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    side_effects="external", permissions=("net.out",), max_runtime_s=60.0,
)
async def provider_topup(args: dict, ctx: ToolContext) -> ToolOutcome:
    name = str(args.get("name") or "").strip()
    named = _row(ctx, name)
    primary = _primary(ctx)
    row = named or (primary if primary and primary.get("name") == name else None)
    if row is None:
        return ToolOutcome.failure(f"no provider named {name!r}")
    result = await _probe_into(ctx, row)
    if not result["ok"]:
        return ToolOutcome.failure(
            f"{name}: still unavailable: {result['detail']}", **result)
    return ToolOutcome.success(
        f"{name}: top-up confirmed; state is ok and queued work may drain", **result)


@tool(
    "provider.probe_all",
    "Probe every provider whose renewal/backoff has elapsed and promote the healthy ones.",
    OBJ, side_effects="external", permissions=("net.out",), max_runtime_s=120.0,
)
async def provider_probe_all(args: dict, ctx: ToolContext) -> ToolOutcome:
    result = await degrade.tick(ctx.workspace)
    _cancel_renewals(ctx, result["promoted"])
    waiting = taskqueue.waiting_count(ctx.workspace)
    return ToolOutcome.success(
        f"promoted {len(result['promoted'])}, failed {len(result['failed'])}, "
        f"{result['due_remaining']} due, {waiting} queued task(s)",
        **result, waiting=waiting)


@tool(
    "provider.remove",
    "Remove a registered provider and its recorded state.",
    {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    side_effects="workspace", permissions=("fs.write",),
)
async def provider_remove(args: dict, ctx: ToolContext) -> ToolOutcome:
    name = str(args.get("name") or "").strip()
    if not watchdog.remove(ctx.workspace, name):
        return ToolOutcome.failure(f"no provider named {name!r}")
    return ToolOutcome.success(f"removed {name}", name=name)


# --------------------------------------------------------------------------- #
# Degraded mode
# --------------------------------------------------------------------------- #

@tool("degraded.status", "Show the model ladder, the active rung and the local tool allowlist.", OBJ)
async def degraded_status(args: dict, ctx: ToolContext) -> ToolOutcome:
    current = degrade.mode(ctx.workspace)
    rows = degrade.candidates(ctx.workspace, _primary(ctx))
    return ToolOutcome.success(
        f"mode: {current.get('tier', 'strong')} ({len(rows)} usable provider(s))",
        mode=current, providers=[
            {"name": row["name"], "tier": row.get("tier"),
             "model": row.get("model"), "reason": row.get("reason", "")}
            for row in rows],
        capabilities=degrade.CAPABILITIES,
        restricted_tools=sorted(degrade.RESTRICTED_TOOLS))


@tool(
    "watchdog.tick",
    "Schedule this: probe providers whose renewal has passed and report queued work.",
    OBJ, side_effects="external", permissions=("net.out",), max_runtime_s=120.0,
)
async def watchdog_tick(args: dict, ctx: ToolContext) -> ToolOutcome:
    result = await degrade.tick(ctx.workspace)
    _cancel_renewals(ctx, result["promoted"])
    current = degrade.mode(ctx.workspace)
    waiting = taskqueue.waiting_count(ctx.workspace)
    return ToolOutcome.success(
        f"mode {current.get('tier', 'strong')}; promoted {len(result['promoted'])}; "
        f"{waiting} task(s) waiting", mode=current, **result, waiting=waiting)


@tool("watchdog.status", "One view of provider states, mode and the queue depth.", OBJ)
async def watchdog_status(args: dict, ctx: ToolContext) -> ToolOutcome:
    rows = watchdog.statuses(ctx.workspace)
    waiting = taskqueue.waiting_count(ctx.workspace)
    current = degrade.mode(ctx.workspace)
    return ToolOutcome.success(
        f"mode {current.get('tier', 'strong')}; {waiting} queued; {len(rows)} provider(s)",
        mode=current, providers=rows, waiting=waiting,
        queue=taskqueue.listing(ctx.workspace, limit=10),
        pending_notifications=len(notify.pending(ctx.workspace)))


# --------------------------------------------------------------------------- #
# Queue
# --------------------------------------------------------------------------- #

@tool(
    "queue.push",
    "Queue a task for the strong model when it is unavailable or a weak model cannot do it.",
    {"type": "object", "properties": {
        "task": {"type": "string"},
        "priority": {"type": "string", "enum": list(taskqueue.PRIORITIES), "_required": False},
        "note": {"type": "string", "_required": False}},
     "required": ["task"]},
    side_effects="workspace", permissions=("fs.write",),
)
async def queue_push(args: dict, ctx: ToolContext) -> ToolOutcome:
    try:
        item = taskqueue.push(ctx.workspace, args.get("task"),
                              priority=args.get("priority") or "normal",
                              note=args.get("note") or "", source="tool")
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    return ToolOutcome.success(
        f"queued {item['id']} ({item['priority']}) for the strong model", item=item)


@tool(
    "queue.list",
    "List queued tasks, highest priority first.",
    {"type": "object", "properties": {
        "status": {"type": "string", "enum": list(taskqueue.STATUSES), "_required": False},
        "limit": {"type": "integer", "_required": False}}},
)
async def queue_list(args: dict, ctx: ToolContext) -> ToolOutcome:
    rows = taskqueue.listing(ctx.workspace, args.get("status"), int(args.get("limit") or 50))
    if not rows:
        return ToolOutcome.success("queue is empty", count=0, tasks=[])
    return ToolOutcome.success(f"{len(rows)} task(s)", count=len(rows), tasks=rows)


@tool(
    "queue.show",
    "Show one queued task and its attempts and last error.",
    {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
)
async def queue_show(args: dict, ctx: ToolContext) -> ToolOutcome:
    item = taskqueue.find(ctx.workspace, str(args.get("id") or ""))
    if item is None:
        return ToolOutcome.failure(f"unknown task {args.get('id')!r}")
    return ToolOutcome.success(f"{item['id']}: {item['status']} ({item['priority']})", item=item)


@tool("queue.next", "Claim the next waiting task and mark it running.", OBJ,
      side_effects="workspace", permissions=("fs.write",))
async def queue_next(args: dict, ctx: ToolContext) -> ToolOutcome:
    item = taskqueue.claim_next(ctx.workspace)
    if item is None:
        return ToolOutcome.success("no waiting task", item=None)
    return ToolOutcome.success(f"claimed {item['id']}", item=item)


@tool(
    "queue.complete",
    "Mark a claimed task done with its result summary.",
    {"type": "object", "properties": {
        "id": {"type": "string"}, "summary": {"type": "string", "_required": False}},
     "required": ["id"]},
    side_effects="workspace", permissions=("fs.write",),
)
async def queue_complete(args: dict, ctx: ToolContext) -> ToolOutcome:
    item = taskqueue.complete(ctx.workspace, str(args.get("id") or ""),
                              str(args.get("summary") or ""))
    if item is None:
        return ToolOutcome.failure(f"unknown task {args.get('id')!r}")
    return ToolOutcome.success(f"completed {item['id']}", item=item)


@tool(
    "queue.fail",
    "Record a task failure; it is retried up to three attempts unless retry is false.",
    {"type": "object", "properties": {
        "id": {"type": "string"}, "error": {"type": "string"},
        "retry": {"type": "boolean", "_required": False}},
     "required": ["id", "error"]},
    side_effects="workspace", permissions=("fs.write",),
)
async def queue_fail(args: dict, ctx: ToolContext) -> ToolOutcome:
    item = taskqueue.fail(ctx.workspace, str(args.get("id") or ""),
                          str(args.get("error") or ""),
                          bool(args.get("retry", True)))
    if item is None:
        return ToolOutcome.failure(f"unknown task {args.get('id')!r}")
    return ToolOutcome.success(f"{item['id']} is {item['status']}", item=item)


@tool(
    "queue.drop",
    "Drop a queued task without running it.",
    {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
    side_effects="workspace", permissions=("fs.write",),
)
async def queue_drop(args: dict, ctx: ToolContext) -> ToolOutcome:
    item = taskqueue.drop(ctx.workspace, str(args.get("id") or ""))
    if item is None:
        return ToolOutcome.failure(f"unknown task {args.get('id')!r}")
    return ToolOutcome.success(f"dropped {item['id']}", item=item)


@tool(
    "queue.drain",
    "Drain queued tasks with the strong model, capped by item count and tokens per drain.",
    {"type": "object", "properties": {
        "max_items": {"type": "integer", "_required": False},
        "token_budget": {"type": "integer", "_required": False},
        "toolsets": {"type": "array", "items": {"type": "string"}, "_required": False},
        "max_steps": {"type": "integer", "_required": False}},
    },
    side_effects="workspace", permissions=("fs.write", "agent.spawn"),
    max_runtime_s=600.0,
)
async def queue_drain(args: dict, ctx: ToolContext) -> ToolOutcome:
    if ctx.agent is None:
        return ToolOutcome.failure("no agent available to run queued tasks")
    waiting = taskqueue.waiting_count(ctx.workspace)
    if not waiting:
        return ToolOutcome.success("queue is empty", drained=[], waiting=0)
    usable = degrade.candidates(ctx.workspace, _primary(ctx))
    if not usable or usable[0].get("tier") != "strong":
        current = degrade.mode(ctx.workspace)
        return ToolOutcome.failure(
            f"strong model is not available (mode {current.get('tier', 'strong')}); "
            f"{waiting} task(s) stay queued")
    try:
        max_items = guard.arg_int(args, "max_items", 2, lo=1, hi=20)
        token_budget = guard.arg_int(args, "token_budget", 50_000, lo=1000, hi=2_000_000)
        max_steps = guard.arg_int(args, "max_steps", 12, lo=1, hi=50)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    toolsets = args.get("toolsets") or ["files", "editor", "shell", "web", "text", "memory"]
    if not isinstance(toolsets, list) or not all(isinstance(item, str) for item in toolsets):
        return ToolOutcome.failure("toolsets must be an array of names")

    async def runner(task: str) -> dict:
        return await ctx.agent.spawn_subagent(
            task=task, toolsets=list(toolsets), max_steps=max_steps)

    result = await taskqueue.drain(
        ctx.workspace, runner, max_items=max_items,
        token_budget=token_budget, needs="strong")
    return ToolOutcome.success(
        f"drained {len(result['done'])} done, {len(result['failed'])} failed, "
        f"{result['waiting']} still waiting", **result)


# --------------------------------------------------------------------------- #
# Notifications
# --------------------------------------------------------------------------- #

@tool("notify.status", "Show the send rules and queued drafts.", OBJ)
async def notify_status(args: dict, ctx: ToolContext) -> ToolOutcome:
    data = notify.load(ctx.workspace)
    pending = notify.pending(ctx.workspace)
    return ToolOutcome.success(
        f"autosend {'on' if data['autosend'] else 'off'}; {len(pending)} draft(s) queued",
        config={key: data[key] for key in
                ("connector", "chat", "autosend", "whitelist", "categories")},
        pending=pending)


@tool(
    "notify.config",
    "Set the outbound connector, whitelist and pre-approved categories. Auto-send stays off by default.",
    {"type": "object", "properties": {
        "connector": {"type": "string", "_required": False},
        "chat": {"type": "string", "_required": False},
        "autosend": {"type": "boolean", "_required": False},
        "whitelist": {"type": "array", "items": {"type": "string"}, "_required": False},
        "categories": {"type": "array", "items": {"type": "string"}, "_required": False}},
    },
    side_effects="workspace", permissions=("fs.write",),
)
async def notify_config(args: dict, ctx: ToolContext) -> ToolOutcome:
    try:
        data = notify.configure(
            ctx.workspace, connector=args.get("connector"),
            chat=args.get("chat"), autosend=args.get("autosend"),
            whitelist=args.get("whitelist"), categories=args.get("categories"))
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    return ToolOutcome.success(
        f"notify: autosend {'on' if data['autosend'] else 'off'}, "
        f"{len(data['whitelist'])} whitelisted", config={
            key: data[key] for key in
            ("connector", "chat", "autosend", "whitelist", "categories")})


@tool(
    "notify.send",
    "Draft a message; it is auto-sent only for a whitelisted recipient and a pre-approved category.",
    {"type": "object", "properties": {
        "text": {"type": "string"},
        "category": {"type": "string", "enum": list(notify.CATEGORIES), "_required": False},
        "recipient": {"type": "string", "_required": False},
        "connector": {"type": "string", "_required": False}},
     "required": ["text"]},
    side_effects="external", permissions=("net.out", "fs.write"),
)
async def notify_send(args: dict, ctx: ToolContext) -> ToolOutcome:
    try:
        item = await notify.submit(
            ctx, str(args.get("text") or ""),
            category=str(args.get("category") or "custom"),
            recipient=str(args.get("recipient") or ""),
            connector=str(args.get("connector") or ""))
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    if item.get("status") == "sent":
        return ToolOutcome.success(
            f"sent to {item.get('recipient') or 'the configured chat'} "
            f"({item.get('category')})", draft=item, auto_sent=True)
    return ToolOutcome.partial(
        f"drafted {item['id']} ({item['category']}); waiting for approval"
        + (f": {item['error']}" if item.get("error") else ""),
        draft=item, auto_sent=False)


@tool(
    "notify.approve",
    "Send one queued draft.",
    {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
    side_effects="external", permissions=("net.out",),
)
async def notify_approve(args: dict, ctx: ToolContext) -> ToolOutcome:
    item, message = await notify.approve(ctx, str(args.get("id") or ""))
    if item is None:
        return ToolOutcome.failure(message)
    if item.get("status") != "sent":
        return ToolOutcome.failure(f"could not send {item['id']}: {message}", draft=item)
    return ToolOutcome.success(f"sent {item['id']}", draft=item)


# --------------------------------------------------------------------------- #
# Channel authentication
# --------------------------------------------------------------------------- #

@tool(
    "channel.bind",
    "Pin the chat user and mint a device key, written once to .ultra/channel_key.txt (0600).",
    {"type": "object", "properties": {
        "user": {"type": "string"},
        "device": {"type": "string", "_required": False},
        "ttl_s": {"type": "integer", "_required": False}},
     "required": ["user"]},
    side_effects="workspace", permissions=("fs.write",),
)
async def channel_bind(args: dict, ctx: ToolContext) -> ToolOutcome:
    try:
        bound = channel.bind(ctx.workspace, str(args.get("user") or ""),
                             str(args.get("device") or "default") or "default",
                             args.get("ttl_s"))
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    path = Path(ctx.workspace).resolve() / ".ultra" / "channel_key.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    guard.atomic_write_text(
        path, f"user={bound['user']}\ndevice={bound['device']}\nkey={bound['key']}\n")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return ToolOutcome.success(
        f"bound user {bound['user']} on device {bound['device']}; "
        f"the key is in {path.relative_to(Path(ctx.workspace).resolve())} (shown once)",
        user=bound["user"], device=bound["device"], key_path=str(path))


@tool("channel.status", "Show the pinned user, bound devices and live confirmation grants.", OBJ)
async def channel_status(args: dict, ctx: ToolContext) -> ToolOutcome:
    data = channel.status(ctx.workspace)
    return ToolOutcome.success(
        f"pinned user: {data['pinned_user'] or '(none)'}; "
        f"{len(data['devices'])} device(s)", **data)


@tool(
    "channel.confirm",
    "Issue a single-use confirmation token for one risky tool (key defaults to ULTRA_CHANNEL_DEVICE_KEY).",
    {"type": "object", "properties": {
        "user": {"type": "string"}, "device": {"type": "string"},
        "key": {"type": "string", "_required": False}, "tool": {"type": "string"},
        "args": {"type": "object", "_required": False},
        "ttl_s": {"type": "integer", "_required": False}},
     "required": ["user", "device", "tool"]},
    side_effects="workspace", permissions=("fs.write",),
)
async def channel_confirm(args: dict, ctx: ToolContext) -> ToolOutcome:
    # Prefer the environment: a key passed as an argument would be recorded in
    # the event log's tool intent.
    key = str(args.get("key") or os.environ.get("ULTRA_CHANNEL_DEVICE_KEY") or "")
    try:
        grant = channel.confirm(
            ctx.workspace, user=str(args.get("user") or ""),
            device=str(args.get("device") or ""), key=key,
            tool=str(args.get("tool") or ""),
            args=args.get("args") if isinstance(args.get("args"), dict) else None,
            ttl_s=args.get("ttl_s"))
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    return ToolOutcome.success(
        f"confirmed {grant['tool']} for {grant['expires_in_s']}s", **grant)
