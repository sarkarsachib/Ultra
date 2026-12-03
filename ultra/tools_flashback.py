"""Flashback tools: inspect, diff and rewind what an earlier action changed.

The store lives in ``ultra/flashback.py``; these tools are the operator and agent
surface for it. ``flashback.list`` shows entries newest first, ``diff`` shows
which of an entry's files differ from disk now, and ``rewind`` restores them.

Rewind is the recovery path after a bad rewrite: point it at one entry (or a
single file inside one) and the bytes come back exactly as they were.
"""

from __future__ import annotations

import asyncio
import json
import time

from ultra import flashback, guard
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _truncate

DOMAINS = {"general", "code-dev", "data-analysis", "research", "web", "planning"}
OBJ = {"type": "object", "properties": {}}


def _entry(ctx: ToolContext, ident: str, wanted: str = "") -> tuple[dict | None, ToolOutcome | None]:
    """Resolve an entry.

    With no id: the newest entry for ``wanted`` when a path was given, so
    rewinding a file after several edits restores the version before the last
    one rather than an unrelated action's snapshot.
    """
    rows = flashback.load(ctx)
    if not rows:
        return None, ToolOutcome.failure("no flashback entries in this workspace")
    ident = ident.strip()
    if not ident:
        if wanted:
            target = flashback.inside(ctx, wanted)
            for row in reversed(rows):
                paths = [flashback.inside(ctx, str(item.get("path") or ""))
                         for item in (row.get("files") or [])]
                if target is not None and target in paths:
                    return row, None
            return None, ToolOutcome.failure(
                f"no flashback entry holds {wanted!r}; try flashback.list")
        return rows[-1], None
    exact = [row for row in rows if str(row.get("id")) == ident]
    if exact:
        return exact[0], None
    # A truncated id from a listing is enough to name an entry, as long as it
    # names exactly one.
    near = [row for row in rows if str(row.get("id")).startswith(ident)]
    if len(near) == 1:
        return near[0], None
    if len(near) > 1:
        return None, ToolOutcome.failure(
            f"{ident!r} matches {len(near)} entries; give a longer id")
    return None, ToolOutcome.failure(f"no flashback entry {ident!r}; try flashback.list")


@tool(
    "flashback.list",
    "List flashback snapshots newest first: id, tool, session, label and the files it holds.",
    {"type": "object", "properties": {"limit": {"type": "integer", "_required": False}}},
    idempotent=True,
    domains=DOMAINS,
)
async def flashback_list(args: dict, ctx: ToolContext) -> ToolOutcome:
    try:
        limit = guard.arg_int(args, "limit", 20, lo=1, hi=100)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    rows = flashback.load(ctx)[-limit:]
    if not rows:
        return ToolOutcome.success("no flashback entries recorded", entries=[], count=0)
    rows.reverse()
    public = [_public(row) for row in rows]
    lines: list[str] = []
    for row in public:
        try:
            when = time.strftime("%m-%d %H:%M:%S",
                                 time.localtime(float(row.get("at") or 0)))
        except (TypeError, ValueError, OSError):
            # One damaged row must not make the whole listing unusable.
            when = "??-?? ??:??:??"
        files = [item.get("path") for item in (row.get("files") or [])
                 if isinstance(item, dict)]
        lines.append(
            f"{row.get('id') or '?'} {when} {row.get('tool') or '-'} "
            f"{len(files)} file(s) — "
            f"{row.get('label') or ', '.join(str(path) for path in files[:3])}"
        )
    return ToolOutcome.success("\n".join(lines), entries=public, count=len(public))


@tool(
    "flashback.show",
    "Show one flashback entry with its files and which changed since the snapshot.",
    {
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "entry id, or a unique prefix", "_required": False},
            "path": {"type": "string", "description": "show the newest entry that holds this file", "_required": False},
        },
    },
    idempotent=True,
    domains=DOMAINS,
)
async def flashback_show(args: dict, ctx: ToolContext) -> ToolOutcome:
    entry, bad = _entry(ctx, str(args.get("id") or ""), str(args.get("path") or ""))
    if bad:
        return bad
    rows = flashback.diff(ctx, entry)
    changed = [row for row in rows
               if row.get("state") in {"changed", "created", "missing"}]
    summary = (f"{entry.get('id')}: {len(rows)} file(s), {len(changed)} differ from disk"
               f" (tool {entry.get('tool') or '-'})")
    return ToolOutcome.success(summary, entry=_public(entry), files=rows,
                               changed=len(changed))


@tool(
    "flashback.rewind",
    "Restore the files in a flashback entry, or just one path, to their snapshot bytes.",
    {
        "type": "object",
        "properties": {
            "id": {"type": "string", "_required": False},
            "path": {"type": "string", "description": "restore only this file from the entry", "_required": False},
        },
    },
    side_effects="workspace",
    idempotent=False,
    permissions=("fs.write",),
    domains=DOMAINS,
)
async def flashback_rewind(args: dict, ctx: ToolContext) -> ToolOutcome:
    wanted = str(args.get("path") or "").strip()
    ident = str(args.get("id") or "").strip()
    if not ident:
        # "newest" is a fine default for reading; for a destructive restore it
        # silently targets whichever action happened last.
        return ToolOutcome.failure(
            "id is required to rewind; flashback.list shows the entry ids")
    entry, bad = _entry(ctx, ident, wanted)
    if bad:
        return bad
    source = dict(entry)
    if wanted:
        target = flashback.inside(ctx, wanted)
        keep = [item for item in (entry.get("files") or [])
                if target is not None
                and flashback.inside(ctx, str(item.get("path") or "")) == target]
        if not keep:
            return ToolOutcome.failure(f"{wanted} is not part of {entry.get('id')}")
        source = {**entry, "files": keep}
    # Snapshot the current bytes first: a rewind the operator regrets must be a
    # second rewind, not a lost afternoon.
    paths = [str(item.get("path") or "") for item in (source.get("files") or [])
             if isinstance(item, dict)]
    undo, _error = await asyncio.to_thread(
        flashback.capture, ctx, paths,
        session=str(getattr(ctx, "session", "") or ""),
        tool="flashback.rewind", label=f"before rewind {entry.get('id')}",
        extra={"auto": True},
    )
    undo_id = str(undo.get("id")) if undo else ""
    restored, problems = flashback.rewind(ctx, source)
    data = {"id": entry.get("id"), "restored": restored, "problems": problems,
            "undo_id": undo_id}
    if not restored:
        if problems:
            return ToolOutcome.failure(
                "nothing restored: " + "; ".join(problems), **data)
        return ToolOutcome.success(
            f"{entry.get('id')}: files already match the snapshot", **data)
    summary = f"rewound {len(restored)} file(s) from {entry.get('id')}"
    if undo_id:
        summary += f"; undo with {undo_id}"
    if problems:
        summary += f"; {len(problems)} problem(s): " + _truncate("; ".join(problems), 500)
        # Some files really were restored; reporting that as a plain failure
        # hides the recovery that did happen.
        return ToolOutcome.partial(summary, **data)
    return ToolOutcome.success(summary + ": " + _truncate(", ".join(restored), 500),
                               **data)


@tool(
    "flashback.snapshot",
    "Snapshot workspace files now, before a change the agent intends to make.",
    {
        "type": "object",
        "properties": {
            "paths": {"type": "array", "items": {"type": "string"}},
            "label": {"type": "string", "_required": False},
        },
        "required": ["paths"],
    },
    side_effects="workspace",
    idempotent=False,
    permissions=("fs.write",),
    domains=DOMAINS,
)
async def flashback_snapshot(args: dict, ctx: ToolContext) -> ToolOutcome:
    raw = args.get("paths")
    if not isinstance(raw, list) or not raw:
        return ToolOutcome.failure("paths must be a non-empty array of file paths")
    if len(raw) > 100:
        return ToolOutcome.failure(
            f"{len(raw)} paths is too many for one snapshot (cap is 100)")
    entry, error = await asyncio.to_thread(
        flashback.capture,
        ctx,
        [str(p) for p in raw],
        session=str(getattr(ctx, "session", "") or ""),
        tool="flashback.snapshot",
        label=str(args.get("label") or ""),
    )
    if entry is None:
        return ToolOutcome.failure(f"nothing captured: {error}")
    kept = [item.get("path") for item in entry["files"]]
    summary = f"snapshot {entry['id']} holds {len(kept)} file(s)"
    if entry.get("skipped"):
        summary += "; skipped: " + _truncate("; ".join(entry["skipped"]), 300)
    return ToolOutcome.success(summary, id=entry["id"], files=kept,
                               skipped=entry.get("skipped") or [])


@tool(
    "flashback.prune",
    "Delete flashback entries older than the newest N, freeing their blobs.",
    {"type": "object", "properties": {"keep": {"type": "integer", "_required": False}}},
    side_effects="workspace",
    idempotent=False,
    permissions=("fs.write",),
    domains=DOMAINS,
)
async def flashback_prune(args: dict, ctx: ToolContext) -> ToolOutcome:
    try:
        # keep=0 would delete every entry, which is how an agent wipes its own
        # safety net; the smallest useful history is one entry.
        keep = guard.arg_int(args, "keep", 50, lo=1, hi=flashback.MAX_ENTRIES)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    with flashback.locked(ctx):
        rows = flashback.load(ctx)
        dropped = rows[: len(rows) - keep] if len(rows) > keep else []
        remain = rows[len(rows) - keep:] if dropped else rows
        try:
            flashback.save(ctx, remain)
        except OSError as exc:
            return ToolOutcome.failure(f"cannot write the flashback index: {exc}")
        freed = flashback.drop_blobs(ctx, dropped)
    note = (f"pruned {len(dropped)} entries ({freed} blob folder(s) removed), "
            f"{len(remain)} remain")
    if not dropped:
        note = f"{len(rows)} entries, nothing to prune"
    return ToolOutcome.success(note, pruned=len(dropped), kept=len(remain), blobs=freed)


def declared_paths(tool_name: str, args: dict) -> list[str]:
    """The paths a tool declares it will write, from its own arguments.

    Only names that mean "this file" count. Copying a source to a destination
    must not snapshot the source as if it were about to change.
    """
    # ``target`` is deliberately absent: desktop.launch, rea.analyze and needle
    # use it for an application, URL or control name, not a file. Recording
    # "Firefox" as a workspace file that did not exist let a later rewind delete
    # a real file by that name.
    keys = ("path", "paths", "dest", "destination", "to", "new_path",
            "old_path", "output", "files")
    paths: list[str] = []
    for key in keys:
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            paths.append(value.strip())
        elif isinstance(value, list):
            paths.extend(str(item).strip() for item in value
                         if isinstance(item, (str, int, float)) and str(item).strip())
    return list(dict.fromkeys(paths))


def _public(entry: dict) -> dict:
    """An entry without internal blob paths."""
    row = {key: value for key, value in entry.items() if key != "blob"}
    row["files"] = [
        {key: value for key, value in item.items() if key != "blob"}
        for item in (entry.get("files") or []) if isinstance(item, dict)
    ]
    return row


def auto_capture_detail(ctx: ToolContext, tool_name: str,
                       args: dict) -> tuple[str, list[str]]:
    """Snapshot what an action is about to touch: ``(entry_id, warnings)``.

    A skipped or failed file is reported, not swallowed: a destructive write
    that went unprotected must look different from one that was snapshotted.
    """
    paths = declared_paths(tool_name, args)
    if not paths:
        return "", []
    try:
        entry, error = flashback.capture(
            ctx,
            paths,
            session=str(getattr(ctx, "session", "") or ""),
            tool=tool_name,
            label=f"before {tool_name}",
            extra={"auto": True},
        )
    except Exception as exc:  # noqa: BLE001 - flashback must never break a turn
        return "", [f"{type(exc).__name__}: {exc}"]
    if entry is None:
        return "", [error or "nothing captured"]
    return str(entry.get("id")), list(entry.get("skipped") or [])


def auto_capture(ctx: ToolContext, tool_name: str, args: dict) -> str:
    """The entry id for an action's snapshot, or an empty string."""
    return auto_capture_detail(ctx, tool_name, args)[0]
