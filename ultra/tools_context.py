"""billion-context: keep a long context usable instead of truncating it.

``bili`` sits in front of model traffic as a local proxy. It compresses what has
already been read into a cache the model can search, and exposes ``compress``,
``decompress`` and ``search_context`` as tools -- so a run can hold far more
material than a window, at the cost of a lookup instead of a re-read.

These tools manage that proxy and use its three primitives. They write their
state under ``.ultra/context`` and never start a second proxy on a busy port.
"""

from __future__ import annotations

import asyncio
import os
import time

from ultra import external, guard, runtime
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _truncate

AREA = "context"
DOMAINS = {"general", "code-dev", "data-analysis", "research", "web", "planning"}
OBJ = {"type": "object", "properties": {}}
INSTALL = "npm install -g billion-context --prefix=~/.local (binary: bili)"
DEFAULT_PORT = 8787


def _binary() -> str | None:
    return external.which(
        "bili", "BILI_BIN",
        (str(__import__("pathlib").Path.home() / ".local" / "bin" / "bili"),),
    )


def _port() -> int:
    try:
        return int(os.environ.get("BILI_PORT") or DEFAULT_PORT)
    except ValueError:
        return DEFAULT_PORT


def _url(path: str, port: int | None = None) -> str:
    return f"http://127.0.0.1:{port or _port()}{path}"


def _port_arg(args: dict) -> int:
    """The port to use: an explicit argument, then ``BILI_PORT``, then 8787."""
    port = guard.arg_int(args, "port", _port(), lo=1024, hi=65535)
    return port


async def _probe(port: int | None = None) -> tuple[bool, str]:
    import urllib.error
    import urllib.request

    def get() -> tuple[bool, str]:
        try:
            with urllib.request.urlopen(_url("/acp", port), timeout=3) as resp:
                return True, resp.read().decode("utf-8", "replace")[:2000]
        except (urllib.error.URLError, OSError) as exc:
            return False, str(exc)

    import asyncio

    return await asyncio.to_thread(get)


@tool(
    "context.status",
    "Report whether the bili compression proxy is installed and answering, and any context jobs.",
    OBJ,
    idempotent=True,
    domains=DOMAINS,
)
async def context_status(args: dict, ctx: ToolContext) -> ToolOutcome:
    binary = _binary()
    up, detail = await _probe()
    jobs = runtime.listing(ctx, AREA)
    data = {"installed": bool(binary), "binary": binary, "port": _port(),
            "listening": up, "detail": _truncate(detail, 1000), "jobs": jobs}
    if not binary:
        return ToolOutcome.failure(
            f"billion-context is not installed; {INSTALL}", **data)
    if not up:
        return ToolOutcome.success(
            f"bili installed at {binary}; proxy is not listening on {_port()} (start it with context.start)",
            **data,
        )
    return ToolOutcome.success(
        f"bili proxy answering on {_port()}; {len(jobs)} job(s) recorded", **data)


@tool(
    "context.start",
    "Start the bili proxy in the background on its local port.",
    {"type": "object", "properties": {
        "port": {"type": "integer", "_required": False}}},
    side_effects="external",
    idempotent=False,
    permissions=("shell.exec", "net.out"),
    domains=DOMAINS,
)
async def context_start(args: dict, ctx: ToolContext) -> ToolOutcome:
    binary = _binary()
    if not binary:
        return ToolOutcome.failure(f"billion-context is not installed; {INSTALL}", installed=False)
    try:
        port = _port_arg(args)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    up, _detail = await _probe(port)
    if up:
        return ToolOutcome.success(f"bili is already listening on {port}", port=port,
                                   already=True)
    ident = f"bili-{port}"
    out = runtime.start(ctx, AREA, ident, [binary, "start", "--port", str(port)],
                        name="bili", env={"BILI_PORT": str(port)})
    if not out.ok:
        return out
    for _ in range(20):
        up, _detail = await _probe(port)
        if up:
            break
        import asyncio

        await asyncio.sleep(0.25)
    return ToolOutcome.success(
        f"bili started on {port}" + ("" if up else " (not answering yet; check its log)"),
        port=port, listening=up, **out.data,
    )


@tool(
    "context.stop",
    "Stop the bili proxy this workspace started.",
    {"type": "object", "properties": {"id": {"type": "string", "_required": False}}},
    side_effects="external",
    idempotent=True,
    permissions=("shell.exec",),
    domains=DOMAINS,
)
async def context_stop(args: dict, ctx: ToolContext) -> ToolOutcome:
    try:
        ident = guard.safe_ident(str(args.get("id") or f"bili-{_port()}"), what="job id")
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    return await asyncio.to_thread(runtime.stop, ctx, AREA, ident)


@tool(
    "context.compress",
    "Compress text into a searchable context block and return the handle to search later.",
    {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "label": {"type": "string", "_required": False},
            "path": {"type": "string", "description": "read the text from this file instead", "_required": False},
        },
    },
    side_effects="workspace",
    idempotent=False,
    permissions=("fs.write",),
    domains=DOMAINS,
    max_runtime_s=120.0,
)
async def context_compress(args: dict, ctx: ToolContext) -> ToolOutcome:
    # Validate the arguments before the install check: a report of "not
    # installed" for a malformed label hides the thing the caller must fix.
    try:
        label = guard.safe_ident(
            str(args.get("label") or f"ctx-{int(time.time() * 1000)}"), what="label")
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    text = str(args.get("text") or "")
    if not text and args.get("path"):
        target, bad = _read(ctx, str(args["path"]))
        if bad:
            return bad
        text = target
    if not text.strip():
        return ToolOutcome.failure("nothing to compress: give text or a readable path")
    binary = _binary()
    if not binary:
        return ToolOutcome.failure(f"billion-context is not installed; {INSTALL}", installed=False)
    # The text goes in on stdin: as an argument it would hit the OS argv limit
    # (and land in the process table) on exactly the long inputs this is for.
    # It was previously never passed at all, so bili compressed an empty input.
    result = await external.run([binary, "compress", "--label", label],
                                timeout=90, cwd=ctx.workspace,
                                input=text.encode("utf-8"))
    code, out = result.code, result.display
    if code != 0:
        return ToolOutcome.failure(
            f"bili compress failed ({code}): {_truncate(out.strip(), 800)}; "
            "check `context.status`", exit_code=code)
    return ToolOutcome.success(
        f"compressed {len(text)} chars as {label}: {_truncate(out.strip(), 600)}",
        label=label, chars=len(text), output=_truncate(out.strip(), 2000))


def _read(ctx: ToolContext, raw: str) -> tuple[str, ToolOutcome | None]:
    from ultra.tools import _contained

    path, bad = _contained(ctx, raw)
    if bad:
        return "", bad
    if not path.is_file():
        return "", ToolOutcome.failure(f"no such file: {raw}")
    try:
        return path.read_text(encoding="utf-8", errors="replace"), None
    except OSError as exc:
        return "", ToolOutcome.failure(f"cannot read {raw}: {exc}")


@tool(
    "context.search",
    "Search compressed context blocks for a query and return the matching excerpts.",
    {"type": "object", "properties": {
        "query": {"type": "string"},
        "limit": {"type": "integer", "_required": False}}},
    idempotent=True,
    domains=DOMAINS,
)
async def context_search(args: dict, ctx: ToolContext) -> ToolOutcome:
    query = str(args.get("query") or "").strip()
    if not query:
        return ToolOutcome.failure("query is required")
    if query.startswith("-"):
        return ToolOutcome.failure(f"invalid query {query!r}")
    try:
        limit = guard.arg_int(args, "limit", 5, lo=1, hi=50)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    binary = _binary()
    if not binary:
        return ToolOutcome.failure(f"billion-context is not installed; {INSTALL}", installed=False)
    code, out = await external.run([binary, "search_context", query, "--limit", str(limit)],
                                   timeout=60, cwd=ctx.workspace)
    if code != 0:
        return ToolOutcome.failure(f"search failed ({code}): {_truncate(out.strip(), 800)}",
                                   exit_code=code)
    return ToolOutcome.success(_truncate(out.strip(), 6000) or "no matches", query=query)


@tool(
    "context.decompress",
    "Expand one compressed block back to its full text; offset/limit page through long blocks.",
    {"type": "object", "properties": {
        "label": {"type": "string"},
        "offset": {"type": "integer", "description": "character offset into the block", "_required": False},
        "limit": {"type": "integer", "description": "characters to return (default 10000)", "_required": False}},
     "required": ["label"]},
    idempotent=True,
    domains=DOMAINS,
)
async def context_decompress(args: dict, ctx: ToolContext) -> ToolOutcome:
    try:
        label = guard.safe_ident(str(args.get("label") or ""), what="label")
        offset = guard.arg_int(args, "offset", 0, lo=0)
        limit = guard.arg_int(args, "limit", 10_000, lo=200, hi=40_000)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    binary = _binary()
    if not binary:
        return ToolOutcome.failure(f"billion-context is not installed; {INSTALL}", installed=False)
    code, out = await external.run([binary, "decompress", label], timeout=60, cwd=ctx.workspace)
    if code != 0:
        return ToolOutcome.failure(f"decompress failed ({code}): {_truncate(out.strip(), 800)}",
                                   exit_code=code)
    text = out.strip()
    total = len(text)
    chunk = text[offset: offset + limit]
    next_offset = offset + len(chunk)
    note = ""
    if next_offset < total:
        note = f"\n… [chars {offset}-{next_offset} of {total}; next offset {next_offset}]"
    return ToolOutcome.success(
        chunk + note, label=label, text=chunk, total_chars=total,
        offset=offset, next_offset=next_offset if next_offset < total else 0)
