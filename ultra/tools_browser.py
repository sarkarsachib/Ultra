"""Lightpanda: a headless browser that is not Chrome.

Lightpanda renders a page with a purpose-built engine and a CDP endpoint, so a
run can read a JavaScript page, dump it to markdown, PDF or a screenshot, or
serve a persistent browser other tools attach to -- at a fraction of the memory
of a real Chromium.

Everything here degrades honestly: without the ``lightpanda`` binary the tools
say which install command is missing rather than pretending a page was read.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import time
from pathlib import Path

from ultra import guard, runtime
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _truncate

AREA = "browser"
DOMAINS = {"general", "web", "research", "code-dev", "data-analysis", "planning"}
OBJ = {"type": "object", "properties": {}}
DUMP_FORMATS = ("html", "markdown", "png", "pdf", "structured_data")
INSTALL = "install it from https://github.com/lightpanda-io/browser (or set LIGHTPANDA_BIN)"


def _binary() -> str | None:
    override = str(Path.home() / ".cache" / "lightpanda" / "lightpanda")
    candidates = [os.environ.get("LIGHTPANDA_BIN") or "", shutil.which("lightpanda") or "", override]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    return None


async def _run(argv: list[str], timeout: float = 45.0) -> tuple[int, str]:
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            stdin=asyncio.subprocess.DEVNULL,
            env=guard.safe_env(),
            start_new_session=True,
        )
    except OSError as exc:
        return 127, f"{type(exc).__name__}: {exc}"
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return 124, f"lightpanda timed out after {timeout:.0f}s"
    return proc.returncode or 0, out.decode("utf-8", "replace")


@tool(
    "browser.status",
    "Report whether Lightpanda is installed, its version, and any served browser sessions.",
    OBJ,
    idempotent=True,
    domains=DOMAINS,
)
async def browser_status(args: dict, ctx: ToolContext) -> ToolOutcome:
    binary = _binary()
    sessions = runtime.listing(ctx, AREA)
    if binary is None:
        return ToolOutcome.failure(
            f"lightpanda is not installed; {INSTALL}",
            installed=False,
            sessions=sessions,
        )
    code, out = await _run([binary, "version"], timeout=15)
    version = _truncate(out.strip(), 200)
    return ToolOutcome.success(
        f"lightpanda {version or '(unknown version)'}; {len(sessions)} session(s)",
        installed=True,
        binary=binary,
        version=version,
        sessions=sessions,
    )


@tool(
    "browser.fetch",
    "Render a URL with Lightpanda and return the page as markdown (default), html, png, pdf or structured data.",
    {
        "type": "object",
        "properties": {
            "url": {"type": "string"},
            "format": {"type": "string", "enum": list(DUMP_FORMATS), "_required": False},
            "path": {"type": "string", "description": "where to write a png/pdf dump", "_required": False},
            "wait_ms": {"type": "integer", "description": "extra time for client-side rendering", "_required": False},
            "timeout": {"type": "number", "_required": False},
        },
        "required": ["url"],
    },
    side_effects="external",
    permissions=("net.out",),
    domains=DOMAINS,
    max_runtime_s=120.0,
)
async def browser_fetch(args: dict, ctx: ToolContext) -> ToolOutcome:
    # Arguments first, binary second: with lightpanda missing, a caller passing
    # a private URL or a bad format should still be told what it got wrong.
    try:
        url = guard.outbound_url(args.get("url"))
        timeout = guard.arg_float(args, "timeout", 45.0, lo=5.0, hi=120.0)
        wait = guard.arg_int(args, "wait_ms", 0, lo=0, hi=30_000)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    fmt = str(args.get("format") or "markdown").strip().lower()
    if fmt not in DUMP_FORMATS:
        return ToolOutcome.failure(f"format must be one of {list(DUMP_FORMATS)}")
    binary = _binary()
    if binary is None:
        return ToolOutcome.failure(f"lightpanda is not installed; {INSTALL}")
    argv = [binary, "fetch", "--dump", fmt]
    if wait:
        argv += ["--wait-ms", str(wait)]
    argv.append(url)

    target: Path | None = None
    if fmt in {"png", "pdf"}:
        default = f".ultra/{AREA}/dump-{int(time.time() * 1000)}.{fmt}"
        target = runtime.inside(ctx, str(args.get("path") or default))
        if target is None:
            return ToolOutcome.failure("path must stay inside the workspace")
        target.parent.mkdir(parents=True, exist_ok=True)
        argv += ["--output", str(target)]

    code, out = await _run(argv, timeout=timeout)
    if code != 0:
        return ToolOutcome.failure(
            f"lightpanda fetch failed (exit {code}): {_truncate(out, 600)}", url=url, format=fmt
        )
    if target is not None:
        if not target.is_file():
            return ToolOutcome.failure("lightpanda reported success but wrote no file", url=url)
        rel = str(target.relative_to(ctx.workspace.resolve()))
        return ToolOutcome.success(
            f"{fmt} of {url} written to {rel} ({target.stat().st_size} bytes)",
            url=url,
            format=fmt,
            path=rel,
            artifact=rel,
            bytes=target.stat().st_size,
        )
    body = _truncate(out.strip(), 40_000)
    if fmt == "structured_data":
        try:
            data = json.loads(body)
        except ValueError:
            data = None
        if data is not None:
            return ToolOutcome.success(f"{len(data) if hasattr(data, '__len__') else 0} structured blocks from {url}",
                                       url=url, format=fmt, data=data)
    return ToolOutcome.success(
        f"{fmt} of {url}: {len(out)} chars",
        url=url,
        format=fmt,
        content=body,
        chars=len(out),
    )


@tool(
    "browser.serve",
    "Start a persistent Lightpanda CDP server other clients can attach to; returns the endpoint.",
    {
        "type": "object",
        "properties": {
            "port": {"type": "integer", "_required": False},
            "host": {"type": "string", "_required": False},
            "name": {"type": "string", "_required": False},
        },
    },
    side_effects="destructive",
    idempotent=False,
    permissions=("shell.exec", "net.out"),
    domains=DOMAINS,
)
async def browser_serve(args: dict, ctx: ToolContext) -> ToolOutcome:
    binary = _binary()
    if binary is None:
        return ToolOutcome.failure(f"lightpanda is not installed; {INSTALL}")
    host = str(args.get("host") or "127.0.0.1").strip()
    port = guard.arg_int(args, "port", 9222)
    if not 1024 <= port <= 65535:
        return ToolOutcome.failure("port must be between 1024 and 65535")
    ident = f"lp{int(time.time() * 1000)}"
    out = runtime.start(
        ctx,
        AREA,
        ident,
        [binary, "serve", "--host", host, "--port", str(port)],
        name=str(args.get("name") or f"lightpanda:{port}"),
    )
    if not out.ok:
        return out
    out.data["endpoint"] = f"http://{host}:{port}"
    out.summary = f"{out.summary}; CDP at {out.data['endpoint']}"
    return out


@tool(
    "browser.sessions",
    "List served Lightpanda browsers with their pid, endpoint and liveness.",
    OBJ,
    idempotent=True,
    domains=DOMAINS,
)
async def browser_sessions(args: dict, ctx: ToolContext) -> ToolOutcome:
    rows = runtime.listing(ctx, AREA)
    if not rows:
        return ToolOutcome.success("no served browsers", sessions=[])
    text = "\n".join(
        f"{r.get('id')} pid {r.get('pid')} {'up' if r.get('alive') else 'gone'} {r.get('name')}"
        for r in rows
    )
    return ToolOutcome.success(text, sessions=rows, count=len(rows))


@tool(
    "browser.stop",
    "Stop a served Lightpanda browser by id.",
    {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
    side_effects="destructive",
    idempotent=False,
    permissions=("shell.exec",),
    domains=DOMAINS,
)
async def browser_stop(args: dict, ctx: ToolContext) -> ToolOutcome:
    return await asyncio.to_thread(runtime.stop, ctx, AREA, str(args.get("id") or "").strip())


@tool(
    "browser.agent",
    "Run one Lightpanda agent task against a URL and return its transcript.",
    {
        "type": "object",
        "properties": {
            "task": {"type": "string"},
            "url": {"type": "string", "_required": False},
            "timeout": {"type": "number", "_required": False},
        },
        "required": ["task"],
    },
    side_effects="external",
    idempotent=False,
    permissions=("net.out", "shell.exec"),
    domains=DOMAINS,
    max_runtime_s=240.0,
)
async def browser_agent(args: dict, ctx: ToolContext) -> ToolOutcome:
    binary = _binary()
    if binary is None:
        return ToolOutcome.failure(f"lightpanda is not installed; {INSTALL}")
    task = str(args.get("task") or "").strip()
    if not task:
        return ToolOutcome.failure("task is empty")
    url = str(args.get("url") or "").strip()
    if url and not url.startswith(("http://", "https://")):
        return ToolOutcome.failure("url must start with http:// or https://")
    timeout = guard.arg_float(args, "timeout", 180.0, lo=10.0, hi=240.0)
    argv = [binary, "agent", "--task", task]
    if url:
        argv += ["--url", url]
    code, out = await _run(argv, timeout=timeout)
    body = _truncate(out.strip(), 20_000)
    if code != 0:
        return ToolOutcome.failure(
            f"lightpanda agent failed (exit {code}): {_truncate(body, 600)}", task=task
        )
    return ToolOutcome.success(body or "(agent returned no output)", task=task, url=url, transcript=body)
