"""codegraph: the repository as a graph, not as a pile of files.

A file-by-file search answers "where is this string". ``codegraph`` answers
"what calls this, what does this depend on, what breaks if this changes" -- it
indexes the tree into a graph once, keeps it in sync as files change, and
exposes exploration as a tool.

The index lives in ``.codegraph/`` inside the workspace, so it travels with the
project and a later turn does not have to rebuild it.
"""

from __future__ import annotations

import time

from ultra import external, guard
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _truncate

DOMAINS = {"code-dev", "general", "data-analysis"}
OBJ = {"type": "object", "properties": {}}
INSTALL = ("npm i -g @colbymchenry/codegraph, or "
           "curl -fsSL https://raw.githubusercontent.com/colbymchenry/codegraph/main/install.sh | sh")


def _binary() -> str | None:
    return external.which("codegraph", "CODEGRAPH_BIN")


def _spot(ctx: ToolContext):
    return ctx.workspace.resolve() / ".codegraph"


@tool(
    "codegraph.status",
    "Report whether codegraph is installed, whether this workspace is indexed and how big the graph is.",
    OBJ,
    idempotent=True,
    domains=DOMAINS,
)
async def codegraph_status(args: dict, ctx: ToolContext) -> ToolOutcome:
    binary = _binary()
    indexed = _spot(ctx).is_dir()
    if binary is None:
        return ToolOutcome.failure(f"codegraph is not installed; {INSTALL}",
                                   installed=False, indexed=indexed)
    code, out = await external.run([binary, "status"], timeout=60, cwd=ctx.workspace)
    detail = _truncate(out.strip(), 2000)
    data = {"installed": True, "binary": binary, "indexed": indexed, "detail": detail}
    if code != 0:
        if "not initialized" in detail.lower() or "no index" in detail.lower():
            return ToolOutcome.success("codegraph is installed; this workspace is not indexed "
                                       "(run codegraph.index)", **data)
        return ToolOutcome.failure(f"codegraph status failed: {detail}", **data)
    return ToolOutcome.success(detail or "codegraph index is current", **data)


@tool(
    "codegraph.index",
    "Build or refresh the code graph for this workspace.",
    {"type": "object", "properties": {
        "rebuild": {"type": "boolean", "description": "drop the index and rebuild from scratch", "_required": False}}},
    side_effects="workspace",
    idempotent=False,
    permissions=("fs.write", "shell.exec"),
    domains=DOMAINS,
    max_runtime_s=900.0,
)
async def codegraph_index(args: dict, ctx: ToolContext) -> ToolOutcome:
    # Argument checks come first: "not installed" must not hide a bad argument.
    try:
        rebuild = guard.arg_flag(args, "rebuild")
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    binary = _binary()
    if binary is None:
        return ToolOutcome.failure(f"codegraph is not installed; {INSTALL}", installed=False)
    started = time.time()
    if rebuild and _spot(ctx).is_dir():
        init_code, init_out = await external.run([binary, "uninit"], timeout=120, cwd=ctx.workspace)
        if init_code != 0:
            return ToolOutcome.failure(f"cannot clear the old index: {_truncate(init_out, 800)}")
    if not _spot(ctx).is_dir():
        code, out = await external.run([binary, "init"], timeout=600, cwd=ctx.workspace)
        action = "init"
    else:
        code, out = await external.run([binary, "index"], timeout=870, cwd=ctx.workspace)
        action = "index"
    duration = round(time.time() - started, 1)
    detail = _truncate(out.strip(), 3000)
    if code != 0:
        return ToolOutcome.failure(f"codegraph {action} failed ({code}): {detail}",
                                   action=action, duration_s=duration)
    return ToolOutcome.success(f"codegraph {action} finished in {duration}s: {_truncate(detail, 600)}",
                               action=action, duration_s=duration, output=detail)


@tool(
    "codegraph.explore",
    "Explore the code graph around a symbol, file or question -- callers, callees and dependencies.",
    {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "depth": {"type": "integer", "_required": False},
        },
        "required": ["query"],
    },
    idempotent=True,
    domains=DOMAINS,
)
async def codegraph_explore(args: dict, ctx: ToolContext) -> ToolOutcome:
    query = str(args.get("query") or "").strip()
    if not query:
        return ToolOutcome.failure("query is required")
    if query.startswith("-"):
        return ToolOutcome.failure(f"invalid query {query!r}")
    try:
        depth = guard.arg_int(args, "depth", 0, lo=0, hi=10)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    binary = _binary()
    if binary is None:
        return ToolOutcome.failure(f"codegraph is not installed; {INSTALL}", installed=False)
    argv = [binary, "explore", query]
    if depth:
        argv += ["--depth", str(depth)]
    code, out = await external.run(argv, timeout=180, cwd=ctx.workspace)
    if code != 0:
        return ToolOutcome.failure(
            f"codegraph explore failed ({code}): {_truncate(out.strip(), 1200)}; "
            "if the index is missing, run codegraph.index", exit_code=code)
    return ToolOutcome.success(_truncate(out.strip(), 8000) or "no matches", query=query)


@tool(
    "codegraph.upgrade",
    "Check for or install a newer codegraph, keeping the installed index.",
    {"type": "object", "properties": {"check_only": {"type": "boolean", "_required": False}}},
    side_effects="external",
    idempotent=True,
    permissions=("shell.exec", "net.out"),
    domains=DOMAINS,
    max_runtime_s=300.0,
)
async def codegraph_upgrade(args: dict, ctx: ToolContext) -> ToolOutcome:
    binary = _binary()
    if binary is None:
        return ToolOutcome.failure(f"codegraph is not installed; {INSTALL}", installed=False)
    argv = [binary, "upgrade"]
    if guard.arg_flag(args, "check_only"):
        argv.append("--check")
    code, out = await external.run(argv, timeout=240)
    detail = _truncate(out.strip(), 2000)
    if code != 0:
        return ToolOutcome.failure(f"upgrade failed ({code}): {detail}", exit_code=code)
    return ToolOutcome.success(detail or "codegraph is up to date", exit_code=code)
