"""Universal built-in tools. Each one is typed, fenced and gated.

Importing this module registers every tool (side-effect at import time), so the
registry stays acyclic: tools depend on ports, never the reverse.
"""

from __future__ import annotations

import asyncio
import fnmatch
import json
import os
import re
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from ultra import external, guard, native as _native
from ultra.ports import ToolContext, ToolOutcome, tool

TEXT_SUFFIXES = {
    ".py", ".md", ".txt", ".toml", ".json", ".yaml", ".yml", ".ini", ".cfg",
    ".js", ".ts", ".tsx", ".jsx", ".html", ".css", ".sh", ".sql", ".rs", ".go",
    ".java", ".c", ".h", ".cpp", ".rb", ".php", ".csv", ".tsv", ".xml", ".svg",
}
MAX_READ = 200_000
MAX_OUTPUT = 20_000
SKIP_DIRS = {".git", ".ultra", "__pycache__", "node_modules", ".venv", "venv", ".mypy_cache"}
MAX_SEARCH_BYTES = 1_000_000
MAX_WRITE_BYTES = 10_000_000


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    """Re-validate every redirect target before following it.

    A public URL can answer 302 to ``http://127.0.0.1:8080``; validating only
    the first URL left net.out able to probe the agent host's own services.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        guard.outbound_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _contained(ctx: ToolContext, raw: str) -> tuple[Path | None, ToolOutcome | None]:
    """Resolve a user-facing path, refusing escapes and agent state.

    A refusal is a failed outcome, not an exception: a model that asks for the
    wrong path should be told so and can correct itself.
    """
    if not str(raw or "").strip():
        # Optional output arguments arrive empty; that is "use the default",
        # not a path error, so hand back a falsy value and no complaint.
        return Path(""), None
    try:
        return guard.contained(ctx.workspace, raw), None
    except ValueError as exc:
        return None, ToolOutcome.failure(str(exc))


MEMORY_SCOPES = ("session", "project", "global")


def _scope(raw: object) -> str:
    scope = str(raw or "project").strip().lower()
    if scope not in MEMORY_SCOPES:
        # An unknown scope used to be written as its own namespace, where
        # nothing ever read it again.
        raise ValueError(f"scope must be one of {', '.join(MEMORY_SCOPES)}")
    return scope


def _walk(root: Path, *, files_only: bool = True):
    """Yield paths under ``root``, pruning vendor and state directories.

    ``Path.rglob`` walks into ``node_modules`` and ``.git`` before any filter
    can run, which is why a search in a real checkout took minutes and why the
    result count was unpredictable. Pruning happens here, on the directory
    list, so those trees are never entered.
    """
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            entries = list(os.scandir(current))
        except OSError:
            continue
        for entry in entries:
            if entry.name in SKIP_DIRS:
                continue
            try:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(Path(entry.path))
                elif not files_only or entry.is_file(follow_symlinks=False):
                    yield Path(entry.path)
            except OSError:
                continue


def _state(ctx: ToolContext, raw: str) -> tuple[Path | None, ToolOutcome | None]:
    """Resolve one of the agent's own state files (``.ultra/...``)."""
    try:
        return guard.contained(ctx.workspace, raw, allow_internal=True), None
    except ValueError as exc:
        return None, ToolOutcome.failure(str(exc))


def _truncate(text: str, limit: int = MAX_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n… [truncated {len(text) - limit} chars]"


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #


@tool(
    "files.read",
    "Read a UTF-8 text file inside the workspace.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "workspace-relative path"},
            "start_line": {"type": "integer", "description": "1-based first line", "_required": False},
            "end_line": {"type": "integer", "description": "1-based last line, inclusive", "_required": False},
            "max_bytes": {"type": "integer", "description": "read cap", "_required": False},
        },
        "required": ["path"],
    },
    permissions={"fs.read"},
    domains={"general", "code-dev", "data-analysis", "research"},
)
async def files_read(args: dict, ctx: ToolContext) -> ToolOutcome:
    path, err = _contained(ctx, args["path"])
    if err:
        return err
    assert path is not None
    try:
        if not path.is_file():
            return ToolOutcome.failure(f"not a file: {args['path']}")
        try:
            limit = guard.arg_int(args, "max_bytes", MAX_READ, lo=1, hi=MAX_READ)
            first = guard.arg_int(args, "start_line", 1, lo=1)
            last = guard.arg_int(args, "end_line", 0, lo=0)
        except ValueError as exc:
            return ToolOutcome.failure(str(exc))
        size = path.stat().st_size
        # Read only the window the caller asked for, with a small margin so a
        # multi-byte character at the boundary cannot be cut in half.
        with open(path, "rb") as stream:
            data = stream.read(limit + 4)
    except OSError as exc:
        return ToolOutcome.failure(f"cannot read {args['path']}: {exc}")
    cut = len(data) > limit or size > limit
    data = data[:limit]
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        # Binary content is refused rather than mangled: line numbers on a
        # partly-decoded blob would be wrong in a way the model cannot see.
        return ToolOutcome.failure(f"not UTF-8 text: {args['path']}")
    rel = guard.relative(ctx.workspace, path)
    lines = text.splitlines()
    total = -1 if cut else len(lines)
    if first > 1 or last:
        if last and last < first:
            return ToolOutcome.failure(f"end_line ({last}) is before start_line ({first})")
        window = lines[first - 1: last or None]
        body = "\n".join(window)
        numbered = "\n".join(
            f"{number:>6}| {line}"
            for number, line in enumerate(window, first)
        )
        return ToolOutcome.success(
            _truncate(numbered or "(no lines in that range)"),
            path=rel,
            lines=len(window),
            start_line=first,
            body=body[:MAX_OUTPUT],
        )
    note = "" if not cut else f"\n… [truncated at {limit} bytes]"
    return ToolOutcome.success(
        _truncate(text) + note, path=rel, bytes=len(data), total_lines=total, truncated=cut
    )


@tool(
    "files.write",
    "Create or overwrite a text file inside the workspace.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "content": {"type": "string"},
        },
        "required": ["path", "content"],
    },
    side_effects="workspace",
    idempotent=False,
    permissions={"fs.write"},
    domains={"general", "code-dev", "data-analysis", "research", "web"},
)
async def files_write(args: dict, ctx: ToolContext) -> ToolOutcome:
    path, err = _contained(ctx, args["path"])
    if err:
        return err
    assert path is not None
    content = args.get("content")
    data = ("" if content is None else str(content)).encode("utf-8")
    if len(data) > MAX_WRITE_BYTES:
        return ToolOutcome.failure(
            f"content is {len(data)} bytes, over the {MAX_WRITE_BYTES}-byte cap")
    try:
        # Atomic: a crash mid-write must not leave a half file where a
        # working one was, and flashback must never see torn content.
        guard.atomic_write(path, data)
    except OSError as exc:
        return ToolOutcome.failure(f"cannot write {args['path']}: {exc}")
    ref = ctx.log.put_artifact(data, "text/plain") if ctx.log else None
    rel = guard.relative(ctx.workspace, path)
    return ToolOutcome(
        ok=True,
        summary=f"wrote {rel} ({len(data)} bytes)",
        data={"path": rel, "bytes": len(data)},
        artifact=ref,
    )


@tool(
    "files.edit",
    "Replace exactly one occurrence of `find` with `replace` in a workspace file.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "find": {"type": "string"},
            "replace": {"type": "string"},
        },
        "required": ["path", "find", "replace"],
    },
    side_effects="workspace",
    idempotent=False,
    permissions={"fs.write"},
    domains={"general", "code-dev"},
)
async def files_edit(args: dict, ctx: ToolContext) -> ToolOutcome:
    path, err = _contained(ctx, args["path"])
    if err:
        return err
    assert path is not None
    find = str(args.get("find", ""))
    if not find:
        return ToolOutcome.failure("'find' must not be empty")
    # Byte-level edit: read_text() normalised CRLF to LF and rewrote the whole
    # file, so editing one line silently changed every line ending in it.
    try:
        if not path.is_file():
            return ToolOutcome.failure(f"not a file: {args['path']}")
        original = await asyncio.to_thread(path.read_bytes)
    except OSError as exc:
        return ToolOutcome.failure(f"cannot read {args['path']}: {exc}")
    try:
        original.decode("utf-8")
    except UnicodeDecodeError:
        return ToolOutcome.failure(f"not UTF-8 text: {args['path']}")
    needle = find.encode("utf-8")
    count = original.count(needle)
    if count == 0:
        return ToolOutcome.failure("find string not present; read the file again before editing")
    if count > 1:
        return ToolOutcome.failure(
            f"find string is ambiguous ({count} matches); include more context"
        )
    updated = original.replace(needle, str(args.get("replace") or "").encode("utf-8"), 1)
    try:
        guard.atomic_write(path, updated)
    except OSError as exc:
        return ToolOutcome.failure(f"cannot write {args['path']}: {exc}")
    ref = ctx.log.put_artifact(updated, "text/plain") if ctx.log else None
    rel = guard.relative(ctx.workspace, path)
    return ToolOutcome(ok=True, summary=f"edited {rel}", data={"path": rel}, artifact=ref)


@tool(
    "files.list",
    "List files under a workspace directory (recursive, ignores vendor dirs).",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string", "_required": False},
            "limit": {"type": "integer", "_required": False},
        },
        "required": [],
    },
    permissions={"fs.read"},
    domains={"general", "code-dev", "data-analysis"},
)
async def files_list(args: dict, ctx: ToolContext) -> ToolOutcome:
    root_raw = args.get("path") or "."
    path, err = _contained(ctx, root_raw)
    if err:
        return err
    assert path is not None
    try:
        limit = guard.arg_int(args, "limit", 500, lo=1, hi=20_000)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    if not path.exists():
        return ToolOutcome.failure(f"no such path: {root_raw}")
    root = ctx.workspace.resolve()
    found: list[str] = []
    if path.is_file():
        found.append(guard.relative(ctx.workspace, path))
    else:
        for item in sorted(_walk(path)):
            found.append(guard.relative(ctx.workspace, item))
            if len(found) >= limit:
                break
    return ToolOutcome.success(
        "\n".join(found) or "(no files)", paths=found, truncated=len(found) >= limit
    )


@tool(
    "files.search",
    "Regex search across workspace text files, returning path:line matches.",
    {
        "type": "object",
        "properties": {
            "pattern": {"type": "string"},
            "glob": {"type": "string", "_required": False},
            "limit": {"type": "integer", "_required": False},
        },
        "required": ["pattern"],
    },
    permissions={"fs.read"},
    domains={"general", "code-dev", "research"},
)
async def files_search(args: dict, ctx: ToolContext) -> ToolOutcome:
    try:
        regex = re.compile(args["pattern"])
    except re.error as exc:
        return ToolOutcome.failure(f"invalid regex: {exc}")
    glob = args.get("glob") or "**/*"
    try:
        limit = guard.arg_int(args, "limit", 80, lo=1, hi=5_000)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    # A bare suffix such as "*.py" is a common way to ask; make it match at
    # any depth rather than only in the workspace root. ``fnmatch`` reads
    # ``**/`` as a literal directory, so the depth-free form is tried too or
    # files in the workspace root would never match.
    literal = _native.is_literal(args["pattern"])
    patterns = [glob]
    if glob and "/" not in glob and not glob.startswith("**"):
        patterns = [f"**/{glob}", glob]
    elif glob.startswith("**/"):
        patterns = [glob, glob[3:]]
    root = ctx.workspace.resolve()
    hits: list[str] = []
    scanned = 0
    for item in _walk(root):
        rel = guard.relative(ctx.workspace, item)
        if not any(fnmatch.fnmatch(rel, pattern) for pattern in patterns):
            continue
        if item.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            if item.stat().st_size > MAX_SEARCH_BYTES:
                continue
            raw = await asyncio.to_thread(item.read_bytes)
        except OSError:
            continue
        scanned += 1
        remaining = limit - len(hits)
        # A literal pattern asks the same question in both engines, so the native
        # scan may answer it and report the line numbers itself; a real regex
        # stays with ``re`` so the semantics never drift. ``remaining`` is passed
        # into the scan so a large file with many matches is not read to the end
        # for a page of results the caller will never see.
        found = None
        if literal and remaining > 0:
            found = await asyncio.to_thread(
                _native.grep_matches,
                raw.decode("utf-8", "ignore"),
                args["pattern"],
                limit=remaining,
            )
        if found is None:
            found = []
            if remaining > 0:
                for number, line in enumerate(
                    raw.decode("utf-8", "ignore").splitlines(), 1
                ):
                    if regex.search(line):
                        found.append((number, line))
                        if len(found) >= remaining:
                            break
        for number, line in found:
            hits.append(f"{rel}:{number}: {line.strip()[:200]}")
            if len(hits) >= limit:
                break
        if len(hits) >= limit:
            break
    return ToolOutcome.success(
        "\n".join(hits) or "(no matches)",
        matches=hits,
        scanned=scanned,
        truncated=len(hits) >= limit,
    )


# --------------------------------------------------------------------------- #
# Execution
# --------------------------------------------------------------------------- #


@tool(
    "shell.run",
    "Run a shell command in the workspace. Use for tests, builds, git, and CLI tools.",
    {
        "type": "object",
        "properties": {
            "command": {"type": "string"},
            "timeout_s": {"type": "integer", "_required": False},
        },
        "required": ["command"],
    },
    side_effects="destructive",
    idempotent=False,
    permissions={"shell.exec"},
    domains={"general", "code-dev"},
    max_runtime_s=180.0,
)
async def shell_run(args: dict, ctx: ToolContext) -> ToolOutcome:
    command = str(args.get("command", ""))
    if not command.strip():
        return ToolOutcome.failure("command must not be empty")
    try:
        timeout = guard.arg_float(args, "timeout_s", 60.0, lo=0.5, hi=170.0)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    # One implementation for every child process: allowlisted environment,
    # own session so a timeout kills the whole group, capped output.
    result = await external.run(
        command,
        timeout=timeout,
        cwd=ctx.workspace,
        env={"PYTHONUNBUFFERED": "1"},
        shell=True,
    )
    text = result.display
    data = {
        "exit_code": result.code,
        "output": _truncate(text, 8000),
        "truncated": result.truncated,
        "timed_out": result.timed_out,
    }
    if result.timed_out:
        return ToolOutcome.failure(
            f"command timed out after {timeout:.0f}s and was killed: {command}", **data
        )
    summary = f"$ {command}\nexit={result.code}\n{_truncate(text)}"
    outcome = ToolOutcome(
        ok=result.code == 0,
        summary=summary,
        data=data,
        status="ok" if result.code == 0 else "error",
    )
    if result.code != 0:
        outcome.error = f"exit code {result.code}"
    return outcome


@tool(
    "python.run",
    "Execute a Python 3 script in the workspace (written to .ultra/runs and run).",
    {
        "type": "object",
        "properties": {
            "code": {"type": "string"},
            "timeout_s": {"type": "integer", "_required": False},
        },
        "required": ["code"],
    },
    side_effects="destructive",
    idempotent=False,
    permissions={"python.exec"},
    domains={"general", "code-dev", "data-analysis"},
    max_runtime_s=180.0,
)
async def python_run(args: dict, ctx: ToolContext) -> ToolOutcome:
    code = str(args.get("code", ""))
    if not code.strip():
        return ToolOutcome.failure("code must not be empty")
    try:
        timeout = guard.arg_float(args, "timeout_s", 60.0, lo=0.5, hi=170.0)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    run_dir = ctx.workspace / ".ultra" / "runs"
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        # A unique name per run: two agents in one process used to overwrite
        # each other's script and execute the wrong code.
        handle, raw = tempfile.mkstemp(prefix="run_", suffix=".py", dir=str(run_dir))
        script = Path(raw)
        with os.fdopen(handle, "wb") as stream:
            stream.write(code.encode("utf-8"))
    except OSError as exc:
        return ToolOutcome.failure(f"could not write the script: {exc}")
    result = await external.run(
        [sys.executable, str(script)],
        timeout=timeout,
        cwd=ctx.workspace,
        env={"PYTHONUNBUFFERED": "1"},
    )
    text = result.display
    data = {
        "exit_code": result.code,
        "output": _truncate(text, 8000),
        "script": str(script),
        "timed_out": result.timed_out,
    }
    if result.timed_out:
        return ToolOutcome.failure(f"python timed out after {timeout:.0f}s and was killed", **data)
    return ToolOutcome(
        ok=result.code == 0,
        summary=f"python exit={result.code}\n{_truncate(text)}",
        data=data,
        status="ok" if result.code == 0 else "error",
        error=None if result.code == 0 else f"exit code {result.code}",
    )


# --------------------------------------------------------------------------- #
# Network
# --------------------------------------------------------------------------- #


@tool(
    "http.fetch",
    "Fetch a URL and return text (HTML is returned raw, truncated).",
    {
        "type": "object",
        "properties": {
            "url": {"type": "string"},
            "max_bytes": {"type": "integer", "_required": False},
        },
        "required": ["url"],
    },
    side_effects="external",
    idempotent=True,
    permissions={"net.out"},
    domains={"general", "research", "web"},
    max_runtime_s=60.0,
)
async def http_fetch(args: dict, ctx: ToolContext) -> ToolOutcome:
    try:
        # Also refuses a private/loopback host: net.out is for the internet, not
        # for reaching back into the agent's own services.
        url = guard.outbound_url(args.get("url", ""))
        limit = guard.arg_int(args, "max_bytes", 100_000, lo=1, hi=2_000_000)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))

    def fetch() -> tuple[int, str, str]:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "ultra-agent/2.0 (+https://github.com/sarkarsachib/Ultra)"},
        )
        opener = urllib.request.build_opener(_SafeRedirect)
        with opener.open(req, timeout=30) as response:
            return response.status, response.headers.get("content-type", ""), response.read(limit).decode(
                "utf-8", "replace"
            )

    try:
        status, ctype, body = await asyncio.to_thread(fetch)
    except urllib.error.HTTPError as exc:  # type: ignore[attr-defined]
        return ToolOutcome.failure(f"HTTP {exc.code} for {url}")
    except ValueError as exc:
        return ToolOutcome.failure(f"fetch refused: {exc}")
    except Exception as exc:  # noqa: BLE001 - network failure must not kill the turn
        return ToolOutcome.failure(f"fetch failed: {type(exc).__name__}: {exc}")
    return ToolOutcome.success(
        _truncate(f"HTTP {status} {ctype}\n\n{body}"),
        url=url,
        status=status,
        content_type=ctype,
        bytes=len(body),
    )


@tool(
    "web.search",
    "Search the web (DuckDuckGo HTML endpoint) and return titles, URLs and snippets.",
    {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "limit": {"type": "integer", "_required": False},
        },
        "required": ["query"],
    },
    side_effects="external",
    idempotent=True,
    permissions={"net.out"},
    domains={"general", "research", "web"},
    max_runtime_s=60.0,
)
async def web_search(args: dict, ctx: ToolContext) -> ToolOutcome:
    import html

    query = str(args.get("query", "")).strip()
    if not query:
        return ToolOutcome.failure("query must not be empty")
    try:
        limit = guard.arg_int(args, "limit", 8, lo=1, hi=20)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote(query)

    def fetch() -> str:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 ultra-agent"})
        with urllib.request.urlopen(req, timeout=30) as response:
            return response.read(500_000).decode("utf-8", "replace")

    try:
        page = await asyncio.to_thread(fetch)
    except Exception as exc:  # noqa: BLE001
        return ToolOutcome.failure(f"search unavailable: {type(exc).__name__}: {exc}")

    def clean(raw: str) -> str:
        return html.unescape(re.sub(r"<[^>]+>", "", raw)).strip()

    # Parse each result block as a unit. Two independent findall passes used to
    # pair the second title with the first snippet whenever a block had no
    # snippet, which silently mis-attributed every snippet after it.
    results = []
    blocks = re.split(r'class="result__body"', page)
    if len(blocks) == 1:
        blocks = re.split(r"<div class=\"result\"", page)
    for block in blocks[1:]:
        href_match = re.search(
            r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', block, flags=re.S
        )
        if href_match is None:
            continue
        href, title = href_match.group(1), href_match.group(2)
        parsed = urllib.parse.urlparse(href)
        target = href
        if "uddg=" in href:
            target = urllib.parse.unquote(
                urllib.parse.parse_qs(parsed.query).get("uddg", [href])[0]
            )
        snippet_match = re.search(
            r'class="result__snippet"[^>]*>(.*?)</(?:a|div)>', block, flags=re.S
        )
        snippet = clean(snippet_match.group(1)) if snippet_match else ""
        results.append({"title": clean(title), "url": target, "snippet": snippet})
        if len(results) >= limit:
            break

    if not results:
        return ToolOutcome.failure("no results parsed (provider layout changed or blocked)")
    rendered = "\n".join(
        f"{i + 1}. {r['title']}\n   {r['url']}\n   {r['snippet']}" for i, r in enumerate(results)
    )
    return ToolOutcome.success(rendered, results=results)


# --------------------------------------------------------------------------- #
# Memory
# --------------------------------------------------------------------------- #


@tool(
    "memory.remember",
    "Persist a durable fact for later recall (scope: session|project|global).",
    {
        "type": "object",
        "properties": {
            "key": {"type": "string"},
            "value": {"type": "string"},
            "scope": {"type": "string", "enum": ["session", "project", "global"], "_required": False},
        },
        "required": ["key", "value"],
    },
    permissions={"memory.write"},
    domains={"general", "research", "code-dev"},
)
async def memory_remember(args: dict, ctx: ToolContext) -> ToolOutcome:
    key = str(args.get("key", "")).strip()
    value = str(args.get("value", ""))
    if not key:
        return ToolOutcome.failure("key must not be empty")
    if not value.strip():
        return ToolOutcome.failure("value must not be empty")
    try:
        scope = _scope(args.get("scope"))
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    if ctx.log is None:
        return ToolOutcome.failure("no store available for memories")
    try:
        mem_id = ctx.log.remember(scope, key, value)
    except Exception as exc:  # noqa: BLE001 - a store failure is not a crash
        return ToolOutcome.failure(f"could not remember {key}: {exc}")
    return ToolOutcome.success(f"remembered {key} in {scope}", id=mem_id, scope=scope)


@tool(
    "memory.recall",
    "Recall persisted facts matching a query.",
    {
        "type": "object",
        "properties": {
            "query": {"type": "string", "_required": False},
            "scope": {"type": "string", "enum": ["session", "project", "global"], "_required": False},
            "limit": {"type": "integer", "_required": False},
        },
        "required": [],
    },
    permissions={"memory.read"},
    domains={"general", "research", "code-dev"},
)
async def memory_recall(args: dict, ctx: ToolContext) -> ToolOutcome:
    try:
        scope = _scope(args.get("scope"))
        limit = guard.arg_int(args, "limit", 10, lo=1, hi=200)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    query = str(args.get("query") or "")
    try:
        rows = ctx.log.recall(scope, query, limit) if ctx.log else []
    except Exception as exc:  # noqa: BLE001
        return ToolOutcome.failure(f"could not recall from {scope}: {exc}")
    if not rows:
        return ToolOutcome.success("(nothing remembered)", rows=[], scope=scope)
    text = "\n".join(f"- {r['key']}: {r['value']}" for r in rows)
    return ToolOutcome.success(text, rows=rows, scope=scope)


# --------------------------------------------------------------------------- #
# Delegation and termination
# --------------------------------------------------------------------------- #


@tool(
    "agent.spawn",
    "Delegate a self-contained subtask to a child agent with a narrower toolset and budget.",
    {
        "type": "object",
        "properties": {
            "task": {"type": "string"},
            "toolsets": {"type": "array", "items": {"type": "string"}, "_required": False},
            "max_steps": {"type": "integer", "_required": False},
        },
        "required": ["task"],
    },
    permissions={"agent.spawn"},
    domains={"general", "research", "code-dev", "data-analysis"},
    max_runtime_s=600.0,
)
async def agent_spawn(args: dict, ctx: ToolContext) -> ToolOutcome:
    if ctx.agent is None:
        return ToolOutcome.failure("no parent agent available for delegation")
    task = str(args.get("task", "")).strip()
    if not task:
        return ToolOutcome.failure("task must not be empty")
    requested = args.get("toolsets") or ["files", "web"]
    if not isinstance(requested, list) or not all(isinstance(n, str) and n for n in requested):
        return ToolOutcome.failure("toolsets must be an array of toolset names")
    # A child may use fewer tools than its parent, never more: an arbitrary
    # name here used to be handed straight to the child's tool resolution.
    parent_sets = getattr(ctx.agent, "toolsets_override", None) or []
    from ultra.ports import TOOLSETS

    unknown = [n for n in requested if n not in TOOLSETS]
    if unknown:
        return ToolOutcome.failure(
            f"unknown toolset(s): {', '.join(sorted(unknown))}; "
            f"available: {', '.join(sorted(TOOLSETS))}"
        )
    if parent_sets:
        widened = [n for n in requested if n not in parent_sets]
        if widened:
            return ToolOutcome.failure(
                f"a subagent may not widen its toolset: {', '.join(sorted(widened))}"
            )
    try:
        max_steps = guard.arg_int(args, "max_steps", 12, lo=1, hi=50)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    result = await ctx.agent.spawn_subagent(
        task=task,
        toolsets=list(requested),
        max_steps=max_steps,
    )
    return ToolOutcome(
        ok=result.get("status") != "error",
        summary=f"subagent {result.get('status')}: {result.get('summary', '')}",
        data=result,
        status="ok" if result.get("status") != "error" else "error",
    )


@tool(
    "finish",
    "Declare the task complete with a summary of what was actually produced.",
    {
        "type": "object",
        "properties": {"summary": {"type": "string"}},
        "required": ["summary"],
    },
    permissions=set(),
    domains={"general", "code-dev", "data-analysis", "research", "web", "planning"},
)
async def finish(args: dict, ctx: ToolContext) -> ToolOutcome:
    return ToolOutcome.success(args.get("summary") or "done", summary_text=args.get("summary", ""))
