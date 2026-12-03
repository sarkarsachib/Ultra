"""Flowsint: graph research for the questions a search box cannot answer.

Flowsint is a self-hosted stack -- FastAPI in front of Neo4j -- that runs
enrichers over a seed (a domain, an IP, an ASN, a CIDR, a social handle, an
email, a phone, an organisation, a wallet) and stores what they return as a
graph. Following the graph is the point: one domain becomes its DNS records,
those become addresses, the addresses become an ASN, and the picture is in the
edges.

The stack is compose, so these tools start and stop it, report health, create an
investigation, run an enricher and read back the nodes. Secrets come from the
environment (``FLOWSINT_*``), never from an argument.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from ultra import external, guard
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _truncate

AREA = "flowsint"
DOMAINS = {"research", "general", "web", "data-analysis"}
OBJ = {"type": "object", "properties": {}}
INSTALL = "git clone https://github.com/reconurge/flowsint (needs Docker or kiri compose)"
DEFAULT_URL = "http://localhost:5173"
MAX_BODY = 4 << 20
ENRICHERS = (
    "domain", "ip", "asn", "cidr", "social", "organisation", "crypto",
    "website", "email", "phone", "individual",
)


def _url() -> str:
    return os.environ.get("FLOWSINT_URL") or DEFAULT_URL


def _token() -> str:
    return os.environ.get("FLOWSINT_TOKEN") or ""


def _repo(ctx: ToolContext) -> Path | None:
    raw = os.environ.get("FLOWSINT_DIR") or ""
    candidates = [Path(raw) if raw else None, ctx.workspace / "flowsint",
                  ctx.workspace.resolve()]
    for candidate in candidates:
        if candidate is None:
            continue
        if (candidate / "docker-compose.prod.yml").is_file() or (candidate / "docker-compose.yml").is_file():
            return candidate
    return None


def _spot(ctx: ToolContext, args: dict) -> tuple[Path | None, ToolOutcome | None]:
    """The checkout to run from: an explicit ``dir`` (inside the workspace) or FLOWSINT_DIR."""
    raw = str(args.get("dir") or "").strip()
    if not raw:
        return _repo(ctx), None
    try:
        return guard.contained(ctx.workspace, raw, must_exist=True), None
    except ValueError as exc:
        return None, ToolOutcome.failure(str(exc))


def _compose(ctx: ToolContext) -> list[str] | None:
    from ultra.tools_kiri import _base

    base = _base()
    return [*base, "compose"] if base else None


def _request_blocking(path: str, *, method: str = "GET", body: dict | None = None,
                     timeout: float = 20.0) -> tuple[int, object | None, str]:
    url = _url().rstrip("/") + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("accept", "application/json")
    if data is not None:
        req.add_header("content-type", "application/json")
    token = _token()
    if token:
        req.add_header("authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(MAX_BODY).decode("utf-8", "replace")
            return resp.status, external.parse_json(raw), raw
    except urllib.error.HTTPError as exc:
        raw = exc.read(MAX_BODY).decode("utf-8", "replace") if exc.fp else ""
        return exc.code, external.parse_json(raw), raw
    except (urllib.error.URLError, OSError) as exc:
        return 0, None, str(exc)


async def _request(path: str, *, method: str = "GET", body: dict | None = None,
                   timeout: float = 20.0) -> tuple[int, object | None, str]:
    """Fetch a Flowsint API path off the event loop."""
    return await asyncio.to_thread(_request_blocking, path, method=method, body=body, timeout=timeout)


@tool(
    "flowsint.status",
    "Report whether the Flowsint stack is reachable, its version and the compose project here.",
    OBJ,
    idempotent=True,
    domains=DOMAINS,
)
async def flowsint_status(args: dict, ctx: ToolContext) -> ToolOutcome:
    code, payload, raw = await _request("/api/health", timeout=8)
    repo = _repo(ctx)
    data = {"url": _url(), "reachable": code == 200, "repo": str(repo) if repo else "",
            "detail": _truncate(raw, 600), "compose": bool(_compose(ctx))}
    if code != 200:
        hint = "" if repo else "; clone Flowsint first and set FLOWSINT_DIR"
        return ToolOutcome.failure(
            f"Flowsint is not answering at {_url()} ({code or 'unreachable'}){hint}", **data)
    return ToolOutcome.success(f"Flowsint answering at {_url()}", health=payload, **data)


@tool(
    "flowsint.up",
    "Start the Flowsint stack (compose) in the background and wait for the API.",
    {"type": "object", "properties": {
        "dir": {"type": "string", "description": "checkout to run from", "_required": False},
        "prod": {"type": "boolean", "description": "use docker-compose.prod.yml", "_required": False}}},
    side_effects="external",
    idempotent=False,
    permissions=("shell.exec", "net.out"),
    domains=DOMAINS,
    max_runtime_s=900.0,
)
async def flowsint_up(args: dict, ctx: ToolContext) -> ToolOutcome:
    compose = _compose(ctx)
    if compose is None:
        return ToolOutcome.failure(
            f"no container backend: {INSTALL}", installed=False)
    spot, bad = _spot(ctx, args)
    if bad:
        return bad
    if spot is None or not spot.is_dir():
        return ToolOutcome.failure(
            "no Flowsint checkout found; pass dir or set FLOWSINT_DIR")
    prod = guard.arg_flag(args, "prod", True)
    filename = "docker-compose.prod.yml" if prod else "docker-compose.yml"
    if not (spot / filename).is_file():
        return ToolOutcome.failure(f"{filename} is missing in {spot}")
    code, out = await external.run(
        [*compose, "-f", filename, "up", "-d"], timeout=600, cwd=spot)
    if code != 0:
        return ToolOutcome.failure(f"compose up failed ({code}): {_truncate(out.strip(), 1500)}",
                                   exit_code=code)
    for _ in range(30):
        status, _payload, _raw = await _request("/api/health", timeout=4)
        if status == 200:
            return ToolOutcome.success(f"Flowsint is up at {_url()}",
                                       url=_url(), output=_truncate(out.strip(), 1000))
        import asyncio

        await asyncio.sleep(1.0)
    return ToolOutcome.success(
        f"compose started but {_url()} is not answering yet; check `flowsint.logs`",
        url=_url(), output=_truncate(out.strip(), 1000))


@tool(
    "flowsint.down",
    "Stop the Flowsint stack, keeping its volumes.",
    {"type": "object", "properties": {"dir": {"type": "string", "_required": False}}},
    side_effects="destructive",
    idempotent=False,
    permissions=("shell.exec",),
    domains=DOMAINS,
    max_runtime_s=300.0,
)
async def flowsint_down(args: dict, ctx: ToolContext) -> ToolOutcome:
    compose = _compose(ctx)
    if compose is None:
        return ToolOutcome.failure(f"no container backend: {INSTALL}", installed=False)
    spot, bad = _spot(ctx, args)
    if bad:
        return bad
    if spot is None:
        return ToolOutcome.failure("no Flowsint checkout found; pass dir or set FLOWSINT_DIR")
    filename = "docker-compose.prod.yml" if (spot / "docker-compose.prod.yml").is_file() else "docker-compose.yml"
    code, out = await external.run([*compose, "-f", filename, "down"], timeout=240, cwd=spot)
    if code != 0:
        return ToolOutcome.failure(f"compose down failed ({code}): {_truncate(out.strip(), 1200)}")
    return ToolOutcome.success("Flowsint stopped (volumes kept)", output=_truncate(out.strip(), 800))


@tool(
    "flowsint.logs",
    "Read the tail of the Flowsint API service logs.",
    {"type": "object", "properties": {
        "dir": {"type": "string", "_required": False},
        "tail": {"type": "integer", "_required": False}}},
    idempotent=True,
    domains=DOMAINS,
)
async def flowsint_logs(args: dict, ctx: ToolContext) -> ToolOutcome:
    compose = _compose(ctx)
    if compose is None:
        return ToolOutcome.failure(f"no container backend: {INSTALL}", installed=False)
    spot, bad = _spot(ctx, args)
    if bad:
        return bad
    if spot is None:
        return ToolOutcome.failure("no Flowsint checkout found; pass dir or set FLOWSINT_DIR")
    filename = "docker-compose.prod.yml" if (spot / "docker-compose.prod.yml").is_file() else "docker-compose.yml"
    try:
        tail = guard.arg_int(args, "tail", 120, lo=1, hi=2000)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    code, out = await external.run(
        [*compose, "-f", filename, "logs", "--tail", str(tail)], timeout=90, cwd=spot)
    if code != 0:
        return ToolOutcome.failure(_truncate(out.strip(), 1500))
    return ToolOutcome.success(_truncate(out.strip(), 8000) or "(no logs)")


@tool(
    "flowsint.investigate",
    "Create an investigation for a seed and list the enrichers Flowsint offers.",
    {"type": "object", "properties": {
        "seed": {"type": "string", "description": "domain, ip, email, handle, wallet…"},
        "kind": {"type": "string", "enum": list(ENRICHERS), "_required": False},
        "name": {"type": "string", "_required": False}}},
    side_effects="external",
    idempotent=False,
    permissions=("net.out",),
    domains=DOMAINS,
)
async def flowsint_investigate(args: dict, ctx: ToolContext) -> ToolOutcome:
    seed = str(args.get("seed") or "").strip()
    if not seed:
        return ToolOutcome.failure("seed is required")
    kind = str(args.get("kind") or "domain")
    body = {"seed": seed, "type": kind, "name": str(args.get("name") or f"{kind}:{seed}")}
    code, payload, raw = await _request("/api/investigations", method="POST", body=body, timeout=30)
    if code in {0, 404, 405}:
        return ToolOutcome.failure(
            f"Flowsint API did not accept the investigation ({code}): {_truncate(raw, 600)}; "
            "check flowsint.status and FLOWSINT_TOKEN", exit_code=code)
    if code >= 400:
        return ToolOutcome.failure(f"create failed ({code}): {_truncate(raw, 800)}", exit_code=code)
    ident = payload.get("id") if isinstance(payload, dict) else None
    return ToolOutcome.success(
        f"investigation {ident or '(unnamed)'} for {kind} {seed}",
        id=ident, seed=seed, kind=kind, result=payload, enrichers=list(ENRICHERS))


@tool(
    "flowsint.enrich",
    "Run one enricher over a seed and return the graph nodes and edges it added.",
    {"type": "object", "properties": {
        "seed": {"type": "string"},
        "kind": {"type": "string", "enum": list(ENRICHERS)},
        "investigation": {"type": "string", "_required": False}},
     "required": ["seed", "kind"]},
    side_effects="external",
    idempotent=False,
    permissions=("net.out",),
    domains=DOMAINS,
    max_runtime_s=300.0,
)
async def flowsint_enrich(args: dict, ctx: ToolContext) -> ToolOutcome:
    seed = str(args.get("seed") or "").strip()
    kind = str(args.get("kind") or "").strip()
    if not seed or kind not in ENRICHERS:
        return ToolOutcome.failure(f"seed and a kind from {list(ENRICHERS)} are required")
    body = {"seed": seed, "type": kind}
    if args.get("investigation"):
        body["investigation"] = str(args["investigation"])
    code, payload, raw = await _request("/api/enrich", method="POST", body=body, timeout=180)
    if code != 200:
        return ToolOutcome.failure(
            f"enrich {kind} failed ({code or 'unreachable'}): {_truncate(raw, 1000)}",
            exit_code=code)
    nodes = payload.get("nodes") if isinstance(payload, dict) else None
    edges = payload.get("edges") if isinstance(payload, dict) else None
    return ToolOutcome.success(
        f"{kind} enriched {seed}: {len(nodes or [])} node(s), {len(edges or [])} edge(s)",
        nodes=nodes or [], edges=edges or [], result=payload)


@tool(
    "flowsint.graph",
    "Read the graph of an investigation: nodes, edges and their counts.",
    {"type": "object", "properties": {
        "investigation": {"type": "string"},
        "limit": {"type": "integer", "_required": False}},
     "required": ["investigation"]},
    idempotent=True,
    domains=DOMAINS,
)
async def flowsint_graph(args: dict, ctx: ToolContext) -> ToolOutcome:
    ident = str(args.get("investigation") or "").strip()
    if not ident:
        return ToolOutcome.failure("investigation is required")
    try:
        ident = guard.safe_ident(ident, what="investigation")
        limit = guard.arg_int(args, "limit", 100, lo=1, hi=1000)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    code, payload, raw = await _request(
        f"/api/investigations/{ident}/graph?limit={limit}", timeout=60)
    if code != 200:
        return ToolOutcome.failure(
            f"cannot read graph for {ident} ({code or 'unreachable'}): {_truncate(raw, 800)}",
            exit_code=code)
    nodes = payload.get("nodes") if isinstance(payload, dict) else None
    edges = payload.get("edges") if isinstance(payload, dict) else None
    return ToolOutcome.success(
        f"{ident}: {len(nodes or [])} node(s), {len(edges or [])} edge(s)",
        nodes=nodes or [], edges=edges or [], result=payload)
