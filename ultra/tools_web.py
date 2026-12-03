"""Crawl, readable-text extraction and multi-engine search."""

from __future__ import annotations

import asyncio
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from ultra import guard
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _contained, _truncate

UA = "Mozilla/5.0 (compatible; ultra-agent/2.0; +https://github.com/sarkarsachib/Ultra)"
_NOISE = re.compile(r"<(script|style|noscript|svg|template)\b.*?</\1>", re.S | re.I)
_BLOCKS = re.compile(r"</?(?:p|div|br|li|tr|h[1-6]|section|article|pre|blockquote|table)\b[^>]*>", re.I)


def _fetch(url: str, limit: int = 400_000) -> tuple[int, str, str]:
    # Checked here as well as at each entry point: a crawl follows links it did
    # not choose, and urllib follows redirects on its own.
    guard.outbound_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html,*/*"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return (
            resp.status,
            resp.headers.get("content-type", ""),
            resp.read(limit).decode("utf-8", "replace"),
        )


def html_to_text(page: str) -> tuple[str, str, list[tuple[str, str]]]:
    """Return (title, readable text, links) for an HTML document."""
    title = ""
    found = re.search(r"<title[^>]*>(.*?)</title>", page, re.S | re.I)
    if found:
        title = html.unescape(re.sub(r"\s+", " ", found.group(1))).strip()
    links: list[tuple[str, str]] = []
    for href, label in re.findall(r'<a\b[^>]*href="([^"#]+)"[^>]*>(.*?)</a>', page, re.S | re.I):
        text = html.unescape(re.sub(r"<[^>]+>", " ", label)).strip()
        if text and href.startswith(("http://", "https://")):
            links.append((text[:120], href))
    body = _NOISE.sub(" ", page)
    body = _BLOCKS.sub("\n", body)
    body = html.unescape(re.sub(r"<[^>]+>", " ", body))
    lines = [re.sub(r"[ \t\xa0]+", " ", line).strip() for line in body.splitlines()]
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(line for line in lines if line)).strip()
    return title, text, links


@tool(
    "web.extract",
    "Fetch a page and return its title, readable text with tags stripped, and links.",
    {
        "type": "object",
        "properties": {
            "url": {"type": "string"},
            "max_chars": {"type": "integer", "_required": False},
            "include_links": {"type": "boolean", "_required": False},
        },
        "required": ["url"],
    },
    side_effects="external",
    idempotent=True,
    permissions={"net.out"},
    domains={"general", "research", "web"},
)
async def web_extract(args: dict, ctx: ToolContext) -> ToolOutcome:
    try:
        url = guard.outbound_url(args["url"])
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    try:
        status, ctype, page = await asyncio.to_thread(_fetch, url)
    except urllib.error.HTTPError as exc:
        return ToolOutcome.failure(f"HTTP {exc.code} for {url}")
    except Exception as exc:  # noqa: BLE001
        return ToolOutcome.failure(f"fetch failed: {type(exc).__name__}: {exc}")
    if "html" not in ctype and "xml" not in ctype:
        return ToolOutcome.success(_truncate(page), url=url, status=status, title="", chars=len(page))
    title, text, links = html_to_text(page)
    cap = guard.arg_int(args, "max_chars", 8000, lo=500, hi=40_000)
    body = text[:cap]
    if args.get("include_links", True) and links:
        body += "\n\nLinks:\n" + "\n".join(f"- {label} <{href}>" for label, href in links[:40])
    return ToolOutcome.success(
        _truncate(f"# {title or '(untitled)'}\n{url}\n\n{body}"),
        url=url,
        status=status,
        title=title,
        chars=len(text),
        links=len(links),
    )


@tool(
    "web.crawl",
    "Breadth-first crawl from a URL, extracting text; optionally saves pages to a workspace folder.",
    {
        "type": "object",
        "properties": {
            "url": {"type": "string"},
            "depth": {"type": "integer", "_required": False},
            "max_pages": {"type": "integer", "_required": False},
            "same_host": {"type": "boolean", "_required": False},
            "path": {"type": "string", "_required": False},
        },
        "required": ["url"],
    },
    side_effects="external",
    idempotent=False,
    permissions={"net.out"},
    domains={"general", "research", "web"},
    max_runtime_s=120.0,
)
async def web_crawl(args: dict, ctx: ToolContext) -> ToolOutcome:
    try:
        start = guard.outbound_url(args["url"])
        depth = guard.arg_int(args, "depth", 1, lo=0, hi=2)
        cap = guard.arg_int(args, "max_pages", 6, lo=1, hi=25)
    except ValueError as exc:
        return ToolOutcome.failure(str(exc))
    same = bool(args.get("same_host", True))
    out: Path | None = None
    if args.get("path"):
        out, err = _contained(ctx, args["path"])
        if err:
            return err
        assert out is not None
        out.mkdir(parents=True, exist_ok=True)
    host = urllib.parse.urlparse(start).hostname
    seen, queue, pages = {start}, [(start, 0)], []
    # ``cap`` bounds pages, not time: 25 pages at a 20s timeout each is longer
    # than the call's own budget, so the walk also stops at a deadline.
    deadline = time.monotonic() + 110.0
    cut_short = False
    while queue and len(pages) < cap:
        if time.monotonic() > deadline:
            cut_short = True
            break
        url, level = queue.pop(0)
        try:
            status, ctype, page = await asyncio.to_thread(_fetch, url)
        except Exception as exc:  # noqa: BLE001
            pages.append({"url": url, "status": f"error:{type(exc).__name__}", "title": "", "chars": 0})
            continue
        if "html" not in ctype:
            pages.append({"url": url, "status": status, "title": ctype.split(";")[0], "chars": len(page)})
            continue
        title, text, links = html_to_text(page)
        pages.append({"url": url, "status": status, "title": title, "chars": len(text)})
        if out is not None:
            slug = re.sub(r"[^a-z0-9]+", "-", (title or url).lower()).strip("-")[:60] or "page"
            guard.atomic_write_text(
                out / f"{len(pages):02d}-{slug}.md",
                f"# {title}\n\nSource: {url}\n\n{text}\n",
            )
        if level >= depth:
            continue
        for _, href in links:
            clean = href.split("#")[0]
            if same and urllib.parse.urlparse(clean).hostname != host:
                continue
            if clean not in seen:
                seen.add(clean)
                queue.append((clean, level + 1))
    rendered = "\n".join(
        f"{i + 1}. [{p['status']}] {p['title'] or '(untitled)'} — {p['url']} ({p['chars']} chars)"
        for i, p in enumerate(pages)
    )
    return ToolOutcome.success(
        f"crawled {len(pages)} page(s) from {start}\n{rendered}",
        pages=pages,
        path=str(out) if out else "",
        count=len(pages),
        cut_short=cut_short,
    )


def _duckduckgo(query: str, limit: int) -> list[dict]:
    page = _fetch("https://html.duckduckgo.com/html/?q=" + urllib.parse.quote(query))[2]
    out = []
    for href, title in re.findall(
        r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', page, re.S
    )[:limit]:
        target = href
        if "uddg=" in href:
            query_string = urllib.parse.urlparse(href).query
            target = urllib.parse.unquote(
                urllib.parse.parse_qs(query_string).get("uddg", [href])[0]
            )
        out.append(
            {
                "title": html.unescape(re.sub(r"<[^>]+>", "", title)).strip(),
                "url": target,
                "snippet": "",
                "engine": "duckduckgo",
            }
        )
    return out


def _wikipedia(query: str, limit: int) -> list[dict]:
    api = (
        "https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=%d&srsearch=%s"
        % (limit, urllib.parse.quote(query))
    )
    data = json.loads(_fetch(api)[2])
    return [
        {
            "title": hit.get("title", ""),
            "url": "https://en.wikipedia.org/wiki/"
            + urllib.parse.quote(str(hit.get("title", "")).replace(" ", "_")),
            "snippet": re.sub(r"<[^>]+>", "", str(hit.get("snippet", ""))),
            "engine": "wikipedia",
        }
        for hit in data.get("query", {}).get("search", [])
    ]


def _bing(query: str, limit: int) -> list[dict]:
    page = _fetch("https://www.bing.com/search?q=" + urllib.parse.quote(query))[2]
    out = []
    for block in re.findall(r'<li class="b_algo".*?</li>', page, re.S)[:limit]:
        found = re.search(r'<h2[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
        if found:
            out.append(
                {
                    "title": html.unescape(re.sub(r"<[^>]+>", "", found.group(2))).strip(),
                    "url": found.group(1),
                    "snippet": "",
                    "engine": "bing",
                }
            )
    return out


_ENGINES = {"duckduckgo": _duckduckgo, "wikipedia": _wikipedia, "bing": _bing}


@tool(
    "web.search_multi",
    "Search several engines (duckduckgo, wikipedia, bing) and merge de-duplicated results.",
    {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "engines": {"type": "array", "items": {"type": "string"}, "_required": False},
            "limit": {"type": "integer", "_required": False},
        },
        "required": ["query"],
    },
    side_effects="external",
    idempotent=True,
    permissions={"net.out"},
    domains={"general", "research", "web"},
    max_runtime_s=90.0,
)
async def web_search_multi(args: dict, ctx: ToolContext) -> ToolOutcome:
    query = args["query"]
    names = [str(n).lower() for n in (args.get("engines") or ["duckduckgo", "wikipedia"])]
    limit = guard.arg_int(args, "limit", 8, lo=1, hi=25)
    found: list[dict] = []
    errors: dict[str, str] = {}
    for name in names:
        fn = _ENGINES.get(name)
        if fn is None:
            errors[name] = "unknown engine"
            continue
        try:
            found.extend(await asyncio.to_thread(fn, query, limit))
        except Exception as exc:  # noqa: BLE001
            errors[name] = f"{type(exc).__name__}: {exc}"
    merged, seen = [], set()
    for item in found:
        key = item["url"].split("#")[0]
        if key in seen:
            continue
        seen.add(key)
        merged.append(item)
    if not merged:
        return ToolOutcome.failure(
            "no results: " + ("; ".join(f"{k}: {v}" for k, v in errors.items()) or "empty"),
            errors=errors,
        )
    rendered = "\n".join(
        f"{i + 1}. {r['title']} [{r['engine']}]\n   {r['url']}\n   {r['snippet']}"
        for i, r in enumerate(merged)
    )
    return ToolOutcome.success(rendered, results=merged, errors=errors)
