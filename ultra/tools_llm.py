"""Nested model calls and deterministic text operators.

Two capabilities the legacy tree carried and the kernel lacked: asking the
model a side question without ending the turn (``llm.complete``), and a fixed
set of text operators (``text.ops``) so trimming, sorting, grepping and
reshaping a file does not need shell or bespoke Python every time.
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import re
import textwrap

from ultra import guard, native as _native, watchdog
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _contained, _truncate

MAX_TEXT = 40_000

OPS = (
    "strip", "upper", "lower", "title", "dedent", "sort", "unique", "reverse",
    "number", "compact", "join", "grep", "regex_sub", "json_pretty", "md_table",
)


@tool(
    "llm.complete",
    "Ask the model one side question mid-turn (no tools, one answer) without ending the run.",
    {
        "type": "object",
        "properties": {
            "prompt": {"type": "string"},
            "system": {"type": "string", "_required": False},
            "context": {
                "type": "string",
                "description": "text to place before the prompt",
                "_required": False,
            },
            "max_chars": {"type": "integer", "_required": False},
        },
        "required": ["prompt"],
    },
    idempotent=True,
    max_runtime_s=180.0,
    domains={"general", "code-dev", "data-analysis", "research", "web", "planning"},
)
async def llm_complete(args: dict, ctx: ToolContext) -> ToolOutcome:
    prompt = str(args.get("prompt") or "").strip()
    if not prompt:
        return ToolOutcome.failure("prompt is required")
    model = getattr(ctx.agent, "model", None)
    if model is None:
        return ToolOutcome.failure("no model is attached to this run")
    if getattr(ctx.agent, "_active_tier", "strong") != "strong":
        return ToolOutcome.failure(
            "llm.complete needs the strong model; it is not available in degraded mode")

    messages: list[dict] = []
    context = args.get("context")
    if isinstance(context, str) and context.strip():
        messages.append({"role": "user", "content": context.strip()})
    elif isinstance(context, list):
        for item in context:
            if str(item).strip():
                messages.append({"role": "user", "content": str(item).strip()})
    messages.append({"role": "user", "content": prompt})

    system = str(args.get("system") or "").strip()
    provider = (getattr(ctx.agent, "_active_provider", "")
                or str(getattr(model, "name", "model")))
    try:
        reply = await watchdog.call(
            ctx.workspace, provider, lambda: model.complete(messages, (), system))
    except watchdog.ProviderUnavailable as exc:
        return ToolOutcome.failure(f"model call failed: {exc}")
    except Exception as exc:  # noqa: BLE001 - a provider failure must not kill the turn
        return ToolOutcome.failure(f"model call failed: {type(exc).__name__}: {exc}")

    answer = (reply.content or "").strip()
    if not answer:
        return ToolOutcome.failure("model returned an empty answer")

    if ctx.usage is not None:
        ctx.usage.tokens_in += reply.usage_in
        ctx.usage.tokens_out += reply.usage_out

    limit = guard.arg_int(args, "max_chars", MAX_TEXT, lo=200, hi=MAX_TEXT)
    cut = len(answer) > limit
    if cut:
        answer = answer[:limit].rstrip() + "\n\n[answer truncated]"
    return ToolOutcome.success(
        _truncate(answer),
        chars=len(answer),
        truncated=cut,
        model=getattr(model, "name", "model"),
        tokens_in=reply.usage_in,
        tokens_out=reply.usage_out,
    )


def _parse_ops(raw) -> tuple[list[dict] | None, str | None]:
    if not isinstance(raw, list) or not raw:
        return None, "ops must be a non-empty list"
    parsed: list[dict] = []
    for item in raw:
        if isinstance(item, str):
            parsed.append({"name": item.strip().lower()})
        elif isinstance(item, dict):
            name = str(item.get("op") or item.get("name") or "").strip().lower()
            if not name:
                return None, "an op object needs an op/name key"
            parsed.append({**item, "name": name})
        else:
            return None, f"op must be a string or object, got {type(item).__name__}"
    for spec in parsed:
        if spec["name"] not in OPS:
            return None, f"unknown op {spec['name']!r}; known ops: {', '.join(OPS)}"
    return parsed, None


def _lines(text: str) -> list[str]:
    return text.splitlines()


def _join(lines: list[str]) -> str:
    return "\n".join(lines) + ("\n" if lines else "")


def _apply(text: str, spec: dict) -> tuple[str, str | None]:
    name = spec["name"]
    if name == "strip":
        return text.strip(), None
    if name == "upper":
        return text.upper(), None
    if name == "lower":
        return text.lower(), None
    if name == "title":
        return text.title(), None
    if name == "dedent":
        return textwrap.dedent(text), None
    if name == "json_pretty":
        try:
            return json.dumps(json.loads(text), indent=2, ensure_ascii=False) + "\n", None
        except ValueError as exc:
            return text, f"json_pretty: {exc}"
    if name == "regex_sub":
        pattern = str(spec.get("pattern") or "")
        if not pattern:
            return text, "regex_sub needs a pattern"
        flags = re.MULTILINE | (re.IGNORECASE if spec.get("ignore_case") else 0)
        try:
            count = int(spec.get("count") or 0)
            replaced = re.sub(
                pattern, str(spec.get("replace", "")), text, count=count, flags=flags
            )
        except re.error as exc:
            return text, f"regex_sub: {exc}"
        return replaced, None
    if name == "md_table":
        rows = [row for row in csv.reader(io.StringIO(text)) if any(c.strip() for c in row)]
        if len(rows) < 2:
            return text, "md_table needs a header row and at least one data row"
        width = max(len(row) for row in rows)

        def cell(row: list[str]) -> str:
            padded = row + [""] * (width - len(row))
            return "| " + " | ".join(c.replace("|", "\\|").strip() for c in padded) + " |"

        body = [cell(rows[0]), "|" + "---|" * width]
        body += [cell(row) for row in rows[1:]]
        return _join(body), None

    lines = _lines(text)
    if name == "sort":
        return _join(sorted(line for line in lines)), None
    if name == "unique":
        # The native core dedups with a hash set; the loop below is a list scan,
        # which is quadratic on a file that repeats a line thousands of times.
        native = _native.unique_text(text)
        if native is not None:
            return (native + "\n") if native else "", None
        seen: list[str] = []
        for line in lines:
            if line not in seen:
                seen.append(line)
        return _join(seen), None
    if name == "reverse":
        return _join(list(reversed(lines))), None
    if name == "compact":
        return _join([line for line in lines if line.strip()]), None
    if name == "number":
        start = int(spec.get("start") or 1)
        return _join([f"{start + i}. {line}" for i, line in enumerate(lines)]), None
    if name == "join":
        return " ".join(line.strip() for line in lines if line.strip()), None
    if name == "grep":
        pattern = str(spec.get("pattern") or "")
        if not pattern:
            return text, "grep needs a pattern"
        try:
            rx = re.compile(pattern, re.IGNORECASE if spec.get("ignore_case") else 0)
        except re.error as exc:
            return text, f"grep: {exc}"
        invert = bool(spec.get("invert"))
        return _join([line for line in lines if bool(rx.search(line)) != invert]), None
    return text, f"unknown op {name!r}"


@tool(
    "text.ops",
    "Apply deterministic text operators to a file: sort, unique, grep, regex_sub, md_table, json_pretty, dedent, number, join, compact, reverse, strip, case.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "ops": {
                "type": "array",
                "items": {},
                "description": (
                    "op names, or {op, pattern, replace, ignore_case, invert, count, start} objects"
                ),
            },
            "output": {
                "type": "string",
                "description": "write here instead of only previewing",
                "_required": False,
            },
            "max_chars": {"type": "integer", "_required": False},
        },
        "required": ["path", "ops"],
    },
    side_effects="workspace",
    idempotent=True,
    permissions={"fs.read", "fs.write"},
    domains={"general", "code-dev", "data-analysis", "research", "web", "planning"},
)
async def text_ops(args: dict, ctx: ToolContext) -> ToolOutcome:
    target, err = _contained(ctx, str(args.get("path") or ""))
    if err:
        return err
    assert target is not None
    if not target.is_file():
        return ToolOutcome.failure(f"no such file: {args.get('path')}")
    specs, problem = _parse_ops(args.get("ops"))
    if problem:
        return ToolOutcome.failure(problem)
    assert specs is not None

    original = await asyncio.to_thread(target.read_text, encoding="utf-8", errors="replace")
    text = original
    applied: list[str] = []
    for spec in specs:
        text, problem = _apply(text, spec)
        if problem:
            return ToolOutcome.failure(problem)
        applied.append(spec["name"])

    limit = guard.arg_int(args, "max_chars", MAX_TEXT, lo=200, hi=MAX_TEXT)
    wrote: str | None = None
    output = str(args.get("output") or "").strip()
    if output:
        dest, err = _contained(ctx, output)
        if err:
            return err
        assert dest is not None
        dest.parent.mkdir(parents=True, exist_ok=True)
        guard.atomic_write_text(dest, text)
        wrote = str(dest.relative_to(ctx.workspace.resolve()))

    preview = text if wrote is None else f"wrote {wrote}"
    return ToolOutcome.success(
        _truncate(preview, limit),
        ops=applied,
        path=str(target.relative_to(ctx.workspace.resolve())),
        output=wrote,
        chars_in=len(original),
        chars_out=len(text),
        lines=len(_lines(text)),
    )
