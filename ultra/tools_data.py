"""Data profiling, CSV/table transforms and dependency-free SVG charting."""

from __future__ import annotations

import csv
import io
import json
import math
import re
from pathlib import Path

from ultra import guard
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _contained

MAX_ROWS = 200_000
PALETTE = [
    "#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed",
    "#0891b2", "#be123c", "#4d7c0f", "#9333ea", "#c2410c",
]


def _read_table(path: Path, delimiter: str | None = None) -> tuple[list[str], list[dict]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
        if isinstance(data, dict):
            for value in data.values():
                if isinstance(value, list) and value and isinstance(value[0], dict):
                    data = value
                    break
        if not isinstance(data, list) or not data or not isinstance(data[0], dict):
            raise ValueError("json must hold a list of objects")
        rows = [dict(item) for item in data[:MAX_ROWS]]
        columns = list(dict.fromkeys(key for row in rows for key in row))
        return columns, rows
    sample = text[:8192]
    if delimiter is None:
        try:
            delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
        except csv.Error:
            delimiter = ","
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    rows = []
    for index, row in enumerate(reader):
        if index >= MAX_ROWS:
            break
        rows.append({(k or ""): (v if v is not None else "") for k, v in row.items()})
    columns = list(reader.fieldnames or [])
    if not columns and rows:
        columns = list(rows[0])
    return columns, rows


def _number(raw) -> float | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw) if math.isfinite(float(raw)) else None
    text = str(raw).strip().replace(",", "").replace("%", "")
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _profile(columns: list[str], rows: list[dict]) -> list[dict]:
    out: list[dict] = []
    for name in columns:
        values = [row.get(name, "") for row in rows]
        blank = sum(1 for v in values if str(v).strip() == "")
        numbers = [n for n in (_number(v) for v in values) if n is not None]
        filled = [v for v in values if str(v).strip() != ""]
        entry: dict = {
            "column": name,
            "type": "number" if len(numbers) > len(filled) / 2 and numbers else "text",
            "filled": len(filled),
            "blank": blank,
            "unique": len({str(v) for v in filled}),
        }
        if entry["type"] == "number" and numbers:
            ordered = sorted(numbers)
            entry.update(
                min=min(numbers),
                max=max(numbers),
                mean=sum(numbers) / len(numbers),
                median=ordered[len(ordered) // 2],
            )
        else:
            common = {}
            for v in filled:
                key = str(v)[:80]
                common[key] = common.get(key, 0) + 1
            entry["top"] = sorted(common.items(), key=lambda kv: -kv[1])[:3]
        out.append(entry)
    return out


@tool(
    "data.profile",
    "Profile a CSV/TSV/JSON file: row count, per-column type, blanks, uniques, stats and top values.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "delimiter": {"type": "string", "_required": False},
        },
        "required": ["path"],
    },
    permissions={"fs.read"},
    domains={"general", "data-analysis", "research"},
)
async def data_profile(args: dict, ctx: ToolContext) -> ToolOutcome:
    path, err = _contained(ctx, args["path"])
    if err:
        return err
    assert path is not None
    if not path.is_file():
        return ToolOutcome.failure(f"not a file: {args['path']}")
    try:
        columns, rows = _read_table(path, args.get("delimiter"))
    except Exception as exc:  # noqa: BLE001
        return ToolOutcome.failure(f"could not parse table: {type(exc).__name__}: {exc}")
    if not rows:
        return ToolOutcome.failure("table has no data rows")
    profile = _profile(columns, rows)
    lines = [f"{args['path']}: {len(rows)} rows x {len(columns)} columns", ""]
    for entry in profile:
        if entry["type"] == "number":
            lines.append(
                f"- {entry['column']} (number) filled={entry['filled']} blank={entry['blank']} "
                f"min={entry['min']:.4g} max={entry['max']:.4g} mean={entry['mean']:.4g} "
                f"median={entry['median']:.4g} unique={entry['unique']}"
            )
        else:
            top = ", ".join(f"{v} ({c})" for v, c in entry.get("top", []))
            lines.append(
                f"- {entry['column']} (text) filled={entry['filled']} blank={entry['blank']} "
                f"unique={entry['unique']} top={top or '-'}"
            )
    return ToolOutcome.success(
        "\n".join(lines), rows=len(rows), columns=columns, profile=profile
    )


@tool(
    "data.query",
    "Filter, project, sort and limit rows of a CSV/TSV/JSON table without loading a dependency.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "select": {"type": "array", "items": {"type": "string"}, "_required": False},
            "where": {"type": "string", "_required": False},
            "order_by": {"type": "string", "_required": False},
            "descending": {"type": "boolean", "_required": False},
            "limit": {"type": "integer", "_required": False},
            "output": {"type": "string", "_required": False},
        },
        "required": ["path"],
    },
    side_effects="workspace",
    idempotent=True,
    permissions={"fs.read", "fs.write"},
    domains={"general", "data-analysis", "research"},
)
async def data_query(args: dict, ctx: ToolContext) -> ToolOutcome:
    path, err = _contained(ctx, args["path"])
    if err:
        return err
    assert path is not None
    if not path.is_file():
        return ToolOutcome.failure(f"not a file: {args['path']}")
    try:
        columns, rows = _read_table(path)
    except Exception as exc:  # noqa: BLE001
        return ToolOutcome.failure(f"could not parse table: {type(exc).__name__}: {exc}")
    selected = [str(c) for c in (args.get("select") or columns)]
    missing = [c for c in selected if c not in columns]
    if missing:
        return ToolOutcome.failure(f"unknown column(s): {', '.join(missing)}")
    clause = (args.get("where") or "").strip()
    if clause:
        try:
            regex = re.compile(clause)
        except re.error as exc:
            return ToolOutcome.failure(f"invalid where regex: {exc}")
        rows = [
            row for row in rows
            if any(regex.search(str(row.get(c, ""))) for c in selected)
        ]
    order = args.get("order_by")
    if order:
        if order not in columns:
            return ToolOutcome.failure(f"unknown order_by column: {order}")
        def _sort_key(row):
            raw = str(row.get(order, "")).strip()
            try:
                return (0, float(raw), raw)
            except ValueError:
                return (1, 0.0, raw)

        rows.sort(key=_sort_key, reverse=bool(args.get("descending")))
    limit = guard.arg_int(args, "limit", 50, lo=1, hi=5000)
    rows = rows[:limit]
    header = ",".join(selected)
    body = "\n".join(",".join(str(row.get(c, "")) for c in selected) for row in rows)
    preview = f"{header}\n{body}"
    result: dict = {"rows": len(rows), "columns": selected}
    if args.get("output"):
        target, terr = _contained(ctx, args["output"])
        if terr:
            return terr
        assert target is not None
        target.parent.mkdir(parents=True, exist_ok=True)
        guard.atomic_write_text(target, preview + "\n")
        result["path"] = str(target.relative_to(ctx.workspace.resolve()))
    return ToolOutcome.success(preview[:20_000] or "(no matching rows)", **result)


def _chart_data(series: list[dict]) -> tuple[list[str], list[float]]:
    labels = [str(item.get("label", "")) for item in series]
    values = [_number(item.get("value")) or 0.0 for item in series]
    return labels, values


def _bar_svg(title: str, labels: list[str], values: list[float], width: int, height: int) -> str:
    pad_l, pad_r, pad_t, pad_b = 56, 20, 48, 72
    plot_w, plot_h = width - pad_l - pad_r, height - pad_t - pad_b
    top = max(values) if values and max(values) > 0 else 1.0
    low = min(0.0, min(values) if values else 0.0)
    span = max(top - low, 1e-9)
    slot = plot_w / max(len(values), 1)
    bar_w = min(slot * 0.66, 90.0)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{title}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{pad_l}" y="30" font-family="system-ui,sans-serif" font-size="18" '
        f'font-weight="600" fill="#111827">{title}</text>',
    ]
    for tick in range(5):
        value = low + span * tick / 4
        y = pad_t + plot_h - (value - low) / span * plot_h
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" y2="{y:.1f}" '
            f'stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-family="system-ui,sans-serif" font-size="11" fill="#6b7280">{value:.4g}</text>'
        )
    base = pad_t + plot_h - (0 - low) / span * plot_h
    for index, (label, value) in enumerate(zip(labels, values)):
        x = pad_l + slot * index + (slot - bar_w) / 2
        y = pad_t + plot_h - (value - low) / span * plot_h
        y0, y1 = min(y, base), max(y, base)
        parts.append(
            f'<rect x="{x:.1f}" y="{y0:.1f}" width="{bar_w:.1f}" '
            f'height="{max(y1 - y0, 1):.1f}" fill="{PALETTE[index % len(PALETTE)]}" rx="3"/>'
        )
        parts.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{y - 6:.1f}" text-anchor="middle" '
            f'font-family="system-ui,sans-serif" font-size="11" fill="#374151">{value:.4g}</text>'
        )
        short = label if len(label) <= 14 else label[:13] + "..."
        parts.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{pad_t + plot_h + 20}" text-anchor="middle" '
            f'font-family="system-ui,sans-serif" font-size="11" fill="#4b5563">{short}</text>'
        )
    parts.append(
        f'<line x1="{pad_l}" y1="{base:.1f}" x2="{pad_l + plot_w}" y2="{base:.1f}" '
        f'stroke="#9ca3af" stroke-width="1"/>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _line_svg(title: str, labels: list[str], values: list[float], width: int, height: int) -> str:
    pad_l, pad_r, pad_t, pad_b = 56, 20, 48, 72
    plot_w, plot_h = width - pad_l - pad_r, height - pad_t - pad_b
    top = max(values) if values and max(values) > 0 else 1.0
    low = min(0.0, min(values) if values else 0.0)
    span = max(top - low, 1e-9)
    step = plot_w / max(len(values) - 1, 1)
    points = [
        (pad_l + step * i, pad_t + plot_h - (v - low) / span * plot_h)
        for i, v in enumerate(values)
    ]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{title}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{pad_l}" y="30" font-family="system-ui,sans-serif" font-size="18" '
        f'font-weight="600" fill="#111827">{title}</text>',
    ]
    for tick in range(5):
        value = low + span * tick / 4
        y = pad_t + plot_h - (value - low) / span * plot_h
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" y2="{y:.1f}" '
            f'stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-family="system-ui,sans-serif" font-size="11" fill="#6b7280">{value:.4g}</text>'
        )
    path = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(points))
    parts.append(f'<path d="{path}" fill="none" stroke="{PALETTE[0]}" stroke-width="2.5"/>')
    for index, ((x, y), value) in enumerate(zip(points, values)):
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{PALETTE[0]}"/>')
        if index % max(1, len(points) // 10) == 0:
            short = labels[index] if len(labels[index]) <= 12 else labels[index][:11] + "..."
            parts.append(
                f'<text x="{x:.1f}" y="{pad_t + plot_h + 20}" text-anchor="middle" '
                f'font-family="system-ui,sans-serif" font-size="11" fill="#4b5563">{short}</text>'
            )
    parts.append("</svg>")
    return "\n".join(parts)


@tool(
    "chart.render",
    "Render a bar or line chart to a standalone SVG file from labelled values.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "title": {"type": "string", "_required": False},
            "kind": {"type": "string", "enum": ["bar", "line"], "_required": False},
            "series": {
                "type": "array",
                "items": {"type": "object"},
                "description": "list of {label, value}",
            },
            "width": {"type": "integer", "_required": False},
            "height": {"type": "integer", "_required": False},
        },
        "required": ["path", "series"],
    },
    side_effects="workspace",
    idempotent=True,
    permissions={"fs.write"},
    domains={"general", "data-analysis", "research"},
)
async def chart_render(args: dict, ctx: ToolContext) -> ToolOutcome:
    series = args["series"]
    if not isinstance(series, list) or not series:
        return ToolOutcome.failure("series must be a non-empty list of {label, value}")
    clean = [item for item in series if isinstance(item, dict)]
    if not clean:
        return ToolOutcome.failure("series entries must be objects with label and value")
    labels, values = _chart_data(clean)
    kind = str(args.get("kind") or "bar")
    width = guard.arg_int(args, "width", 720, lo=320, hi=2400)
    height = guard.arg_int(args, "height", 420, lo=240, hi=1600)
    title = str(args.get("title") or "Chart")
    svg = (
        _line_svg(title, labels, values, width, height)
        if kind == "line"
        else _bar_svg(title, labels, values, width, height)
    )
    target, err = _contained(ctx, args["path"])
    if err:
        return err
    assert target is not None
    if target.suffix.lower() != ".svg":
        target = target.with_suffix(".svg")
    target.parent.mkdir(parents=True, exist_ok=True)
    guard.atomic_write_text(target, svg)
    ref = ctx.log.put_artifact(svg.encode("utf-8"), "image/svg+xml") if ctx.log else None
    rel = str(target.relative_to(ctx.workspace.resolve()))
    return ToolOutcome(
        ok=True,
        summary=f"rendered {kind} chart with {len(values)} points to {rel}",
        data={"path": rel, "points": len(values), "kind": kind},
        artifact=ref,
    )
