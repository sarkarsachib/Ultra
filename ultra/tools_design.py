"""System design as source code: dependency graphs, diagrams, ER models, schemas, APIs.

Every emitter produces diffable text (Mermaid, Graphviz DOT, JSON Schema, OpenAPI,
Postgres DDL) from stdlib only, so design artefacts can be reviewed and diffed in git
instead of living in a binary drawing tool.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from ultra import guard
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _contained

OBJ = {"type": "object", "properties": {}}
PY_T = {"string": "str", "integer": "int", "number": "float", "boolean": "bool",
        "array": "list", "object": "dict", "timestamp": "str"}
TS_T = {"string": "string", "integer": "number", "number": "number", "boolean": "boolean",
        "array": "unknown[]", "object": "Record<string, unknown>", "timestamp": "string"}
SQL_T = {"string": "text", "integer": "integer", "number": "double precision",
         "boolean": "boolean", "array": "jsonb", "object": "jsonb",
         "timestamp": "timestamptz"}
IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
IMPORT_PY = re.compile(
    r"^\s*(?:from\s+([A-Za-z_][\w.]*)\s+import|import\s+([A-Za-z_][\w.]*(?:\s*,\s*[A-Za-z_][\w.]*)*))",
    re.M,
)
IMPORT_JS = re.compile(r"(?:from\s+['\"]([^'\"]+)['\"]|require\(\s*['\"]([^'\"]+)['\"]\s*\))")


def _save(ctx: ToolContext, args: dict, fallback: str, text: str) -> tuple[str, ToolOutcome | None]:
    target, bad = _contained(ctx, str(args.get("out") or fallback))
    if bad:
        return "", bad
    target.parent.mkdir(parents=True, exist_ok=True)
    guard.atomic_write_text(target, text)
    return str(target.relative_to(ctx.workspace.resolve())), None


def _type(raw: object, table: dict[str, str]) -> str:
    key = str(raw or "string").strip().lower()
    return table.get(key, "unknown")


def _slug(text: object) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]+", "_", str(text or "").strip()).strip("_")
    return clean or "design"


# --------------------------------------------------------------------------- #
# Dependency graph
# --------------------------------------------------------------------------- #


def _graph_edges(root: Path, suffix: str) -> dict[str, set[str]]:
    files = [p for p in sorted(root.rglob("*" + suffix)) if p.is_file()][:500]
    names = {" ".join(part for part in p.relative_to(root).with_suffix("").parts): p for p in files}
    local = list(names)
    edges = {name: set() for name in local}
    pattern = IMPORT_PY if suffix == ".py" else IMPORT_JS
    for name, path in names.items():
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        for hit in pattern.finditer(text):
            raw = next((group for group in hit.groups() if group), "")
            for chunk in raw.split(","):
                target = chunk.strip().lstrip(".").split(".")[0]
                if not target:
                    continue
                for candidate in local:
                    tail = candidate.split(" ")[-1]
                    if candidate != name and (tail == target or candidate.startswith(target + " ")):
                        edges[name].add(candidate)
    return edges


def _cycles(edges: dict[str, set[str]]) -> list[list[str]]:
    found: list[list[str]] = []
    state: dict[str, int] = {}
    stack: list[str] = []

    def walk(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for nxt in sorted(edges.get(node, ())):
            if state.get(nxt) == 1:
                found.append(stack[stack.index(nxt):] + [nxt])
            elif state.get(nxt, 0) == 0:
                walk(nxt)
        stack.pop()
        state[node] = 2

    for node in sorted(edges):
        if state.get(node, 0) == 0:
            walk(node)
    return found[:20]


@tool("design.deps", "Module dependency graph as Mermaid or DOT, with cycles and fan-in ranking.",
      {"type": "object", "properties": {
          "path": {"type": "string"}, "suffix": {"type": "string"},
          "format": {"type": "string"}, "out": {"type": "string"}}})
async def design_deps(args: dict, ctx: ToolContext) -> ToolOutcome:
    root, bad = _contained(ctx, str(args.get("path") or "."))
    if bad:
        return bad
    if not root.is_dir():
        return ToolOutcome.failure(f"not a directory: {args.get('path')}")
    suffix = str(args.get("suffix") or ".py")
    edges = _graph_edges(root, suffix)
    if not edges:
        return ToolOutcome.failure(f"no *{suffix} modules found under {args.get('path') or '.'}")
    loops = _cycles(edges)
    fan_in = {name: 0 for name in edges}
    for source in edges.values():
        for target in source:
            fan_in[target] = fan_in.get(target, 0) + 1
    dot = str(args.get("format") or "mermaid").lower() == "dot"
    lines = ["digraph deps {", "  rankdir=LR;"] if dot else ["graph LR"]
    for name in sorted(edges):
        if dot:
            lines.append(f'  "{name}";')
        else:
            lines.append(f'  "{name}"["{name.split(" ")[-1]}"]')
    for source in sorted(edges):
        for target in sorted(edges[source]):
            lines.append(f'  "{source}" -> "{target}";' if dot else f'  "{source}" --> "{target}"')
    lines.append("}")
    body = "\n".join(lines) + "\n"
    rel, bad = _save(ctx, args, f"design/deps.{'dot' if dot else 'mmd'}", body)
    if bad:
        return bad
    ranked = sorted(fan_in.items(), key=lambda item: item[1], reverse=True)[:8]
    worst = ", ".join(f"{name.split(' ')[-1]}({count})" for name, count in ranked if count)
    note = f"{len(edges)} modules, {sum(len(v) for v in edges.values())} edges, {len(loops)} cycles"
    return ToolOutcome.success(
        f"{note} -> {rel}" + (f"; imported by {worst}" if worst else ""),
        path=rel, modules=len(edges), edges=sum(len(v) for v in edges.values()),
        cycles=loops, fan_in=dict(ranked), diagram=body,
    )


# --------------------------------------------------------------------------- #
# Diagrams from a tiny edge DSL
# --------------------------------------------------------------------------- #

KINDS = {"flowchart", "sequence", "state", "class"}


@tool("design.diagram", "Render a flowchart, sequence, state or class diagram from `A -> B: label` lines.",
      {"type": "object", "properties": {
          "source": {"type": "string"}, "kind": {"type": "string"},
          "title": {"type": "string"}, "format": {"type": "string"}, "out": {"type": "string"}},
       "required": ["source"]},
      side_effects="workspace")
async def design_diagram(args: dict, ctx: ToolContext) -> ToolOutcome:
    kind = str(args.get("kind") or "flowchart").lower()
    if kind not in KINDS:
        return ToolOutcome.failure(f"kind must be one of {sorted(KINDS)}")
    pairs: list[tuple[str, str, str]] = []
    for line in str(args.get("source") or "").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or "->" not in line:
            continue
        left, right = line.split("->", 1)
        label = ""
        if ":" in right:
            right, label = right.split(":", 1)
        a, b = left.strip().strip('"'), right.strip().strip('"')
        if a and b:
            pairs.append((a, b, label.strip().strip('"')))
    if not pairs:
        return ToolOutcome.failure("no `A -> B` edges found in source")
    title = str(args.get("title") or "").strip()
    dot = str(args.get("format") or "mermaid").lower() == "dot"
    nodes = sorted({n for a, b, _ in pairs for n in (a, b)})
    if dot and kind in {"flowchart", "state", "class"}:
        head = [f'digraph "{title or kind}" {{', "  rankdir=LR;"]
        body = [f'  "{a}" -> "{b}"' + (f' [label="{l}"]' if l else "") + ";" for a, b, l in pairs]
        text = "\n".join(head + body + ["}"]) + "\n"
    elif kind == "sequence":
        parts = [f"sequenceDiagram"] + ([f"  %% {title}"] if title else [])
        parts += [f"  {a}->>{b}: {l or 'call'}" for a, b, l in pairs]
        text = "\n".join(parts) + "\n"
    elif kind == "state":
        parts = ["stateDiagram-v2"] + ([f"  %% {title}"] if title else [])
        parts += [f"  {_slug(a)} --> {_slug(b)}" + (f": {l}" if l else "") for a, b, l in pairs]
        text = "\n".join(parts) + "\n"
    elif kind == "class":
        parts = ["classDiagram"] + ([f"  %% {title}"] if title else [])
        parts += [f"  {_slug(a)} <|-- {_slug(b)}" + (f" : {l}" if l else "") for a, b, l in pairs]
        text = "\n".join(parts) + "\n"
    else:
        parts = ["flowchart LR"] + ([f"  %% {title}"] if title else [])
        parts += [f'  {_slug(n)}["{n}"]' for n in nodes]
        parts += [f"  {_slug(a)} -->" + (f"|{l}|" if l else "") + f" {_slug(b)}" for a, b, l in pairs]
        text = "\n".join(parts) + "\n"
    rel, bad = _save(ctx, args, f"design/{_slug(title or kind)}.{'dot' if dot else 'mmd'}", text)
    if bad:
        return bad
    return ToolOutcome.success(f"{kind} with {len(pairs)} edges, {len(nodes)} nodes -> {rel}",
                               path=rel, kind=kind, edges=len(pairs), nodes=nodes, diagram=text)


# --------------------------------------------------------------------------- #
# ER model + DDL
# --------------------------------------------------------------------------- #


def _column(raw: object) -> dict:
    item = raw if isinstance(raw, dict) else {}
    name = str(item.get("name") or "id")
    return {
        "name": name if IDENT.match(name) else _slug(name).lower(),
        "type": str(item.get("type") or "string").lower(),
        "pk": bool(item.get("pk")),
        "nullable": bool(item.get("nullable")),
        "ref": str(item.get("ref") or ""),
        "unique": bool(item.get("unique")),
    }


@tool("design.erd", "Tables in, Mermaid ER diagram plus Postgres DDL out.",
      {"type": "object", "properties": {
          "tables": {"type": "array", "items": {"type": "object"}}, "out": {"type": "string"}},
       "required": ["tables"]},
      side_effects="workspace")
async def design_erd(args: dict, ctx: ToolContext) -> ToolOutcome:
    raw = args.get("tables")
    if not isinstance(raw, list) or not raw:
        return ToolOutcome.failure("tables must be a non-empty list of {name, columns}")
    tables = []
    for entry in raw:
        item = entry if isinstance(entry, dict) else {}
        name = _slug(item.get("name") or "table").lower()
        columns = [_column(c) for c in (item.get("columns") or []) if isinstance(c, dict)]
        if columns:
            tables.append({"name": name, "columns": columns})
    if not tables:
        return ToolOutcome.failure("no table declared any columns")
    mermaid = ["erDiagram"]
    ddl = []
    for table in tables:
        mermaid.append(f"  {table['name']} {{")
        lines = []
        for col in table["columns"]:
            sql = SQL_T.get(col["type"], "text")
            mark = " PK" if col["pk"] else (" FK" if col["ref"] else "")
            mermaid.append(f"    {sql.replace(' ', '_')} {col['name']}{mark}")
            piece = f"  {col['name']} {sql}"
            if col["pk"]:
                piece += " primary key"
            else:
                piece += " not null" if not col["nullable"] else ""
            if col["unique"]:
                piece += " unique"
            lines.append(piece)
        mermaid.append("  }")
        for col in table["columns"]:
            if col["ref"]:
                owner = _slug(col["ref"]).split("(")[0].lower()
                mermaid.append(f"  {owner} ||--o{{ {table['name']} : \"{col['name']}\"")
        ddl.append(f"create table if not exists {table['name']} (\n  " + ",\n  ".join(lines) + "\n);")
    text = "\n".join(mermaid) + "\n"
    ddl_text = "\n\n".join(ddl) + "\n"
    rel, bad = _save(ctx, args, "design/schema.mmd", text)
    if bad:
        return bad
    sql_rel, bad = _save(ctx, {"out": str(Path(rel).with_suffix(".sql"))}, "design/schema.sql", ddl_text)
    if bad:
        return bad
    count = sum(len(t["columns"]) for t in tables)
    return ToolOutcome.success(f"{len(tables)} tables, {count} columns -> {rel} and {sql_rel}",
                               diagram=rel, ddl=sql_rel, tables=[t["name"] for t in tables],
                               mermaid=text, sql=ddl_text)


# --------------------------------------------------------------------------- #
# Schema -> JSON Schema / dataclass / TypeScript
# --------------------------------------------------------------------------- #


def _fields(raw: object) -> list[dict]:
    out = []
    for entry in raw if isinstance(raw, list) else []:
        item = entry if isinstance(entry, dict) else {"name": str(entry)}
        name = str(item.get("name") or "field")
        out.append({
            "name": name if IDENT.match(name) else _slug(name).lower(),
            "type": str(item.get("type") or "string").lower(),
            "required": bool(item.get("required")),
            "default": item.get("default"),
            "desc": str(item.get("description") or ""),
        })
    return out


@tool("design.schema", "One field list in, JSON Schema + dataclass + TypeScript interface out.",
      {"type": "object", "properties": {
          "name": {"type": "string"}, "fields": {"type": "array", "items": {"type": "object"}},
          "out": {"type": "string"}},
       "required": ["name", "fields"]},
      side_effects="workspace")
async def design_schema(args: dict, ctx: ToolContext) -> ToolOutcome:
    name = _slug(args.get("name") or "Record")
    fields = _fields(args.get("fields"))
    if not fields:
        return ToolOutcome.failure("fields must be a non-empty list")
    props = {}
    for field in fields:
        spec: dict[str, object] = {"type": field["type"]}
        if field["desc"]:
            spec["description"] = field["desc"]
        if field["default"] is not None:
            spec["default"] = field["default"]
        props[field["name"]] = spec
    json_schema = json.dumps({"$schema": "https://json-schema.org/draft/2020-12/schema",
                              "title": name, "type": "object", "properties": props,
                              "required": [f["name"] for f in fields if f["required"]]}, indent=2)
    py = ["from __future__ import annotations", "", "from dataclasses import dataclass", "", "", "@dataclass(slots=True)", f"class {name}:"]
    for field in fields:
        hint = _type(field["type"], PY_T)
        if not field["required"]:
            hint += " | None"
        fallback = ""
        if field["default"] is not None:
            fallback = f" = {field['default']!r}"
        elif not field["required"]:
            fallback = " = None"
        py.append(f"    {field['name']}: {hint}{fallback}")
    ts = [f"export interface {name} {{"]
    for field in fields:
        ts.append(f"  /**{' ' + field['desc'] if field['desc'] else ''} */" if field["desc"] else "")
        optional = "" if field["required"] else "?"
        ts.append(f"  {field['name']}{optional}: {_type(field['type'], TS_T)};")
    ts.append("}")
    ts = [line for line in ts if line != ""]
    body = ("# " + name + " — JSON Schema\n\n```json\n" + json_schema + "\n```\n\n"
            + "```python\n" + "\n".join(py) + "\n```\n\n```typescript\n" + "\n".join(ts) + "\n```\n")
    rel, bad = _save(ctx, args, f"design/{name.lower()}.md", body)
    if bad:
        return bad
    return ToolOutcome.success(f"{name}: {len(fields)} fields in three formats -> {rel}",
                               path=rel, fields=len(fields), json_schema=json_schema,
                               python="\n".join(py), typescript="\n".join(ts))


# --------------------------------------------------------------------------- #
# OpenAPI skeleton
# --------------------------------------------------------------------------- #


def _resource(raw: object) -> dict:
    item = raw if isinstance(raw, dict) else {}
    name = _slug(item.get("name") or "items").lower()
    return {"name": name, "plural": name if name.endswith("s") else name + "s",
            "fields": _fields(item.get("fields"))}


@tool("design.api", "Resources in, OpenAPI 3.1 CRUD document plus an endpoint table out.",
      {"type": "object", "properties": {
          "title": {"type": "string"}, "version": {"type": "string"},
          "resources": {"type": "array", "items": {"type": "object"}}, "out": {"type": "string"}},
       "required": ["resources"]},
      side_effects="workspace")
async def design_api(args: dict, ctx: ToolContext) -> ToolOutcome:
    raw = args.get("resources")
    if not isinstance(raw, list) or not raw:
        return ToolOutcome.failure("resources must be a non-empty list")
    resources = [_resource(entry) for entry in raw]
    paths: dict[str, object] = {}
    table = ["| Method | Path | Operation |", "| --- | --- | --- |"]
    for res in resources:
        base = f"/{res['plural']}"
        item = base + "/{id}"
        obj = {"type": "object", "required": [f["name"] for f in res["fields"] if f["required"]],
               "properties": {f["name"]: {"type": f["type"]} for f in res["fields"]}}
        errors = {"404": {"description": "not found"}}
        paths[base] = {
            "get": {"operationId": f"list_{res['plural']}", "summary": f"List {res['plural']}",
                    "responses": {"200": {"description": "ok", "content": {"application/json": {
                        "schema": {"type": "array", "items": obj}}}}}},
            "post": {"operationId": f"create_{res['name']}", "summary": f"Create {res['name']}",
                     "requestBody": {"required": True, "content": {"application/json": {"schema": obj}}},
                     "responses": {"201": {"description": "created"}, "422": {"description": "invalid"}}},
        }
        paths[item] = {
            "get": {"operationId": f"get_{res['name']}", "summary": f"Read one {res['name']}",
                    "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
                    "responses": {"200": {"description": "ok", "content": {"application/json": {"schema": obj}}}, **errors}},
            "delete": {"operationId": f"delete_{res['name']}", "summary": f"Delete {res['name']}",
                       "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
                       "responses": {"204": {"description": "deleted"}, **errors}},
        }
        table += [f"| GET | {base} | list_{res['plural']} |", f"| POST | {base} | create_{res['name']} |",
                  f"| GET | {item} | get_{res['name']} |", f"| DELETE | {item} | delete_{res['name']} |"]
    doc = json.dumps({"openapi": "3.1.0",
                      "info": {"title": str(args.get("title") or "Generated API"),
                               "version": str(args.get("version") or "0.1.0")},
                      "paths": paths}, indent=2)
    rel, bad = _save(ctx, args, "design/openapi.json", doc)
    if bad:
        return bad
    return ToolOutcome.success(
        f"{len(resources)} resources, {len(table) - 2} endpoints -> {rel}",
        path=rel, resources=[r["plural"] for r in resources], endpoints=len(table) - 2,
        table="\n".join(table), openapi=doc[:4000])
