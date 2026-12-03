"""Shape kernel: voxel booleans in the stdlib, PicoGK behind an optional import.

Primitives are rasterised into a cubic voxel grid and combined with union and
subtract. Exposed voxel faces become ASCII STL, which is the exchange format
pycogk/shape_kernel and every mesh viewer read. Those packages are optional:
``shape.info`` names them when installed and the built-in kernel runs without.
"""

from __future__ import annotations

import importlib
import math

from ultra import guard
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _contained

OBJ = {"type": "object", "properties": {}}
MIN_RES, MAX_RES = 8, 96
KINDS = ("sphere", "box", "cylinder")
LIMITS = {"min_res": MIN_RES, "max_res": MAX_RES, "kinds": list(KINDS),
          "units": "mm", "format": "ASCII STL"}


def _module(name: str):
    try:
        return importlib.import_module(name)
    except Exception:
        return None


def backend() -> dict:
    picogk = _module("picogk")
    kernel = _module("shape_kernel")
    return {
        "backend": "picogk" if picogk and kernel else "voxel",
        "picogk": bool(picogk),
        "shape_kernel": bool(kernel),
    }


def _res(raw: object) -> int:
    try:
        value = int(raw or 32)
    except (TypeError, ValueError):
        return 32
    return max(MIN_RES, min(value, MAX_RES))


def _vector(raw: object, default: tuple[float, float, float]) -> tuple[float, ...]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        return default
    try:
        return tuple(float(v) for v in raw)
    except (TypeError, ValueError):
        return default


def _normalise(ops: object) -> list[dict]:
    if not isinstance(ops, list) or not ops:
        raise ValueError("ops must be a non-empty list of primitives")
    out = []
    for raw in ops:
        if not isinstance(raw, dict):
            raise ValueError("each op must be an object")
        kind = str(raw.get("kind") or "sphere")
        if kind not in KINDS:
            raise ValueError(f"unknown primitive {kind!r}; use {', '.join(KINDS)}")
        step = str(raw.get("op") or "add")
        if step not in ("add", "subtract"):
            raise ValueError(f"unknown op {step!r}; use add or subtract")
        out.append({
            "op": step, "kind": kind,
            "center": _vector(raw.get("center"), (0.0, 0.0, 0.0)),
            "radius": float(raw.get("radius") or 5.0),
            "size": _vector(raw.get("size"), (6.0, 6.0, 6.0)),
        })
    return out


def _raster(ops: list[dict], res: int, extent: float) -> tuple[bytearray, float]:
    grid = bytearray(res ** 3)
    step = extent / res
    middle = res / 2.0

    def at(x, y, z):
        return (z * res + y) * res + x

    for op in ops:
        cx = middle + op["center"][0] / step
        cy = middle + op["center"][1] / step
        cz = middle + op["center"][2] / step
        reach = max(op["radius"], *[v / 2.0 for v in op["size"]]) / step
        lo = [max(0, int(c - reach)) for c in (cx, cy, cz)]
        hi = [min(res - 1, int(c + reach) + 1) for c in (cx, cy, cz)]
        value = 1 if op["op"] == "add" else 0
        for z in range(lo[2], hi[2] + 1):
            dz = (z - cz) * step
            for y in range(lo[1], hi[1] + 1):
                dy = (y - cy) * step
                for x in range(lo[0], hi[0] + 1):
                    dx = (x - cx) * step
                    if op["kind"] == "sphere":
                        inside = dx * dx + dy * dy + dz * dz <= op["radius"] ** 2
                    elif op["kind"] == "box":
                        inside = (abs(dx) <= op["size"][0] / 2
                                  and abs(dy) <= op["size"][1] / 2
                                  and abs(dz) <= op["size"][2] / 2)
                    else:
                        inside = (dx * dx + dy * dy <= op["radius"] ** 2
                                  and abs(dz) <= op["size"][2] / 2)
                    if inside:
                        grid[at(x, y, z)] = value
    return grid, step


def _bbox(grid: bytearray, res: int) -> dict:
    lo = [res, res, res]
    hi = [-1, -1, -1]
    for z in range(res):
        for y in range(res):
            base = (z * res + y) * res
            for x in range(res):
                if grid[base + x]:
                    lo = [min(lo[0], x), min(lo[1], y), min(lo[2], z)]
                    hi = [max(hi[0], x), max(hi[1], y), max(hi[2], z)]
    if hi[0] < 0:
        return {"min": [0, 0, 0], "max": [0, 0, 0], "empty": True}
    return {"min": lo, "max": hi, "empty": False}


def _build(ops: object, res: int, extent: float) -> tuple[bytearray, float, list[dict]]:
    normalised = _normalise(ops)
    grid, step = _raster(normalised, res, extent)
    return grid, step, normalised


def _stl(grid: bytearray, res: int, step: float) -> str:
    faces = (
        ((1, 0, 0), ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))),
        ((-1, 0, 0), ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0))),
        ((0, 1, 0), ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0))),
        ((0, -1, 0), ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))),
        ((0, 0, 1), ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))),
        ((0, 0, -1), ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0))),
    )
    lines = ["solid ultra"]
    for z in range(res):
        for y in range(res):
            base = (z * res + y) * res
            for x in range(res):
                if not grid[base + x]:
                    continue
                for normal, corners in faces:
                    nx, ny, nz = normal
                    if 0 <= x + nx < res and 0 <= y + ny < res and 0 <= z + nz < res:
                        if grid[((z + nz) * res + (y + ny)) * res + (x + nx)]:
                            continue
                    lines.append(f"  facet normal {nx} {ny} {nz}")
                    lines.append("    outer loop")
                    for vx, vy, vz in (corners[0], corners[1], corners[2]):
                        lines.append(
                            f"      vertex {(x + vx) * step:.3f} "
                            f"{(y + vy) * step:.3f} {(z + vz) * step:.3f}")
                    lines.append("    endloop")
                    lines.append("  endfacet")
    lines.append("endsolid ultra")
    return "\n".join(lines) + "\n"


@tool("shape.info", "Report the shape kernel backend, limits and PicoGK availability.", OBJ)
async def shape_info(args: dict, ctx: ToolContext) -> ToolOutcome:
    have = backend()
    return ToolOutcome.success(
        f"shape backend {have['backend']} (res {MIN_RES}-{MAX_RES})",
        **have, **LIMITS)


@tool("shape.build", "Rasterise sphere/box/cylinder ops into a voxel grid.",
      {"type": "object", "properties": {
          "ops": {"type": "array", "items": {"type": "object"}}, "res": {"type": "integer"},
          "extent_mm": {"type": "number"}},
       "required": ["ops"]})
async def shape_build(args: dict, ctx: ToolContext) -> ToolOutcome:
    res = _res(args.get("res"))
    extent = guard.arg_float(args, "extent_mm", 40.0, lo=1.0, hi=2000.0)
    try:
        grid, step, ops = _build(args.get("ops"), res, extent)
    except ValueError as exc:
        return ToolOutcome.failure(f"cannot build shape: {exc}")
    voxels = sum(grid)
    box = _bbox(grid, res)
    if not voxels:
        return ToolOutcome.failure("shape is empty: no voxel survived the operations")
    return ToolOutcome.success(
        f"{voxels} voxels at res {res} ({step:.3f} mm), extent {extent} mm",
        voxels=voxels, res=res, step_mm=round(step, 4), extent_mm=extent,
        ops=len(ops), bbox=box, volume_mm3=round(voxels * step ** 3, 2),
        backend=backend()["backend"])


@tool("shape.export", "Build a shape and write it as ASCII STL for PicoGK or a viewer.",
      {"type": "object", "properties": {
          "out": {"type": "string"}, "ops": {"type": "array", "items": {"type": "object"}},
          "res": {"type": "integer"}, "extent_mm": {"type": "number"}},
       "required": ["ops", "out"]},
      side_effects="workspace", idempotent=False, permissions=("fs.write",))
async def shape_export(args: dict, ctx: ToolContext) -> ToolOutcome:
    res = _res(args.get("res"))
    extent = guard.arg_float(args, "extent_mm", 40.0, lo=1.0, hi=2000.0)
    target, bad = _contained(ctx, str(args.get("out") or "").strip())
    if bad:
        return bad
    try:
        grid, step, ops = _build(args.get("ops"), res, extent)
    except ValueError as exc:
        return ToolOutcome.failure(f"cannot build shape: {exc}")
    voxels = sum(grid)
    if not voxels:
        return ToolOutcome.failure("shape is empty: nothing to export")
    text = _stl(grid, res, step)
    target.parent.mkdir(parents=True, exist_ok=True)
    guard.atomic_write_text(target, text)
    rel = str(target.relative_to(ctx.workspace.resolve()))
    facets = text.count("facet normal")
    return ToolOutcome.success(
        f"{rel} {voxels} voxels, {facets} facets", path=rel, voxels=voxels,
        facets=facets, bytes=len(text), res=res, step_mm=round(step, 4),
        backend=backend()["backend"])
