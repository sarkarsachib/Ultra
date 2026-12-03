"""Gesture controls from live camera frames, no ML dependency.

Frames are reduced to a small luma grid, consecutive deltas are measured, and
the motion centroid and mass decide between swipe-left, swipe-right, push, pull
and idle. Optional MediaPipe-style landmarking is out of scope; this is the
fallback that works on any V4L2 camera and is fully unit-testable.
"""

from __future__ import annotations

import asyncio

from ultra import guard
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools_camera import _capture, _nodes

OBJ = {"type": "object", "properties": {}}
GRID_W, GRID_H = 16, 12
THRESHOLD = 12.0
MAX_FRAMES = 6


def _luma(rows: list[bytes], width: int, height: int) -> list[list[float]]:
    grid = []
    for gy in range(GRID_H):
        y0 = gy * height // GRID_H
        y1 = max(y0 + 1, (gy + 1) * height // GRID_H)
        line = []
        for gx in range(GRID_W):
            x0 = gx * width // GRID_W
            x1 = max(x0 + 1, (gx + 1) * width // GRID_W)
            total = count = 0
            for y in range(y0, min(y1, height)):
                row = rows[y]
                for x in range(x0, min(x1, width)):
                    at = x * 3
                    total += (row[at] + row[at + 1] + row[at + 2]) // 3
                    count += 1
            line.append(total / max(count, 1))
        grid.append(line)
    return grid


def _delta(before: list[list[float]], after: list[list[float]]) -> list[tuple[int, int, float]]:
    cells = []
    for y in range(GRID_H):
        for x in range(GRID_W):
            diff = after[y][x] - before[y][x]
            if abs(diff) >= THRESHOLD:
                cells.append((x, y, diff))
    return cells


def _centroid(cells: list[tuple[int, int, float]]) -> float:
    mass = sum(abs(d) for _, _, d in cells)
    return sum(x * abs(d) for x, _, d in cells) / mass if mass else 0.0


def classify(shots: list[dict]) -> tuple[str, float, float]:
    """Return (gesture, confidence, motion) for captured frames in order."""
    if len(shots) < 2:
        return "idle", 0.0, 0.0
    grids = [_luma(shot["rows"], shot["width"], shot["height"]) for shot in shots]
    deltas = [_delta(grids[i], grids[i + 1]) for i in range(len(grids) - 1)]
    mass = [sum(abs(d) for _, _, d in frame) for frame in deltas]
    if not any(mass):
        return "idle", 0.0, 0.0
    first = next(frame for frame in deltas if frame)
    last = next(frame for frame in reversed(deltas) if frame)
    shift = _centroid(last) - _centroid(first)
    growth = mass[-1] / max(mass[0], 1e-6)
    strength = min(1.0, sum(mass) / (GRID_W * GRID_H * 60.0))
    confidence = round(0.4 + 0.6 * strength, 2)
    if growth >= 1.35:
        return "push", confidence, round(sum(mass) / len(mass), 1)
    if growth <= 0.74:
        return "pull", confidence, round(sum(mass) / len(mass), 1)
    if shift >= 1.5:
        return "swipe-right", confidence, round(sum(mass) / len(mass), 1)
    if shift <= -1.5:
        return "swipe-left", confidence, round(sum(mass) / len(mass), 1)
    return "move", confidence, round(sum(mass) / len(mass), 1)


def _device(raw: object) -> str:
    name = str(raw or "").strip()
    if name:
        return name
    for node in _nodes():
        if node.get("present"):
            return str(node["device"])
    return ""


@tool("gesture.watch", "Read live camera frames and classify a hand gesture.",
      {"type": "object", "properties": {
          "device": {"type": "string"}, "frames": {"type": "integer"},
          "interval": {"type": "number"}, "width": {"type": "integer"},
          "height": {"type": "integer"}, "timeout": {"type": "number"}},
       "required": []})
async def gesture_watch(args: dict, ctx: ToolContext) -> ToolOutcome:
    device = _device(args.get("device"))
    if not device:
        return ToolOutcome.failure("no video capture devices on this host")
    if not device.startswith("/dev/video"):
        return ToolOutcome.failure("device must be a /dev/video* node")
    want = guard.arg_int(args, "frames", 3, lo=2, hi=MAX_FRAMES)
    width = guard.arg_int(args, "width", 160, lo=16, hi=640)
    height = guard.arg_int(args, "height", 120, lo=16, hi=480)
    timeout = guard.arg_float(args, "timeout", 3.0, lo=0.2, hi=15.0)
    gap = guard.arg_float(args, "interval", 0.15, lo=0.0, hi=2.0)
    shots = []
    try:
        for index in range(want):
            if index and gap:
                await asyncio.sleep(gap)
            shots.append(await asyncio.to_thread(_capture, device, width, height, timeout))
    except OSError as exc:
        return ToolOutcome.failure(f"gesture capture from {device} failed: {exc}")
    gesture, confidence, motion = classify(shots)
    return ToolOutcome.success(
        f"{gesture} (confidence {confidence}, motion {motion})",
        gesture=gesture, confidence=confidence, motion=motion, frames=len(shots),
        device=device, width=width, height=height)
