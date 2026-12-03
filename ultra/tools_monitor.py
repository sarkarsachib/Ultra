"""Monitoring: one health snapshot over supervision, schedule, camera and host.

Reads the same state files the other tools write, so a monitor never invents a
number it cannot point at. ``monitor.watch`` samples that snapshot into a short
series for trend questions.
"""

from __future__ import annotations

import asyncio

import json
import os
import shutil
import time
from pathlib import Path

from ultra import guard
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools_camera import _nodes
from ultra.tools_supervision import _alive
from ultra.tools_voice import backends as voice_backends

OBJ = {"type": "object", "properties": {}}
MAX_SAMPLES = 10


def _supervised(ctx: ToolContext) -> dict:
    folder = ctx.workspace.resolve() / ".ultra" / "supervise"
    alive = dead = failed = 0
    if folder.is_dir():
        for meta in folder.glob("*.json"):
            try:
                row = json.loads(meta.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if row.get("stopped"):
                dead += 1
            elif _alive(int(row.get("pid") or 0)):
                alive += 1
            elif row.get("state") == "failed":
                failed += 1
            else:
                dead += 1
    return {"alive": alive, "dead": dead, "failed": failed,
            "total": alive + dead + failed}


def _scheduled(ctx: ToolContext) -> dict:
    path = ctx.workspace.resolve() / ".ultra" / "schedule.json"
    if not path.is_file():
        return {"jobs": 0, "due": 0}
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"jobs": 0, "due": 0}
    now = time.time()
    rows = [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []
    return {"jobs": len(rows),
            "due": sum(1 for row in rows if float(row.get("next_run") or 0) <= now)}


def _memory_mb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return round(int(line.split()[1]) / 1024, 1)
    except (OSError, ValueError, IndexError):
        pass
    return 0.0


def _uptime_s() -> float:
    try:
        return round(float(Path("/proc/uptime").read_text().split()[0]), 1)
    except (OSError, ValueError, IndexError):
        return 0.0


def snapshot(ctx: ToolContext) -> dict:
    try:
        load = [round(value, 2) for value in os.getloadavg()]
    except (OSError, AttributeError):
        load = [0.0, 0.0, 0.0]
    usage = shutil.disk_usage(str(ctx.workspace.resolve()))
    cams = [node for node in _nodes() if node.get("present")]
    return {
        "ts": round(time.time(), 1),
        "supervised": _supervised(ctx),
        "schedule": _scheduled(ctx),
        "camera": {"devices": len(cams), "present": bool(cams)},
        "voice": voice_backends(),
        "host": {"load": load, "mem_available_mb": _memory_mb(),
                 "uptime_s": _uptime_s(),
                 "disk_free_gb": round(usage.free / 2 ** 30, 2)},
    }


@tool("monitor.status", "One health snapshot: supervised processes, schedule, camera, host.", OBJ)
async def monitor_status(args: dict, ctx: ToolContext) -> ToolOutcome:
    snap = snapshot(ctx)
    sup = snap["supervised"]
    sched = snap["schedule"]
    return ToolOutcome.success(
        f"{sup['alive']} supervised alive, {sched['due']}/{sched['jobs']} jobs due, "
        f"camera {'present' if snap['camera']['present'] else 'absent'}, "
        f"load {snap['host']['load'][0]}",
        **snap)


@tool("monitor.watch", "Sample health N times and return the series.",
      {"type": "object", "properties": {
          "samples": {"type": "integer"}, "interval": {"type": "number"}}})
async def monitor_watch(args: dict, ctx: ToolContext) -> ToolOutcome:
    want = guard.arg_int(args, "samples", 3, lo=2, hi=MAX_SAMPLES)
    gap = guard.arg_float(args, "interval", 0.25, lo=0.0, hi=2.0)
    if gap and want > 1:
        # A wide interval over many samples must still fit one call: monitoring
        # across minutes belongs to repeated calls, not a single 50s sleep.
        gap = min(gap, 9.0 / (want - 1))
    series = []
    for index in range(want):
        if index and gap:
            await asyncio.sleep(gap)
        snap = snapshot(ctx)
        series.append({"ts": snap["ts"], "load": snap["host"]["load"][0],
                       "alive": snap["supervised"]["alive"],
                       "due": snap["schedule"]["due"],
                       "mem_mb": snap["host"]["mem_available_mb"]})
    loads = [row["load"] for row in series]
    return ToolOutcome.success(
        f"{len(series)} samples, peak load {max(loads)}",
        samples=len(series), series=series, peak_load=max(loads), last=series[-1])
