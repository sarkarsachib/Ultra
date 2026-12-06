"""Tools that report and benchmark the native core.

Two jobs: say which backend is live and why (so a slow host or a missing
toolchain is visible instead of mysterious), and measure the remaining native
path, literal search, against Python on this machine instead of quoting numbers
from someone else's. Line dedup is not measured here because it is no longer
native: ``dict.fromkeys`` beat the native hash set at every size tested.
"""

from __future__ import annotations

import asyncio
import time

from ultra import native
from ultra.ports import ToolContext, ToolOutcome, tool


#: Line count for the benchmark buffers. Big enough that the native path has
#: something to win, small enough to stay inside a tool's budget.
BENCH_LINES = 20000


@tool(
    "native.status",
    "Report which native backend is loaded (rust/cpp/python), its library path and why.",
    {"type": "object", "properties": {}},
    domains={"general", "code-dev"},
)
async def native_status(args: dict, ctx: ToolContext) -> ToolOutcome:
    info = await asyncio.to_thread(native.status)
    lines = [
        f"backend: {info['backend']}",
        f"reason: {info['reason']}",
        f"abi: {info['abi']}",
    ]
    if info["needle"]:
        lines.append(f"library: {info['needle']}")
    if info["override"]:
        lines.append(f"override: ULTRA_NATIVE={info['override']}")
    for name, error in info["errors"].items():
        lines.append(f"{name}: {error}")
    return ToolOutcome.success("\n".join(lines), **info)


@tool(
    "native.bench",
    "Time the native text paths against the pure-Python implementations on this host.",
    {"type": "object", "properties": {}},
    max_runtime_s=120.0,
    domains={"general", "code-dev"},
)
async def native_bench(args: dict, ctx: ToolContext) -> ToolOutcome:
    return await asyncio.to_thread(_bench)


def _bench() -> ToolOutcome:
    backend = native.status()["backend"]
    if backend == "python":
        return ToolOutcome.failure(
            "no native backend is loaded; build one with scripts/build_native.sh"
        )

    # Two buffers: a sparse match (a handful of hits) and a dense one (thousands
    # of hits). Native search does not win the dense case, and the report says so
    # rather than hiding it behind a friendly workload.
    rows = [f"row {index % (BENCH_LINES // 2)}" for index in range(BENCH_LINES)]
    text = "\n".join(rows) + "\n"

    def py_grep(body: str, needle: str) -> list[tuple[int, str]]:
        return [
            (number, line)
            for number, line in enumerate(body.splitlines(), 1)
            if needle in line
        ]

    results: list[str] = []
    failures: list[str] = []

    def timed(label: str, fast, slow) -> None:
        # The reference answer is taken first, so the comparison is against the
        # Python result and never against the callable itself.
        expected = slow()
        grabbed = fast()
        if grabbed != expected:
            failures.append(f"{label}: native output differed from Python")
            return

        def best(fn, runs: int = 5) -> float:
            quickest = float("inf")
            for _ in range(runs):
                start = time.perf_counter()
                fn()
                quickest = min(quickest, time.perf_counter() - start)
            return quickest

        native_s = best(fast)
        python_s = best(slow)
        ratio = python_s / native_s if native_s else 0.0
        results.append(
            f"{label}: python {python_s * 1000:.1f} ms, native {native_s * 1000:.1f} ms"
            f" ({ratio:.1f}x)"
        )

    timed(
        "grep (sparse)",
        lambda: native.grep_matches(text, "row 9999"),
        lambda: py_grep(text, "row 9999"),
    )
    timed(
        "grep (dense)",
        lambda: native.grep_matches(text, "row 7"),
        lambda: py_grep(text, "row 7"),
    )

    body = "\n".join(results) or "nothing measured"
    if failures:
        return ToolOutcome.failure("; ".join(failures), results=results)
    return ToolOutcome.success(
        f"backend {backend}\n" + body, backend=backend, lines=BENCH_LINES
    )
