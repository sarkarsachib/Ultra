#!/usr/bin/env python3
"""Randomised parity check: every native answer must equal the Python reference.

This is the check that catches a swap of adjacent span offsets or a line that
silently disappears; the unit tests pin the cases we already thought of, this
pins the ones we did not.

Usage: scripts/fuzz_native.py [cases] [seed]

Exit status is 1 when any backend disagrees with ``ultra/native/_ref.py``, so CI
can gate on it.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ultra import native  # noqa: E402 - after sys.path
from ultra.native import _ref  # noqa: E402 - after sys.path


# Bytes chosen to hit every edge the cores must agree on: case folding, CRLF,
# an embedded NUL, and bytes that are not valid UTF-8.
ALPHABET = (b"a", b"b", b"A", b"\n", b"\r", b" ", b"\t", b"\x00", b"\xff", b"z")
NEEDLES = (b"a", b"b", b"A", b"\n", b"ab", b" ", b"\xff", b"zz")


def _eq(left, right) -> bool:
    return [tuple(span) for span in left] == [tuple(span) for span in right]


def _run(lib, cases: int, seed: int) -> int:
    rng = random.Random(seed)
    bad = 0
    for _ in range(cases):
        buf = b"".join(rng.choice(ALPHABET) for _ in range(rng.randrange(0, 160)))

        for needle in rng.sample(NEEDLES, 3):
            for invert in (False, True):
                for clump in (0, 1, 3):
                    for limit in (0, 1, 3):
                        got = native._scan_spans(
                            lib, buf, needle, False, invert, clump, limit
                        )
                        want = _ref.scan_lines(
                            buf, needle, invert=invert, clump=clump, limit=limit
                        )
                        if not _eq(got, want):
                            bad += 1

        # The wrapper path, including the line numbers it derives and the prefix
        # it returns under a limit. Invalid bytes round-trip through
        # surrogateescape, so this covers them too.
        text = buf.decode("utf-8", "surrogateescape")
        for needle in (b"a", b"b", b" "):
            full = [
                (number, buf[start:end].decode("utf-8", "surrogateescape"))
                for number, (start, end) in enumerate(_ref.line_spans(buf), 1)
                if needle in buf[start:end]
            ]
            for limit in (0, 1, 2):
                got = native.grep_matches(text, needle.decode(), limit=limit)
                if got is None:
                    continue
                want = full[:limit] if limit else full
                if got != want:
                    bad += 1
    return bad


def main() -> int:
    cases = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261206
    libs = {}
    for name in ("cpp", "rust"):
        lib = native._load_one(name)
        if lib is not None:
            libs[name] = lib
    if not libs:
        print("FUZZ skipped: no native library was built")
        return 0
    total = 0
    for name, lib in libs.items():
        bad = _run(lib, cases, seed)
        print(f"{name}: {cases} cases, mismatches {bad}")
        total += bad
    print(f"FUZZ bad: {total}")
    return 1 if total else 0


if __name__ == "__main__":
    raise SystemExit(main())
