"""Pure-Python reference for the native primitives.

The native backends (C++ in ``cpp/uu_core.cpp``, Rust in ``rust/src/lib.rs``)
are parity-tested against this module and never against each other: two
implementations agreeing on a shared bug is exactly the failure a reference is
there to catch.

Behaviour that both sides must reproduce exactly:

* A line is a run of bytes between ``\\n`` terminators. The terminator is not
  part of the line, and a ``\\r`` directly before it is stripped as well, so
  ``b"a\\r\\nb"`` has lines ``[b"a", b"b"]``.
* An empty buffer has no lines; a trailing terminator does not add one.
  This matches ``str.splitlines()``.
* Spans are ``(start, end)`` byte offsets whose slice is exactly the line.
"""

from __future__ import annotations

from typing import Iterable


def line_spans(buf: bytes) -> list[tuple[int, int]]:
    """Return ``(start, end)`` for every line in ``buf``."""
    spans: list[tuple[int, int]] = []
    pos = 0
    length = len(buf)
    while pos < length:
        nl = buf.find(b"\n", pos)
        end = length if nl < 0 else nl
        line_end = end
        if line_end > pos and buf[line_end - 1] == 0x0D:
            line_end -= 1
        spans.append((pos, line_end))
        pos = end + 1
    return spans


def from_spans(buf: bytes, spans: Iterable[tuple[int, int]]) -> list[bytes]:
    """Slice ``buf`` with byte spans, as an FFI caller would."""
    return [buf[start:end] for start, end in spans]


def unique_lines(buf: bytes, ignore_case: bool = False) -> list[tuple[int, int]]:
    """Spans of the first occurrence of each distinct line, in order."""
    seen: set[bytes] = set()
    out: list[tuple[int, int]] = []
    for start, end in line_spans(buf):
        key = buf[start:end]
        if ignore_case:
            key = key.lower()
        if key not in seen:
            seen.add(key)
            out.append((start, end))
    return out


def scan_lines(
    buf: bytes,
    needle: bytes,
    *,
    ignore_case: bool = False,
    invert: bool = False,
    clump: int = 0,
) -> list[tuple[int, int]]:
    """Spans of the lines containing ``needle`` (literal, not a regex).

    ``invert`` keeps the lines that do not contain it. ``clump`` merges hits
    that are at most that many lines apart: the merged span runs from the first
    hit's start to the last hit's end, with the newlines left inside it. The
    gap is measured between consecutive hits, which is what ``-A``/``-B`` style
    context means.
    """
    if not needle and not invert:
        raise ValueError("empty needle")
    hay = needle.lower() if ignore_case else needle
    hits: list[tuple[int, int, int]] = []  # (line_no, start, end)
    for line_no, (start, end) in enumerate(line_spans(buf)):
        text = buf[start:end]
        probe = text.lower() if ignore_case else text
        found = hay in probe
        if found != invert:
            hits.append((line_no, start, end))
    if clump <= 0:
        return [(start, end) for _, start, end in hits]
    merged: list[tuple[int, int]] = []
    last_hit = -1
    for line_no, start, end in hits:
        if merged and last_hit >= 0 and line_no - last_hit <= clump:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
        last_hit = line_no
    return merged
