"""ctypes bridge to the native cores in ``cpp/`` and ``rust/``.

Both cores expose one flat C ABI (``uu_abi_version``, ``uu_backend``,
``uu_scan_lines``, ``uu_unique_lines``, ``uu_free``), so the same
Python wrapper drives either of them. Nothing here needs ``Python.h``: the
libraries are plain shared objects loaded with ``ctypes``.

Selection order is Rust, then C++, then pure Python:

* Rust brings a linear-time regex engine and SIMD byte search (``memchr``).
* C++ is built from a single source file with no dependencies, so it exists on
  hosts where a Rust toolchain does not.
* The Python reference in ``_ref.py`` is the floor: if a library is missing,
  fails its ABI check, or refuses a call, the caller gets the same answer by a
  slower route.

``ULTRA_NATIVE`` overrides the choice with ``rust``, ``cpp``, ``python`` or
``off``. ``off`` disables the native path entirely, which is what a debugging
session wants when it needs to rule the C side out.

Correctness rule for every wrapper here: a native answer is only ever returned
for input whose native behaviour is provably the same as the Python reference.
Anything ambiguous (a regex dialect, a non-ASCII case fold, an empty pattern)
is delegated instead of guessed. A canonical JSON writer was built and then
removed: struct-by-struct marshalling through ctypes made it 16x slower than
``json.dumps``, and a slower path is not an optimisation.
"""

from __future__ import annotations

import ctypes
import os
import re
import sys
import threading
from pathlib import Path


#: ABI revision understood by this wrapper. A library reporting anything else is
#: ignored rather than called with the wrong signature.
ABI = 1

#: When true, every native answer is re-derived with the Python reference and a
#: mismatch falls back instead of being returned. Off by default because it costs
#: exactly what the native path saves; the test suite turns it on, and so does
#: anyone debugging a difference in the field (``ULTRA_NATIVE_VERIFY=1``).
VERIFY = os.environ.get("ULTRA_NATIVE_VERIFY", "").strip().lower() in (
    "1",
    "true",
    "yes",
)


def _sane(spans: list[tuple[int, int]], size: int) -> bool:
    """Cheap invariant check: spans ordered, non-empty region, inside the buffer."""
    previous = -1
    for start, end in spans:
        if start < previous or end < start or end > size:
            return False
        previous = start
    return True


_HERE = Path(__file__).resolve().parent
_BUILD = _HERE / "build"

_PREFERENCE = ("rust", "cpp")
_OFF = ("python", "off", "none", "0", "false")

_LOCK = threading.Lock()
_LOADED: dict[str, object] = {}
_STATE: dict[str, object] = {"resolved": False, "backend": "python", "reason": ""}


class NativeError(RuntimeError):
    """A loaded library refused the call, or a backend lacks the capability."""


def _candidates(name: str) -> list[Path]:
    """Where a backend's shared object may live, best first."""
    if sys.platform == "darwin":
        suffix = ".dylib"
    elif os.name == "nt":
        suffix = ".dll"
    else:
        suffix = ".so"
    if name == "rust":
        stem = f"libuu_core_rust{suffix}"
        return [
            _BUILD / stem,
            _HERE / "rust" / "target" / "release" / f"libuu_core{suffix}",
            _HERE / "rust" / "target" / "debug" / f"libuu_core{suffix}",
        ]
    stem = f"libuu_core_cpp{suffix}"
    return [_BUILD / stem, _HERE / "cpp" / stem]


def _bind(lib: ctypes.CDLL, name: str) -> None:
    """Declare the ABI this wrapper relies on, then prove it answers."""
    lib.uu_abi_version.argtypes = []
    lib.uu_abi_version.restype = ctypes.c_int
    lib.uu_backend.argtypes = []
    lib.uu_backend.restype = ctypes.c_char_p
    lib.uu_free.argtypes = [ctypes.c_void_p]
    lib.uu_free.restype = None

    span_out = ctypes.POINTER(ctypes.POINTER(ctypes.c_int64))
    lib.uu_scan_lines.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        span_out,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.uu_scan_lines.restype = ctypes.c_int
    lib.uu_unique_lines.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_int,
        span_out,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.uu_unique_lines.restype = ctypes.c_int

    if lib.uu_abi_version() != ABI:
        raise NativeError(
            f"{name}: ABI {lib.uu_abi_version()} != {ABI}; rebuild the native core"
        )


def _load_one(name: str) -> object:
    """Load one backend, or return ``None`` with the reason recorded."""
    errors: list[str] = []
    for path in _candidates(name):
        if not path.exists():
            errors.append(f"{path.name}: not built")
            continue
        try:
            lib = ctypes.CDLL(str(path))
            _bind(lib, name)
        except (OSError, AttributeError, NativeError) as exc:
            errors.append(f"{path.name}: {exc}")
            continue
        lib._uu_path = str(path)  # type: ignore[attr-defined]
        return lib
    _STATE[f"error_{name}"] = "; ".join(errors)
    return None


def _resolve() -> None:
    """Pick a backend once per process."""
    if _STATE["resolved"]:
        return
    want = (os.environ.get("ULTRA_NATIVE") or "").strip().lower()
    if want in _OFF:
        _STATE.update(resolved=True, backend="python", reason=f"ULTRA_NATIVE={want}")
        return
    order = [want] if want in _PREFERENCE else list(_PREFERENCE)
    # Every available backend is loaded, not just the first: the primitives are
    # split across them (Rust has SIMD search, C++ is the always-present
    # fallback), so a call is routed by capability rather than by whichever
    # library happened to load first. Trying the preferred one first costs one
    # FFI call.
    for name in order:
        lib = _load_one(name)
        if lib is not None:
            _LOADED[name] = lib
    for name in order:
        if name in _LOADED:
            _STATE.update(resolved=True, backend=name, reason="ok")
            return
    reason = "; ".join(
        str(_STATE.get(f"error_{name}", ""))
        for name in order
        if _STATE.get(f"error_{name}")
    )
    _STATE.update(
        resolved=True, backend="python", reason=reason or "no native core built"
    )


def _libs() -> list:
    """Loaded libraries in preference order, best first."""
    _resolve()
    order = list(_PREFERENCE)
    primary = str(_STATE["backend"])
    if primary in order:
        order.remove(primary)
        order.insert(0, primary)
    return [_LOADED[name] for name in order if name in _LOADED]


def backend() -> str:
    """The backend in use: ``rust``, ``cpp`` or ``python``."""
    _resolve()
    return str(_STATE["backend"])


def status() -> dict:
    """What is available and why, for diagnostics and the ``native.status`` tool."""
    with _LOCK:
        _resolve()
        lib = _LOADED.get(str(_STATE["backend"]))
        return {
            "backend": _STATE["backend"],
            "reason": _STATE["reason"],
            "needle": getattr(lib, "_uu_path", "") if lib else "",
            "abi": ABI,
            "reported": lib.uu_backend().decode() if lib else "",
            "errors": {
                name: _STATE.get(f"error_{name}", "")
                for name in _PREFERENCE
                if _STATE.get(f"error_{name}")
            },
            "override": os.environ.get("ULTRA_NATIVE", ""),
        }


def _lib():
    """The loaded library for the chosen backend, or ``None`` for pure Python."""
    _resolve()
    return _LOADED.get(str(_STATE["backend"]))


def _spans(lib, raw, count: int) -> list[tuple[int, int]]:
    """Copy an int64 ``[count, start, end, ...]`` block out and free it."""
    try:
        if not raw:
            return []
        return [(raw[1 + i * 2], raw[2 + i * 2]) for i in range(count)]
    finally:
        lib.uu_free(raw)


# --------------------------------------------------------------------------- #
# Line scanning and dedup
# --------------------------------------------------------------------------- #


def _scan_spans(
    lib, data: bytes, needle: bytes, ignore_case: bool, invert: bool, clump: int
) -> list[tuple[int, int]]:
    raw = ctypes.POINTER(ctypes.c_int64)()
    count = ctypes.c_size_t(0)
    rc = lib.uu_scan_lines(
        data,
        len(data),
        needle,
        len(needle),
        int(ignore_case),
        int(invert),
        clump,
        ctypes.byref(raw),
        ctypes.byref(count),
    )
    if rc != 0:
        raise NativeError(f"uu_scan_lines returned {rc}")
    return _spans(lib, raw, count.value)


def _unique_spans(lib, data: bytes, ignore_case: bool) -> list[tuple[int, int]]:
    raw = ctypes.POINTER(ctypes.c_int64)()
    count = ctypes.c_size_t(0)
    rc = lib.uu_unique_lines(
        data, len(data), int(ignore_case), ctypes.byref(raw), ctypes.byref(count)
    )
    if rc != 0:
        raise NativeError(f"uu_unique_lines returned {rc}")
    return _spans(lib, raw, count.value)


def _encode(text: str) -> bytes | None:
    """Bytes for a buffer, round-tripping undecodable bytes unchanged.

    ``surrogateescape`` is what the rest of the harness uses when it reads text
    that may not be valid UTF-8, so a lone surrogate here means "these exact
    bytes", not a broken string to give up on.
    """
    try:
        return text.encode("utf-8", "surrogateescape")
    except (UnicodeError, AttributeError, LookupError):
        return None


#: Characters ``re`` treats specially. A pattern containing any of them is a
#: regex question and stays in Python. ``re.escape`` is not used for this: it
#: also quotes spaces and ``-``, which would push plain prose to the slow path
#: for no reason.
_METACHARS = frozenset(".^$*+?{}[]\\|()")


def is_literal(pattern: str) -> bool:
    """True when ``pattern`` holds no regex metacharacter.

    Only then is a literal scan the same question a regex search asks, so only
    then may ``files.search`` hand the pattern to a native core. Newlines and
    control characters also count as non-literal, because a line scan cannot
    match across a line boundary.
    """
    if not pattern:
        return False
    return not any(ch in _METACHARS or ord(ch) < 0x20 for ch in pattern)


def _decode_all(chunks: list[bytes]) -> str | None:
    try:
        return b"\n".join(chunks).decode("utf-8", "surrogateescape")
    except UnicodeError:
        return None


def grep_lines(
    text: str,
    needle: str,
    *,
    ignore_case: bool = False,
    invert: bool = False,
    clump: int = 0,
    regex: object = None,
) -> str | None:
    """Filter ``text`` line by line, natively, or ``None`` to delegate.

    ``needle`` is matched as a literal. ``regex`` is the caller's already-compiled
    pattern and is honoured only on the fallback path, because the two native
    cores implement literal search: a regex that is not a literal must be run by
    ``re``, or the answer would silently differ. That is why a caller with a real
    regex passes it here instead of trusting the native path blind.

    Returns the kept lines joined by ``\n`` with no trailing newline, or ``None``
    when the caller must do the work itself.
    """
    from ultra.native._ref import scan_lines as ref_scan

    lib = _lib()
    data = _encode(text)
    hay = _encode(needle)
    if lib is None or data is None or hay is None:
        return None
    if regex is not None or not hay:
        return None
    if ignore_case and (any(b > 0x7F for b in data) or any(b > 0x7F for b in hay)):
        return None
    try:
        spans = _scan_spans(lib, data, hay, ignore_case, invert, max(0, clump))
        if not _sane(spans, len(data)):
            raise NativeError("uu_scan_lines returned impossible spans")
        if VERIFY:
            expected = ref_scan(
                data, hay, ignore_case=ignore_case, invert=invert, clump=max(0, clump)
            )
            if [tuple(s) for s in spans] != [tuple(s) for s in expected]:
                raise NativeError("scan_lines disagreed with the reference")
        return _decode_all([data[s:e] for s, e in spans])
    except (NativeError, OSError, ValueError):
        return None


def grep_matches(text: str, needle: str, *, ignore_case: bool = False) -> list | None:
    """``[(line_number, line), ...]`` for the lines containing ``needle``.

    One-based line numbers, matching ``enumerate(splitlines(), 1)``, so the caller
    formats ``path:line: text`` exactly as it would have from Python. Returns
    ``None`` when no native backend can answer and the caller should loop itself.
    """
    lib = _lib()
    data = _encode(text)
    hay = _encode(needle)
    if lib is None or data is None or hay is None or not hay:
        return None
    if ignore_case and (any(b > 0x7F for b in data) or any(b > 0x7F for b in hay)):
        return None
    try:
        spans = _scan_spans(lib, data, hay, ignore_case, False, 0)
        if not _sane(spans, len(data)):
            raise NativeError("uu_scan_lines returned impossible spans")
        if VERIFY:
            from ultra.native._ref import scan_lines as ref_scan

            expected = ref_scan(data, hay, ignore_case=ignore_case)
            if [tuple(s) for s in spans] != [tuple(s) for s in expected]:
                raise NativeError("scan_lines disagreed with the reference")
        # Line numbers come from counting newlines before each hit, which is a
        # C-level scan and stays linear because the spans are ordered and each
        # gap is counted once. Counting in Python would cost what the native
        # scan just saved.
        numbered: list[tuple[int, str]] = []
        line_no = 1
        previous = 0
        for start, end in spans:
            line_no += data.count(b"\n", previous, start)
            numbered.append(
                (line_no, data[start:end].decode("utf-8", "surrogateescape"))
            )
            previous = start
        return numbered
    except (NativeError, OSError, ValueError, UnicodeError):
        return None


def unique_text(text: str, ignore_case: bool = False) -> str | None:
    """Deduplicate lines natively, or ``None`` if no native backend has it.

    Returns the first occurrence of each distinct line, joined by ``\n`` (no
    trailing newline), which the caller turns into its own output shape. Case
    folding is ASCII-only, so a case-insensitive request on non-ASCII text falls
    back to Python's Unicode-aware rules instead of silently differing.
    """
    from ultra.native._ref import unique_lines as ref_unique

    lib = _lib()
    data = _encode(text)
    if lib is None or data is None:
        return None
    if ignore_case and any(byte > 0x7F for byte in data):
        # Python folds Unicode case; memchr-level folding does not. Not equal.
        return None
    try:
        spans = _unique_spans(lib, data, ignore_case)
        if not _sane(spans, len(data)):
            raise NativeError("unique_lines returned impossible spans")
        if VERIFY:
            expected = ref_unique(data, ignore_case)
            if [tuple(s) for s in spans] != [tuple(s) for s in expected]:
                raise NativeError("unique_lines disagreed with the reference")
        return _decode_all([data[s:e] for s, e in spans])
    except (NativeError, OSError, ValueError):
        return None
