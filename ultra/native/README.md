# Native cores

Two shared libraries back the heavy text paths in the harness. They expose one
flat C ABI and are loaded with `ctypes`, so no Python headers, no extension
modules and no build step at install time are required.

| Backend | Source | Needs | Used for |
| --- | --- | --- | --- |
| Rust (preferred) | `rust/src/lib.rs` | `cargo` | literal line scanning via `memchr`/`memmem`, with an optional hit limit |
| C++ (always present) | `cpp/uu_core.cpp` | a C++17 compiler, no libraries | the same contract, so a host without Rust still gets the fast path |
| Python (floor) | `_ref.py` | nothing | fallback and the reference every native answer is checked against |

## Contract

The ABI (revision 2) is `uu_abi_version`, `uu_backend`, `uu_scan_lines` and
`uu_free`. A library that reports a different ABI is ignored rather than called
with the wrong signature.

The native primitive only answers a question that is *identical* to the Python
reference: literal line search, with invert/clump and a cap on returned spans.
A regex is handed back to Python instead of guessed at. Regex work stays in
`re`; the cores are not a regex engine. `max_hits` is part of the ABI so a
caller that needs one page of results does not scan a large file to the end.

Spans are `(start, end)` byte offsets whose slice is exactly the line, with the
`\n` terminator and a preceding `\r` excluded. An empty buffer has no lines and
a trailing terminator does not invent one, matching `str.splitlines()`.

## Build

```sh
./scripts/build_native.sh            # both cores, Rust skipped when cargo is absent
./scripts/build_native.sh --cpp-only # C++ only
```

Artifacts land in `ultra/native/build/` (gitignored). The script finds cargo in
`$HOME/.cargo/bin` when it is not on `PATH`.

Selection is Rust, then C++, then Python. `ULTRA_NATIVE=rust|cpp|python|off`
forces a choice; `off` disables the native path, which is what a debugging
session wants when ruling the C side out. `native.status` reports the live
backend, its library path and why a backend was skipped.

## What uses it

* `files.search` for literal patterns, including its `limit` (regex patterns
  and line numbers keep their Python behaviour).

Everything else, including all regex search, remains pure Python. `text.ops`
with `unique` used to call a native hash set; once the Python baseline was
replaced with `dict.fromkeys`, the native path lost at every size measured
(1.3x to 3.5x slower), so it was removed rather than kept as a slower option.

## Measured on this host

Ubuntu 24.04, x86-64, Python 3.12.3, g++ 13.3.0, rustc 1.100.1, both cores
built with `-O3`/LTO. Reproduce with the `native.bench` tool, which compares the
native output with Python before timing it:

| Workload | Python | Native | Ratio |
| --- | --- | --- | --- |
| `grep`, 20,000 lines / 500 distinct | 1.2 ms | 0.7 ms | 1.7x |
| `grep`, 100,000 lines / 50,000 distinct | 10.3 ms | 4.7 ms | 2.2x |
| `unique` (`dict.fromkeys` baseline vs removed native) | 2.1 ms | 7.3 ms | 0.29x |

Search gains are real but modest: Python's `in` is already a C-level substring
scan, so the native path wins 1.7-2.2x on large buffers and can be slower (0.7x
on 20,000 lines where almost every line matches) because the wrapper still has
to decode each hit. That is why the search path is measured rather than
assumed; `native.bench` runs a sparse and a dense search and reports both.

The last row is the reason there is no native dedup: `dict.fromkeys` dedups in
C, and at 5,000/20,000/100,000 lines it was 1.3x to 3.5x faster than the native
hash set. The native path was cut instead of documented as an alternative.

`max_hits` is what makes the `files.search` limit real. On a 20 MB buffer whose
first line matches, a `limit=1` scan returns in under 0.1 ms while the same scan
without a limit takes 555 ms; a match near the end costs the full scan either
way (31 ms), as it must.

## Limits and what was not verified

* Only Linux x86-64 was built and run here. The loader has `.dylib` and `.dll`
  name handling and the sources are portable C++17/Rust, but macOS and Windows
  artifacts were **not** built or tested on this host.
* Only `g++` was available; the C++ core was not compiled with clang, MSVC or
  in a musl/Alpine environment.
* `ULTRA_NATIVE_VERIFY=1` re-derives every native answer with `_ref.py` and
  falls back on a mismatch. It is off by default because it costs what the
  native path saves; the tests and the fuzzer turn it into explicit checks.
* Non-ASCII case folding is declined on purpose: Python folds Unicode case and
  the cores fold ASCII only, so returning a native answer would silently differ.
* A canonical JSON writer was built in C++ and removed: struct-by-struct
  marshalling through `ctypes` measured 6.07 ms against 0.365 ms for
  `json.dumps` on a 20 KB payload, 16x slower. The reason is recorded in the
  header comment of `cpp/uu_core.cpp` so it is not rebuilt by mistake.
* `sha256` was removed earlier for the same reason: hashlib already reaches
  about 1357 MB/s with SHA-NI on this host.

`tests/test_native.py` pins the edge cases and runs under whichever backend is
built; `scripts/fuzz_native.py` checks random buffers against the reference.
Both run in CI, and the C++-only job proves a host without Rust still works.
