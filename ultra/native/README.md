# Native cores

Two shared libraries back the heavy text paths in the harness. They expose one
flat C ABI and are loaded with `ctypes`, so no Python headers, no extension
modules and no build step at install time are required.

| Backend | Source | Needs | Used for |
| --- | --- | --- | --- |
| Rust (preferred) | `rust/src/lib.rs` | `cargo` | literal search via `memchr`/`memmem`, line scanning, dedup |
| C++ (always present) | `cpp/uu_core.cpp` | a C++17 compiler, no libraries | the same contract, so a host without Rust still gets the fast path |
| Python (floor) | `_ref.py` | nothing | fallback and the reference every native answer is checked against |

## Contract

The ABI is `uu_abi_version`, `uu_backend`, `uu_scan_lines`, `uu_unique_lines`
and `uu_free`. A library that reports a different ABI is ignored rather than
called with the wrong signature.

The native primitives only answer questions that are *identical* to the Python
reference: literal line search (with invert/clump), and first-occurrence
deduplication. A regex, an empty needle, or a non-ASCII case fold is handed
back to Python instead of guessed at. Regex work stays in `re`; the cores are
not a regex engine.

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

* `files.search` for literal patterns (regex patterns and line numbers keep
  their Python behaviour).
* `text.ops` with the `unique` operation.

Everything else, including all regex search, remains pure Python.

## Measured on this host

Ubuntu 24.04, x86-64, Python 3.12.3, g++ 13.3.0, rustc 1.100.1, both cores
built with `-O3`/LTO. Reproduce with the `native.bench` tool, which compares the
native output with Python before timing it:

| Workload | Python | Native | Ratio |
| --- | --- | --- | --- |
| `unique`, 20,000 lines / 500 distinct | 59.2 ms | 1.2 ms | 51x |
| `unique`, 20,000 lines / 10,000 distinct | 1110 ms | 6.2 ms | 180x |
| `grep`, 20,000 lines / 500 distinct | 1.2 ms | 0.7 ms | 1.7x |
| `grep`, 100,000 lines / 50,000 distinct | 10.3 ms | 4.7 ms | 2.2x |

Dedup is the large win because the Python path is a list scan (quadratic on
repeated lines) while the cores use a hash set. Search gains much less: Python's
`in` is already a C-level substring scan, so the native path wins 1.7-2.2x on
large buffers and can be slower (0.7x on 20,000 lines where almost every line
matches) because the wrapper still has to decode each hit. That is why the
search path is measured rather than assumed; `native.bench` reproduces these
numbers on the host it runs on.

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
