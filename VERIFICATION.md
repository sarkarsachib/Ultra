# What the tests actually prove

This file records what was exercised in the environment this tree was built and
verified in, and what was only reached through mocks, argument validation or the
missing-backend path. It exists so a green suite is not read as more evidence
than it is.

Verified on: Ubuntu 24.04, Linux x86-64, Python 3.12.3, g++ 13.3.0, rustc
1.100.1. Anything outside that list is unverified, including macOS and Windows.

## Exercised for real

* The kernel suite (`tests/test_ultra2.py`): toolsets, event log, checkpoints,
  forks, flashback, tier routing, watchdog state, the task queue, guardrails and
  the review regressions. 287 tests at this commit.
* The native suite (`tests/test_native.py`): 17 tests, run with Rust, with C++
  and with `ULTRA_NATIVE=off`. Every native answer is compared with the
  pure-Python reference in `ultra/native/_ref.py`.
* The native fuzzer (`scripts/fuzz_native.py`): random buffers against
  `_ref.py`, both backends, including the `max_hits` prefix contract.
* `ports.audit()` over the whole registry, and the tool-name/schema rules it
  enforces.

## Environment limitations

These are the reasons some paths are only proven to degrade, not to work.

* **No `bwrap`.** `sandbox.run` (the real kernel sandbox) could not be executed;
  only its argument and rlimit construction is tested.
* **No external binaries.** `codegraph`, `kiri`, `rea`, `agent-desktop`, `fd`,
  `tesseract`, `ffmpeg`, `xclip`/`wl-copy` are absent. The `codegraph`, `kiri`,
  `rea`, `desktop`, camera/OCR, hardware and clipboard toolsets were verified
  only through mocked envelopes and their failure paths.
* **No optional Python dependencies.** `pyttsx3`, `faster-whisper`, `pycogk`,
  `laya`, `numpy` and `PIL` are not installed. Voice, shape, decide and image
  paths therefore only proved their "missing backend" degradation, never a real
  synthesis, transcription or decision run.
* **No display and no browser driver.** `DISPLAY=none`, no Playwright/Selenium,
  so every GUI-driven path (computer-use, gesture classification, phone
  mirroring, browser windows) is unverified, and the browser toolset's real page
  I/O was not exercised.
* **One provider key.** Only `OPENAI_API_KEY` is set; `ANTHROPIC_API_KEY` and
  `GOOGLE_API_KEY` are not. Provider fallback chains in `llm.*` are untested
  beyond argument validation, and a real degraded-mode drain was not run
  against a live provider.
* **Linux only.** Process-group signalling, `flock`, SIGTERM to SIGKILL
  escalation and executable-bit preservation were not checked on macOS or
  Windows, where the code takes different branches.
* **Native builds.** Only Linux x86-64 was built and run. The loader handles
  `.dylib` and `.dll` names and the sources are portable C++17/Rust, but no
  macOS or Windows artifact was produced here. No clang, MSVC or musl build was
  attempted.

## Native text paths

* `files.search` uses the native scan for literal patterns and keeps regex
  search in `re`. The hit limit is part of the native ABI, so a file with more
  matches than the caller asked for is not scanned to the end.
* Deduplication is **not** native. `dict.fromkeys` was measured against the
  native hash set at 5,000, 20,000 and 100,000 lines and won every time
  (1.3x-3.5x), so the native dedup path was removed rather than kept as a slower
  alternative. See `ultra/native/README.md`.
* Per-call reference verification is opt-in (`ULTRA_NATIVE_VERIFY=1`) because it
  costs what the native path saves. The tests and fuzzer perform the comparison
  explicitly.

## Enforcement

The manual run noted in earlier reviews is now automated:
`.github/workflows/ultra-native.yaml` builds both cores on every push and pull
request, runs `tests.test_native` (17 tests) and `tests.test_ultra2` (287 tests),
asserts `ports.audit() == []` and fuzzes both backends. A second job builds C++
only and runs the suite with `ULTRA_NATIVE=cpp` and `ULTRA_NATIVE=python`, so the
fallback paths are covered too.

## Capability inventory

These already exist in the tree:

| Capability | Where |
| --- | --- |
| Whole-task checkpoints, files/state/memory/conversation | `ultra/checkpoint.py`, `ultra/tools_checkpoint.py` |
| Fork from a checkpoint, compare and keep a winner | `checkpoint.fork`, `fork.create/list/compare/keep/drop` |
| Per-file undo snapshots | `ultra/flashback.py`, `ultra/tools_flashback.py` |
| Speculative execution in a throwaway copy, `shell.run` semantics, diff and apply | `ultra/speculate.py`, `ultra/tools_speculate.py` (explicit tool; not auto-wrapped around every risky call) |
| Tested skill library, distill/retrieve/eval | `ultra/skills.py`, `ultra/tools_skills.py` |
| Tier routing, gates, cascade with verification | `ultra/tiers.py`, `ultra/agent.py` |
| Provider watchdog, degraded ladder, queue | `ultra/watchdog*`, `ultra/degrade.py`, `ultra/taskqueue.py` |
| Authenticated chat channels | `ultra/channel.py`, `ultra/tools_gateway.py` |
| Autopilot with bounded cycles | `ultra/tools_autopilot.py` |
| Accessibility-tree desktop control; screenshots live in a separate `computer` toolset | `ultra/tools_desktop.py`, `ultra/tools_computer.py` |
| Deterministic event log and replay | `ultra/core.py` (`EventLog`), `python -m ultra replay` |
| Sub-agents with narrowed toolsets and budgets | `ultra/tools_swarm.py`, `Agent.spawn_subagent` |

Not implemented in this tree at this commit:

* Provenance/taint tracking with gates on `shell.run`, HTTP and memory writes.
* A persistent world model of projects, devices and accounts.
* A code-graph blast-radius score feeding approvals and test selection.
* Learned permission rules from past approvals.
* Recorded computer-use macros replayed from the accessibility tree.
* A separate adversarial verifier agent. Verification today is the per-domain
  checks in `UltraAgent.verify` plus the cascade's optional `verify` callback.
