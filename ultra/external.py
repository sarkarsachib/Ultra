"""Small helpers for toolsets that drive an external CLI.

Every integration in this package follows the same contract: find the binary
(or name the install), run it with a timeout, and turn its output into a
``ToolOutcome`` -- including when the binary is missing, which is reported as a
failure with the install command rather than an exception.

Two rules are enforced here once so that no toolset has to remember them:

* A child process gets an allowlisted environment, its own process group, and a
  byte cap on output. A timeout or a cancellation kills the whole group, never
  just the process we happened to spawn.
* stdout and stderr stay separate. Merging them is what made a JSON envelope
  parse "successfully" out of a warning line.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from ultra.guard import safe_env

MAX_BYTES = 1_000_000
_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


@dataclass
class Result:
    """What a finished (or killed) CLI invocation produced."""

    code: int
    out: str = ""
    err: str = ""
    timed_out: bool = False
    truncated: bool = False
    argv: list[str] = field(default_factory=list)
    json: object | None = None

    @property
    def ok(self) -> bool:
        return self.code == 0 and not self.timed_out

    @property
    def display(self) -> str:
        """stdout, with stderr appended when there is any."""
        if self.err and self.out:
            return f"{self.out.rstrip()}\n{self.err}".strip()
        return (self.out or self.err).strip()

    def tail(self, lines: int = 12) -> str:
        rows = self.display.splitlines()
        return "\n".join(rows[-max(1, lines):])

    def __iter__(self):
        """Backwards compatibility: ``code, output = await run(...)``."""
        yield self.code
        yield self.display


def _clean(text: str) -> str:
    return _ANSI.sub("", text or "").replace("\r\n", "\n")


def which(name: str, env_var: str = "", extra: tuple[str, ...] = ()) -> str | None:
    """Locate a binary: env override, then PATH, then a few known spots.

    A result must be an executable regular file, and it may not live in the
    current directory: a binary dropped into the workspace must not be picked up
    by a bare name.
    """
    override = os.environ.get(env_var) or ""
    candidates: list[str] = []
    if override:
        candidates.append(override)
    found = shutil.which(name, path=_search_path())
    if found:
        candidates.append(found)
    candidates.extend(extra)
    cwd = Path.cwd().resolve()
    for candidate in candidates:
        if not candidate:
            continue
        try:
            path = Path(candidate).expanduser()
            if not path.is_absolute():
                path = Path.cwd() / path
            path = path.resolve()
        except (OSError, RuntimeError):
            continue
        if not path.is_file() or not os.access(path, os.X_OK):
            continue
        if path.parent == cwd or cwd in path.parents:
            continue
        return str(path)
    return None


def _search_path() -> str:
    """PATH without empty entries or the current directory."""
    parts = [p for p in (os.environ.get("PATH") or "").split(os.pathsep) if p and p not in {".", ".."}]
    return os.pathsep.join(parts)


async def _drain(stream, cap: int) -> tuple[bytes, bool]:
    """Read a pipe to EOF, keeping at most ``cap`` bytes and discarding the rest."""
    chunks: list[bytes] = []
    kept = 0
    truncated = False
    while True:
        block = await stream.read(65_536)
        if not block:
            break
        if kept < cap:
            room = cap - kept
            chunks.append(block[:room])
            kept += min(len(block), room)
            if len(block) > room:
                truncated = True
        else:
            truncated = True
    return b"".join(chunks), truncated


async def run(
    argv: str | list[str],
    timeout: float = 60.0,
    *,
    cwd: Path | str | None = None,
    env: dict | None = None,
    input: bytes | str | None = None,
    cap: int = MAX_BYTES,
    new_session: bool = True,
    shell: bool = False,
) -> Result:
    """Run ``argv`` to completion and return a :class:`Result`.

    With ``shell=True`` a single command string is run through ``/bin/sh``;
    the process-group, environment and output rules are identical either way.
    """
    if shell and isinstance(argv, str):
        if not argv.strip():
            return Result(code=127, err="no command given")
        if "\x00" in argv:
            return Result(code=127, err="command contains a null byte")
        argv_list = [argv]
    else:
        args = [argv] if isinstance(argv, str) else list(argv)
        if not args:
            return Result(code=127, err="no command given")
        if any(not isinstance(item, str) for item in args):
            return Result(code=127, err="argv must be strings", argv=[str(a) for a in args])
        if any("\x00" in item for item in args):
            return Result(code=127, err="argv contains a null byte")
        argv_list = args
    workdir = str(cwd) if cwd else None
    if workdir and not Path(workdir).is_dir():
        return Result(code=127, err=f"working directory does not exist: {workdir}", argv=list(argv_list))
    payload = input.encode("utf-8") if isinstance(input, str) else input
    try:
        common = dict(
            stdin=asyncio.subprocess.PIPE if payload is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=workdir,
            env=safe_env(env),
            start_new_session=new_session,
        )
        if shell:
            proc = await asyncio.create_subprocess_shell(argv_list[0], **common)
        else:
            proc = await asyncio.create_subprocess_exec(*argv_list, **common)
    except (OSError, ValueError, NotImplementedError) as exc:
        return Result(code=127, err=f"{type(exc).__name__}: {exc}", argv=list(argv_list))

    out_task = asyncio.ensure_future(_drain(proc.stdout, cap))
    err_task = asyncio.ensure_future(_drain(proc.stderr, cap))
    writer = None
    if payload is not None and proc.stdin is not None:
        try:
            proc.stdin.write(payload)
            await proc.stdin.drain()
            proc.stdin.close()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        writer = proc.stdin

    timed_out = False
    try:
        try:
            await asyncio.wait_for(proc.wait(), timeout=max(0.1, float(timeout)))
        except asyncio.TimeoutError:
            timed_out = True
            _kill_group(proc)
            await asyncio.wait_for(proc.wait(), timeout=10)
    finally:
        # Reached on timeout and on cancellation: never leave a child behind.
        if proc.returncode is None:
            _kill_group(proc)
            try:
                await asyncio.wait_for(proc.wait(), timeout=10)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                pass
        if writer is not None:
            writer.close()
        out, out_cut = await _settle(out_task)
        err, err_cut = await _settle(err_task)

    return Result(
        code=124 if timed_out else int(proc.returncode or 0),
        out=_clean(out.decode("utf-8", "replace")),
        err=_clean(err.decode("utf-8", "replace")),
        timed_out=timed_out,
        truncated=bool(out_cut or err_cut),
        argv=list(argv_list),
    )


async def _settle(task) -> tuple[bytes, bool]:
    try:
        return await asyncio.wait_for(task, timeout=10)
    except (asyncio.TimeoutError, asyncio.CancelledError, Exception):  # noqa: BLE001
        task.cancel()
        return b"", False


def _kill_group(proc) -> None:
    """SIGKILL the child's whole process group, falling back to the child."""
    pid = getattr(proc, "pid", None)
    if not pid:
        return
    try:
        if hasattr(os, "killpg"):
            os.killpg(os.getpgid(pid), 9)
            return
    except (ProcessLookupError, PermissionError, OSError):
        pass
    try:
        proc.kill()
    except (ProcessLookupError, OSError):
        pass


def parse_json_ok(text: str) -> tuple[bool, object | None]:
    """Parse the first complete JSON document in ``text``.

    A CLI may print a banner, a warning, or several documents; a decoder that
    scans real positions is honest about which of those it found.
    """
    raw = (text or "").strip()
    if not raw:
        return False, None
    decoder = json.JSONDecoder()
    for index, char in enumerate(raw):
        if char not in "{[":
            continue
        try:
            value, _end = decoder.raw_decode(raw[index:])
        except ValueError:
            continue
        return True, value
    return False, None


def parse_json(text: str) -> object | None:
    """The parsed document, or ``None`` when there is none."""
    ok, value = parse_json_ok(text)
    return value if ok else None


async def run_json(
    argv: list[str], timeout: float = 60.0, *, cwd: Path | str | None = None
) -> Result:
    """Run a CLI and attach its parsed JSON body as ``result.json``."""
    result = await run(argv, timeout, cwd=cwd)
    result.json = parse_json(result.out)
    return result


def last_lines(text: str, count: int = 20) -> str:
    if count <= 0:
        return ""
    rows = (text or "").strip().splitlines()
    return "\n".join(rows[-count:])
