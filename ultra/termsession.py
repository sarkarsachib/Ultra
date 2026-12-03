"""One PTY host process for a terminal session.

Started detached by ``ultra.tools_terminal.open_session`` as
``python -m ultra.termsession <folder>``. The folder holds ``meta.json`` (the
command and working directory), ``in.fifo`` (input), ``out.log`` (output) and
the pid files the tools read. The host owns the PTY, forwards FIFO bytes to the
shell and appends everything the shell prints to the log, so tool calls in
another process can drive a real interactive terminal without a server.
"""

from __future__ import annotations

import fcntl
import json
import os
import pty
import select
import signal
import struct
import sys
import termios
from pathlib import Path

from ultra import guard

CHUNK = 65_536


def _drain(fd: int, out) -> None:
    while True:
        try:
            data = os.read(fd, CHUNK)
        except OSError:
            return
        if not data:
            return
        out.write(data)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1:
        print("usage: python -m ultra.termsession <session-folder>", file=sys.stderr)
        return 2
    folder = Path(argv[0])
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    command = [str(part) for part in meta.get("command") or []]
    if not command:
        print("meta.json names no command", file=sys.stderr)
        return 2

    pid, fd = pty.fork()
    if pid == 0:  # child: the shell itself
        try:
            os.chdir(str(meta.get("cwd") or "."))
            os.execvp(command[0], command)
        except BaseException:  # noqa: BLE001 - the child must never fall back
            os._exit(127)

    holder = {"pid": pid}

    def stop(_signum, _frame):
        try:
            os.kill(pid, signal.SIGHUP)
        except OSError:
            pass
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    try:
        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 120, 0, 0))
    except OSError:
        pass

    # O_RDWR keeps a reader on the FIFO at all times, so opening the write side
    # never blocks and a reader never mistakes "no writer yet" for EOF.
    reader = os.open(folder / "in.fifo", os.O_RDWR | os.O_NONBLOCK)
    guard.atomic_write_text(folder / "pid", str(pid))

    status = None
    with open(folder / "out.log", "ab", buffering=0) as out:
        while True:
            try:
                ready, _, _ = select.select([fd, reader], [], [], 0.5)
            except InterruptedError:
                continue
            if fd in ready:
                try:
                    data = os.read(fd, CHUNK)
                except OSError:
                    data = b""
                if not data:
                    break
                out.write(data)
            if reader in ready:
                try:
                    data = os.read(reader, CHUNK)
                except BlockingIOError:
                    data = b""
                if data:
                    try:
                        os.write(fd, data)
                    except OSError:
                        break
            try:
                done, code = os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                done, code = pid, 0
            if done:
                status = code
                break
        _drain(fd, out)

    if status is None:
        try:
            _, status = os.waitpid(pid, 0)
        except OSError:
            status = 0
    guard.atomic_write_text(folder / "exit", str(os.waitstatus_to_exitcode(status)))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
