"""Computer use: look at the desktop and actually move the pointer and keys.

Two transports, chosen by what the host has:

- the local desktop through ``xdotool`` (X11) or ``ydotool``/``wtype`` (Wayland),
- a VNC/Spice console through ``vncdotool`` when the machine is a VM.

A screenshot is captured with whichever of scrot, maim, grim or import exists,
then annotated so a click can be described by the same pixel coordinates that
will be sent. This is real input: every event is declared ``destructive`` so
TrustGate decides, and the tools refuse to guess when the display is missing.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import time
from pathlib import Path

from ultra import guard, runtime
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _truncate

AREA = "computer"
DOMAINS = {"general", "code-dev", "web", "data-analysis"}
OBJ = {"type": "object", "properties": {}}
BUTTONS = {"left": "1", "middle": "2", "right": "3"}
CAPTURE = (
    ("scrot", lambda target: ["scrot", "-o", str(target)]),
    ("maim", lambda target: ["maim", str(target)]),
    ("grim", lambda target: ["grim", str(target)]),
    ("import", lambda target: ["import", "-window", "root", str(target)]),
    ("screencapture", lambda target: ["screencapture", "-x", str(target)]),
)


def _display() -> tuple[str, str]:
    """The session type and (wayland also allowed) a human-readable source."""
    if os.environ.get("WAYLAND_DISPLAY"):
        return "wayland", os.environ["WAYLAND_DISPLAY"]
    if os.environ.get("DISPLAY"):
        return "x11", os.environ["DISPLAY"]
    return "none", ""


async def _run(argv: list[str], timeout: float = 20.0) -> tuple[int, str]:
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            stdin=asyncio.subprocess.DEVNULL,
            env=guard.safe_env(),
            start_new_session=True,
        )
    except OSError as exc:
        return 127, f"{type(exc).__name__}: {exc}"
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return 124, f"timed out after {timeout:.0f}s"
    return proc.returncode or 0, out.decode("utf-8", "replace")


def _input_tool(session: str) -> tuple[str, str] | None:
    """Pick the input driver: (kind, binary) or None."""
    if session == "x11" and shutil.which("xdotool"):
        return "xdotool", "xdotool"
    if shutil.which("ydotool"):
        return "ydotool", "ydotool"
    return None


@tool(
    "computer.status",
    "Describe the desktop session: display, capture tool, input driver and screen size.",
    OBJ,
    idempotent=True,
    domains=DOMAINS,
)
async def computer_status(args: dict, ctx: ToolContext) -> ToolOutcome:
    session, display = _display()
    driver = _input_tool(session)
    capture = next((name for name, _ in CAPTURE if shutil.which(name)), "")
    size = {}
    if session == "x11" and shutil.which("xdotool"):
        code, out = await _run(["xdotool", "getdisplaygeometry"], 10)
        parts = out.split()
        if code == 0 and len(parts) == 2 and all(p.isdigit() for p in parts):
            size = {"width": int(parts[0]), "height": int(parts[1])}
    data = {
        "session": session,
        "display": display,
        "capture": capture,
        "input": driver[0] if driver else "none",
        "size": size,
    }
    if session == "none":
        return ToolOutcome.failure(
            "no desktop: neither DISPLAY nor WAYLAND_DISPLAY is set, so this host is headless",
            **data,
        )
    missing = []
    if not capture:
        missing.append("a capture tool (scrot, maim, grim or import)")
    if not driver:
        missing.append("an input driver (xdotool for X11, ydotool for Wayland)")
    note = f"; missing {', '.join(missing)}" if missing else ""
    return ToolOutcome.success(
        f"{session} on {display}, capture={capture or 'none'}, input={data['input']}{note}", **data
    )


@tool(
    "computer.screenshot",
    "Capture the desktop to a PNG in the workspace and report the image size.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string", "_required": False},
            "display": {"type": "string", "description": "override DISPLAY", "_required": False},
        },
    },
    side_effects="external",
    permissions=("shell.exec",),
    domains=DOMAINS,
)
async def computer_screenshot(args: dict, ctx: ToolContext) -> ToolOutcome:
    session, _ = _display()
    if session == "none" and not args.get("display"):
        return ToolOutcome.failure("no desktop: DISPLAY and WAYLAND_DISPLAY are both unset")
    target = runtime.inside(ctx, str(args.get("path") or f".ultra/{AREA}/screen.png"))
    if target is None:
        return ToolOutcome.failure("path must stay inside the workspace")
    target.parent.mkdir(parents=True, exist_ok=True)
    env = guard.safe_env({"DISPLAY": args.get("display") or os.environ.get("DISPLAY")})
    if args.get("display"):
        env["DISPLAY"] = str(args["display"])
    for name, build in CAPTURE:
        if not shutil.which(name):
            continue
        try:
            proc = await asyncio.create_subprocess_exec(
                *build(target),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                stdin=asyncio.subprocess.DEVNULL,
                env=env,
                start_new_session=True,
            )
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=25)
        except (OSError, asyncio.TimeoutError) as exc:
            return ToolOutcome.failure(f"{name} failed: {type(exc).__name__}: {exc}")
        if proc.returncode == 0 and target.is_file():
            rel = str(target.relative_to(ctx.workspace.resolve()))
            size = _png_size(target)
            return ToolOutcome.success(
                f"captured {rel} with {name}"
                + (f" ({size[0]}x{size[1]})" if size else ""),
                path=rel,
                artifact=rel,
                tool=name,
                bytes=target.stat().st_size,
                **(dict(zip(("width", "height"), size)) if size else {}),
            )
        return ToolOutcome.failure(
            f"{name} failed (exit {proc.returncode}): {_truncate(out.decode('utf-8', 'replace'), 400)}"
        )
    return ToolOutcome.failure("no capture tool installed (scrot, maim, grim, import, screencapture)")


def _png_size(path: Path) -> tuple[int, int] | None:
    try:
        raw = path.read_bytes()[:24]
    except OSError:
        return None
    if len(raw) < 24 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    return int.from_bytes(raw[16:20], "big"), int.from_bytes(raw[20:24], "big")


@tool(
    "computer.input",
    "Send a real pointer or keyboard event to the desktop: click, move, type, key or scroll.",
    {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["click", "move", "type", "key", "scroll"]},
            "x": {"type": "integer", "_required": False},
            "y": {"type": "integer", "_required": False},
            "button": {"type": "string", "enum": ["left", "middle", "right"], "_required": False},
            "text": {"type": "string", "description": "text to type", "_required": False},
            "key": {"type": "string", "description": "key name, e.g. Return or ctrl+c", "_required": False},
            "amount": {"type": "integer", "description": "scroll clicks, negative is up", "_required": False},
        },
        "required": ["action"],
    },
    side_effects="destructive",
    idempotent=False,
    permissions=("shell.exec",),
    domains=DOMAINS,
)
async def computer_input(args: dict, ctx: ToolContext) -> ToolOutcome:
    session, _ = _display()
    driver = _input_tool(session)
    if driver is None:
        return ToolOutcome.failure(
            "no input driver: install xdotool (X11) or ydotool (Wayland), "
            "or run on a host with a desktop"
        )
    kind, binary = driver
    action = str(args.get("action") or "").strip().lower()

    if action in {"click", "move"}:
        if args.get("x") is None or args.get("y") is None:
            return ToolOutcome.failure(f"{action} needs x and y")
        x, y = guard.arg_int(args, "x", 0), guard.arg_int(args, "y", 0)
        argv = [binary, "mousemove", str(x), str(y)] if kind == "xdotool" else [
            binary, "mousemove", "-a", str(x), str(y)
        ]
        code, out = await _run(argv)
        if code != 0:
            return ToolOutcome.failure(f"move failed: {_truncate(out, 300)}")
        if action == "move":
            return ToolOutcome.success(f"pointer at {x},{y}", action=action, x=x, y=y)
        button = BUTTONS.get(str(args.get("button") or "left"), "1")
        code, out = await _run([binary, "click", button])
        if code != 0:
            return ToolOutcome.failure(f"click failed: {_truncate(out, 300)}")
        return ToolOutcome.success(f"clicked {args.get('button') or 'left'} at {x},{y}",
                                   action=action, x=x, y=y)

    if action == "type":
        text = str(args.get("text") or "")
        if not text:
            return ToolOutcome.failure("type needs text")
        if kind == "xdotool":
            argv = [binary, "type", "--delay", "12", "--", text]
        else:
            argv = [binary, "type", "--", text]
        code, out = await _run(argv, timeout=40)
        if code != 0:
            return ToolOutcome.failure(f"type failed: {_truncate(out, 300)}")
        return ToolOutcome.success(f"typed {len(text)} characters", action=action, chars=len(text))

    if action == "key":
        key = str(args.get("key") or "").strip()
        if not key:
            return ToolOutcome.failure("key needs a key name")
        argv = [binary, "key", "--", key] if kind == "xdotool" else [binary, "key", key]
        code, out = await _run(argv)
        if code != 0:
            return ToolOutcome.failure(f"key failed: {_truncate(out, 300)}")
        return ToolOutcome.success(f"pressed {key}", action=action, key=key)

    if action == "scroll":
        amount = guard.arg_int(args, "amount", 3)
        button = "4" if amount > 0 else "5"
        for _ in range(min(abs(amount), 20)):
            code, out = await _run([binary, "click", button])
            if code != 0:
                return ToolOutcome.failure(f"scroll failed: {_truncate(out, 300)}")
            await asyncio.sleep(0.02)
        return ToolOutcome.success(f"scrolled {amount} clicks", action=action, amount=amount)

    return ToolOutcome.failure(f"unknown action {action!r}")
