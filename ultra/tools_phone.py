"""Phone use over adb: one device, its screen, its taps, its files.

Nothing here wraps a device SDK. ``adb`` is the transport, so the same code
drives a USB phone in a developer machine, an emulator, or a phone on the
network reachable by ``adb connect``. Every tool names the device it acts on and
reports what it saw, rather than assuming the first device is the right one.
"""

from __future__ import annotations

import asyncio
import shutil
import time
from pathlib import Path

from ultra import guard, runtime
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _truncate

AREA = "phone"
DOMAINS = {"general", "code-dev", "web"}
OBJ = {"type": "object", "properties": {}}
INSTALL = "install it with your platform's android-tools-adb package"


def _adb() -> str | None:
    return shutil.which("adb")


async def _adb_run(argv: list[str], timeout: float = 30.0) -> tuple[int, str]:
    binary = _adb()
    if binary is None:
        return 127, f"adb is not installed; {INSTALL}"
    try:
        proc = await asyncio.create_subprocess_exec(
            binary,
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            stdin=asyncio.subprocess.DEVNULL,
            env=guard.safe_env(),
            start_new_session=True,
        )
    except OSError as exc:
        return 127, f"cannot run adb: {exc}"
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return 124, f"adb timed out after {timeout:.0f}s"
    return proc.returncode or 0, out.decode("utf-8", "replace")


def _target(args: dict) -> list[str]:
    serial = str(args.get("device") or "").strip()
    return ["-s", serial] if serial else []


@tool(
    "phone.devices",
    "List attached Android devices with serial, state, model and android version.",
    OBJ,
    idempotent=True,
    domains=DOMAINS,
)
async def phone_devices(args: dict, ctx: ToolContext) -> ToolOutcome:
    if _adb() is None:
        return ToolOutcome.failure(f"adb is not installed; {INSTALL}", installed=False)
    code, out = await _adb_run(["devices", "-l"], timeout=20)
    if code != 0:
        return ToolOutcome.failure(f"adb devices failed: {_truncate(out, 400)}")
    devices = []
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 2:
            continue
        row = {"serial": parts[0], "state": parts[1]}
        for token in parts[2:]:
            if ":" in token:
                key, _, value = token.partition(":")
                row[key] = value
        devices.append(row)
    if not devices:
        return ToolOutcome.success("no devices (start an emulator or plug one in)", devices=[])
    return ToolOutcome.success(
        f"{len(devices)} device(s): " + ", ".join(f"{d['serial']} ({d['state']})" for d in devices),
        devices=devices,
        count=len(devices),
    )


@tool(
    "phone.info",
    "Report one device's model, android version, sdk level, screen size and battery.",
    {"type": "object", "properties": {"device": {"type": "string", "_required": False}}},
    idempotent=True,
    domains=DOMAINS,
)
async def phone_info(args: dict, ctx: ToolContext) -> ToolOutcome:
    if _adb() is None:
        return ToolOutcome.failure(f"adb is not installed; {INSTALL}")
    target = _target(args)
    info: dict = {}

    async def prop(name: str) -> str:
        code, out = await _adb_run([*target, "shell", "getprop", name], timeout=15)
        return out.strip() if code == 0 else ""

    info["model"] = await prop("ro.product.model")
    info["android"] = await prop("ro.build.version.release")
    info["sdk"] = await prop("ro.build.version.sdk")
    code, size = await _adb_run([*target, "shell", "wm", "size"], timeout=15)
    if code == 0:
        line = [ln for ln in size.splitlines() if ":" in ln]
        info["screen"] = line[-1].split(":", 1)[1].strip() if line else ""
    code, battery = await _adb_run([*target, "shell", "dumpsys", "battery"], timeout=20)
    if code == 0:
        for ln in battery.splitlines():
            if "level:" in ln:
                info["battery_pct"] = ln.split(":", 1)[1].strip()
                break
    if not info.get("model"):
        return ToolOutcome.failure(f"no device answered ({info})", **info)
    return ToolOutcome.success(
        f"{info['model']} android {info.get('android') or '?'} "
        f"({info.get('screen') or 'unknown size'}, battery {info.get('battery_pct') or '?'}%)",
        **info,
    )


@tool(
    "phone.screenshot",
    "Capture the device screen to a PNG in the workspace.",
    {
        "type": "object",
        "properties": {
            "device": {"type": "string", "_required": False},
            "path": {"type": "string", "_required": False},
        },
    },
    side_effects="external",
    permissions=("shell.exec",),
    domains=DOMAINS,
)
async def phone_screenshot(args: dict, ctx: ToolContext) -> ToolOutcome:
    if _adb() is None:
        return ToolOutcome.failure(f"adb is not installed; {INSTALL}")
    target = runtime.inside(
        ctx, str(args.get("path") or f".ultra/{AREA}/screen-{int(time.time())}.png")
    )
    if target is None:
        return ToolOutcome.failure("path must stay inside the workspace")
    target.parent.mkdir(parents=True, exist_ok=True)
    remote = "/sdcard/ultra-screen.png"
    code, out = await _adb_run(
        [*_target(args), "shell", "screencap", "-p", remote], timeout=40
    )
    if code != 0:
        return ToolOutcome.failure(f"screencap failed: {_truncate(out, 300)}")
    code, out = await _adb_run(
        [*_target(args), "pull", remote, str(target)], timeout=60
    )
    if code != 0 or not target.is_file():
        return ToolOutcome.failure(f"pull failed: {_truncate(out, 300)}")
    rel = str(target.relative_to(ctx.workspace.resolve()))
    return ToolOutcome.success(
        f"captured {rel} ({target.stat().st_size} bytes)",
        path=rel,
        artifact=rel,
        bytes=target.stat().st_size,
    )


@tool(
    "phone.input",
    "Send real input to the device: tap, swipe, text, key, or a back/home/wake shortcut.",
    {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["tap", "swipe", "text", "key", "back", "home", "wake", "lock"],
            },
            "device": {"type": "string", "_required": False},
            "x": {"type": "integer", "_required": False},
            "y": {"type": "integer", "_required": False},
            "x2": {"type": "integer", "_required": False},
            "y2": {"type": "integer", "_required": False},
            "duration_ms": {"type": "integer", "_required": False},
            "text": {"type": "string", "_required": False},
            "key": {"type": "string", "description": "KEYCODE_* name or number", "_required": False},
        },
        "required": ["action"],
    },
    side_effects="destructive",
    idempotent=False,
    permissions=("shell.exec",),
    domains=DOMAINS,
)
async def phone_input(args: dict, ctx: ToolContext) -> ToolOutcome:
    if _adb() is None:
        return ToolOutcome.failure(f"adb is not installed; {INSTALL}")
    base = _target(args)
    action = str(args.get("action") or "").strip().lower()

    if action in {"tap", "swipe"}:
        if args.get("x") is None or args.get("y") is None:
            return ToolOutcome.failure(f"{action} needs x and y")
        x, y = guard.arg_int(args, "x", 0), guard.arg_int(args, "y", 0)
        if action == "tap":
            argv = ["shell", "input", "tap", str(x), str(y)]
            described = f"tapped {x},{y}"
        else:
            x2 = guard.arg_int(args, "x2", x)
            y2 = guard.arg_int(args, "y2", y)
            ms = guard.arg_int(args, "duration_ms", 300, lo=0)
            argv = ["shell", "input", "swipe", str(x), str(y), str(x2), str(y2), str(ms)]
            described = f"swiped {x},{y} -> {x2},{y2} in {ms}ms"
        code, out = await _adb_run([*base, *argv], timeout=25)
        if code != 0:
            return ToolOutcome.failure(f"input failed: {_truncate(out, 300)}")
        return ToolOutcome.success(described, action=action)

    if action == "text":
        text = str(args.get("text") or "")
        if not text:
            return ToolOutcome.failure("text is empty")
        safe = text.replace(" ", "%s")
        code, out = await _adb_run([*base, "shell", "input", "text", safe], timeout=30)
        if code != 0:
            return ToolOutcome.failure(f"text failed: {_truncate(out, 300)}")
        return ToolOutcome.success(f"typed {len(text)} characters", action=action, chars=len(text))

    shortcuts = {
        "back": ["shell", "input", "keyevent", "KEYCODE_BACK"],
        "home": ["shell", "input", "keyevent", "KEYCODE_HOME"],
        "wake": ["shell", "input", "keyevent", "KEYCODE_WAKEUP"],
        "lock": ["shell", "input", "keyevent", "KEYCODE_SLEEP"],
    }
    if action in shortcuts:
        code, out = await _adb_run([*base, *shortcuts[action]], timeout=20)
        if code != 0:
            return ToolOutcome.failure(f"{action} failed: {_truncate(out, 300)}")
        return ToolOutcome.success(f"sent {action}", action=action)

    if action == "key":
        key = str(args.get("key") or "").strip()
        if not key:
            return ToolOutcome.failure("key needs a KEYCODE name or number")
        code, out = await _adb_run([*base, "shell", "input", "keyevent", key], timeout=20)
        if code != 0:
            return ToolOutcome.failure(f"key failed: {_truncate(out, 300)}")
        return ToolOutcome.success(f"pressed {key}", action=action, key=key)

    return ToolOutcome.failure(f"unknown action {action!r}")


@tool(
    "phone.shell",
    "Run one shell command on the device (no root): pm, am, dumpsys, uiautomator or a binary on the device.",
    {
        "type": "object",
        "properties": {
            "command": {"type": "string"},
            "device": {"type": "string", "_required": False},
            "timeout": {"type": "number", "_required": False},
        },
        "required": ["command"],
    },
    side_effects="destructive",
    idempotent=False,
    permissions=("shell.exec",),
    domains=DOMAINS,
    max_runtime_s=120.0,
)
async def phone_shell(args: dict, ctx: ToolContext) -> ToolOutcome:
    if _adb() is None:
        return ToolOutcome.failure(f"adb is not installed; {INSTALL}")
    command = str(args.get("command") or "").strip()
    if not command:
        return ToolOutcome.failure("command is empty")
    timeout = guard.arg_float(args, "timeout", 30.0, lo=2.0, hi=120.0)
    code, out = await _adb_run([*_target(args), "shell", command], timeout=timeout)
    body = _truncate(out.strip(), 8_000)
    if code != 0:
        return ToolOutcome.failure(
            f"exit {code}: {body or '(no output)'}", command=command, exit_code=code
        )
    return ToolOutcome.success(body or "(no output)", command=command, exit_code=code)


@tool(
    "phone.ui",
    "Dump the on-screen view hierarchy, so a tap can be aimed at a real element.",
    {
        "type": "object",
        "properties": {
            "device": {"type": "string", "_required": False},
            "limit": {"type": "integer", "_required": False},
        },
    },
    side_effects="external",
    permissions=("shell.exec",),
    domains=DOMAINS,
    max_runtime_s=90.0,
)
async def phone_ui(args: dict, ctx: ToolContext) -> ToolOutcome:
    if _adb() is None:
        return ToolOutcome.failure(f"adb is not installed; {INSTALL}")
    base = _target(args)
    remote = "/sdcard/ultra-ui.xml"
    code, out = await _adb_run([*base, "shell", "uiautomator", "dump", remote], timeout=45)
    if code != 0:
        return ToolOutcome.failure(
            "uiautomator dump failed: " + _truncate(out, 300)
        )
    code, out = await _adb_run([*base, "shell", "cat", remote], timeout=30)
    if code != 0:
        return ToolOutcome.failure(f"cannot read {remote}: {_truncate(out, 300)}")
    nodes = _elements(out)
    limit = guard.arg_int(args, "limit", 40, lo=1, hi=200)
    shown = nodes[:limit]
    text = "\n".join(
        f"{n['text'] or n['desc'] or '(unnamed)'} @ {n['bounds']}"
        f"{' clickable' if n['clickable'] else ''}"
        for n in shown
    ) or "(no labelled elements)"
    return ToolOutcome.success(
        f"{len(nodes)} elements, {len(shown)} shown\n{text}",
        elements=shown,
        count=len(nodes),
    )


def _elements(xml: str) -> list[dict]:
    import re

    rows: list[dict] = []
    for match in re.finditer(r"<node\b[^>]*>", xml):
        tag = match.group(0)

        def attr(name: str) -> str:
            found = re.search(rf'{name}="([^"]*)"', tag)
            return found.group(1) if found else ""

        bounds = attr("bounds")
        label = attr("text") or attr("content-desc")
        clickable = attr("clickable") == "true"
        if not label and not clickable:
            continue
        rows.append(
            {
                "text": attr("text"),
                "desc": attr("content-desc"),
                "class": attr("class"),
                "clickable": clickable,
                "bounds": bounds,
                "center": _centre(bounds),
            }
        )
    return rows


def _centre(bounds: str) -> str:
    import re

    found = re.match(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]", bounds or "")
    if not found:
        return ""
    x1, y1, x2, y2 = (int(v) for v in found.groups())
    return f"{(x1 + x2) // 2},{(y1 + y2) // 2}"


@tool(
    "phone.pull",
    "Copy a file out of the device into the workspace.",
    {
        "type": "object",
        "properties": {
            "source": {"type": "string", "description": "absolute device path"},
            "dest": {"type": "string", "_required": False},
            "device": {"type": "string", "_required": False},
        },
        "required": ["source"],
    },
    side_effects="external",
    permissions=("shell.exec", "fs.write"),
    domains=DOMAINS,
    max_runtime_s=300.0,
)
async def phone_pull(args: dict, ctx: ToolContext) -> ToolOutcome:
    if _adb() is None:
        return ToolOutcome.failure(f"adb is not installed; {INSTALL}")
    source = str(args.get("source") or "").strip()
    if not source.startswith("/"):
        return ToolOutcome.failure("source must be an absolute device path")
    default = f".ultra/{AREA}/{Path(source).name or 'file'}"
    target = runtime.inside(ctx, str(args.get("dest") or default))
    if target is None:
        return ToolOutcome.failure("dest must stay inside the workspace")
    target.parent.mkdir(parents=True, exist_ok=True)
    code, out = await _adb_run(
        [*_target(args), "pull", source, str(target)], timeout=280
    )
    if code != 0 or not target.is_file():
        return ToolOutcome.failure(f"pull failed: {_truncate(out, 400)}")
    rel = str(target.relative_to(ctx.workspace.resolve()))
    return ToolOutcome.success(
        f"pulled {source} to {rel} ({target.stat().st_size} bytes)",
        path=rel,
        artifact=rel,
        bytes=target.stat().st_size,
    )


@tool(
    "phone.push",
    "Copy a file into the device (workspace path -> device path).",
    {
        "type": "object",
        "properties": {
            "source": {"type": "string"},
            "dest": {"type": "string"},
            "device": {"type": "string", "_required": False},
        },
        "required": ["source", "dest"],
    },
    side_effects="destructive",
    idempotent=False,
    permissions=("shell.exec", "fs.read"),
    domains=DOMAINS,
    max_runtime_s=300.0,
)
async def phone_push(args: dict, ctx: ToolContext) -> ToolOutcome:
    if _adb() is None:
        return ToolOutcome.failure(f"adb is not installed; {INSTALL}")
    source = runtime.inside(ctx, str(args.get("source") or ""))
    if source is None or not source.is_file():
        return ToolOutcome.failure("source must be a file inside the workspace")
    dest = str(args.get("dest") or "").strip()
    if not dest.startswith("/"):
        return ToolOutcome.failure("dest must be an absolute device path")
    code, out = await _adb_run(
        [*_target(args), "push", str(source), dest], timeout=280
    )
    if code != 0:
        return ToolOutcome.failure(f"push failed: {_truncate(out, 400)}")
    return ToolOutcome.success(
        f"pushed {source.name} to {dest} ({source.stat().st_size} bytes)",
        source=str(source),
        dest=dest,
        bytes=source.stat().st_size,
    )
