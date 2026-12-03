"""Host, hardware, software access and detached process supervision.

Reads /proc, /sys and sockets and shells out only when a real binary exists, so
the kernel stays dependency free. Anything that changes state outside the
workspace is declared external or destructive, which means TrustGate decides.
"""

from __future__ import annotations

import asyncio

import json
import os
import re
import shutil
import signal
import socket
import subprocess
import time
from pathlib import Path

from ultra import core, external, guard
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _truncate

STATE = ".ultra/headless"
OBJ = {"type": "object", "properties": {}}
SKIP_FS = {
    "proc", "sysfs", "tmpfs", "devtmpfs", "cgroup", "cgroup2", "overlay",
    "squashfs", "ramfs", "mqueue", "devpts", "tracefs", "debugfs",
    "securityfs", "pstore", "bpf", "autofs", "fusectl", "configfs",
    "hugetlbfs", "nsfs", "binfmt_misc", "efivarfs",
}
NOBODY = ToolOutcome.failure  # readability alias for early returns


def _read(path: object) -> str:
    try:
        return Path(str(path)).read_text(errors="replace")
    except OSError:
        return ""


async def _run(cmd: list[str], timeout: float = 15.0) -> tuple[int, str]:
    """Run one CLI through the shared runner: group kill, capped output."""
    done = await external.run(cmd, timeout=timeout)
    return done.code, done.display


def _inside(ctx: ToolContext, raw: str) -> Path | None:
    target = ctx.resolve(raw).resolve()
    root = ctx.workspace.resolve()
    return target if target == root or root in target.parents else None


def _folder(ctx: ToolContext) -> Path:
    path = ctx.workspace.resolve() / STATE
    path.mkdir(parents=True, exist_ok=True)
    return path


def _alive(pid: int) -> bool:
    return pid > 0 and Path(f"/proc/{pid}").exists()


def _rss_mb(pid: int) -> int:
    try:
        pages = int(Path(f"/proc/{pid}/statm").read_text().split()[1])
    except (OSError, IndexError, ValueError):
        return 0
    return pages * os.sysconf("SC_PAGE_SIZE") // 2**20


@tool("sys.info", "Host identity: kernel, distro, arch, cpu count, memory, uptime, python.", OBJ)
async def sys_info(args: dict, ctx: ToolContext) -> ToolOutcome:
    uname = os.uname()
    memory = 0
    for line in _read("/proc/meminfo").splitlines():
        if line.startswith("MemTotal:"):
            memory = int(line.split()[1]) // 1024
    distro = ""
    for line in _read("/etc/os-release").splitlines():
        if line.startswith("PRETTY_NAME="):
            distro = line.split("=", 1)[1].strip('"')
    uptime = float((_read("/proc/uptime").split() or ["0"])[0])
    data = {
        "host": socket.gethostname(),
        "system": f"{uname.sysname} {uname.release}",
        "arch": uname.machine,
        "distro": distro,
        "cpus": os.cpu_count() or 0,
        "memory_mb": memory,
        "uptime_s": round(uptime, 1),
        "pid": os.getpid(),
    }
    label = distro or data["system"]
    return ToolOutcome.success(f"{label} / {data['arch']}, {data['cpus']} cpus, {memory} MB", **data)


@tool("sys.disk", "Workspace and real mount disk usage, largest first.",
      {"type": "object", "properties": {"mounts": {"type": "boolean"}}})
async def sys_disk(args: dict, ctx: ToolContext) -> ToolOutcome:
    usage = shutil.disk_usage(ctx.workspace.resolve())
    rows = []
    for line in _read("/proc/mounts").splitlines():
        parts = line.split()
        if len(parts) < 3 or not parts[1].startswith("/") or parts[2] in SKIP_FS:
            continue
        try:
            spot = shutil.disk_usage(parts[1])
        except OSError:
            continue
        rows.append({
            "mount": parts[1], "fs": parts[2],
            "total_gb": round(spot.total / 2**30, 1),
            "free_gb": round(spot.free / 2**30, 1),
            "used_pct": round(100 * spot.used / spot.total) if spot.total else 0,
        })
    rows.sort(key=lambda row: row["total_gb"], reverse=True)
    free = round(usage.free / 2**30, 1)
    return ToolOutcome.success(
        f"{free} GB free in the workspace, {len(rows)} mounts",
        workspace_free_gb=free,
        workspace_total_gb=round(usage.total / 2**30, 1),
        mounts=rows[:12] if args.get("mounts", True) else [],
    )


@tool("sys.processes", "Processes by resident memory, with pid, state and command line.",
      {"type": "object", "properties": {"limit": {"type": "integer"}, "match": {"type": "string"}}})
async def sys_processes(args: dict, ctx: ToolContext) -> ToolOutcome:
    limit = guard.arg_int(args, "limit", 12, lo=1, hi=200)
    match = str(args.get("match") or "").lower()

    def scan() -> list[dict]:
        # Every /proc read is a syscall per process: keep the sweep in a thread
        # so a slow or huge process table never stalls the event loop.
        rows = []
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                stat = (entry / "stat").read_text(errors="replace")
            except OSError:
                continue
            try:
                cmd = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace").strip()
            except OSError:
                cmd = ""
            if match and match not in cmd.lower():
                continue
            rest = stat.rsplit(")", 1)[-1].split()
            rows.append({
                "pid": int(entry.name),
                "state": rest[0] if rest else "?",
                "rss_mb": _rss_mb(int(entry.name)),
                "cmd": cmd[:160] or f"[{stat.split('(')[-1].split(')')[0]}]",
            })
        rows.sort(key=lambda row: row["rss_mb"], reverse=True)
        return rows

    try:
        rows = (await asyncio.to_thread(scan))[:limit]
    except OSError as exc:
        return NOBODY(f"cannot read /proc: {exc}")
    return ToolOutcome.success(f"{len(rows)} processes", count=len(rows), processes=rows)


@tool("sys.services", "List services and state from systemd or OpenRC.",
      {"type": "object", "properties": {"match": {"type": "string"}, "limit": {"type": "integer"}}},
      permissions=("shell.exec",))
async def sys_services(args: dict, ctx: ToolContext) -> ToolOutcome:
    limit = guard.arg_int(args, "limit", 40, lo=1, hi=400)
    match = str(args.get("match") or "").lower()
    if shutil.which("systemctl"):
        code, out = await _run(["systemctl", "list-units", "--type=service", "--all",
                          "--no-pager", "--no-legend", "--plain"])
    elif shutil.which("rc-service"):
        code, out = await _run(["rc-service", "--list"], 10)
    else:
        return NOBODY("no service manager found (systemctl or rc-service)")
    rows = [ln.strip()[:200] for ln in out.splitlines()
            if ln.strip() and (not match or match in ln.lower())]
    note = "" if code == 0 else f" (exit {code})"
    return ToolOutcome.success(f"{len(rows)} services{note}", count=len(rows), services=rows[:limit])


SECRET_HINTS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL")
_VALUE_SECRET = re.compile(
    r"(?:^|[^A-Za-z0-9])(?:sk-[A-Za-z0-9_-]{12,}|gh[pousr]_[A-Za-z0-9]{20,}|"
    r"xox[abprs]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}|"
    r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.)"
)
_URL_USERINFO = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://[^/\s:@]+:[^/\s@]+@")


def _value_is_secret(value: str) -> bool:
    """Catch credentials whose variable name does not advertise them."""
    return bool(
        value
        and (
            _VALUE_SECRET.search(value)
            or _URL_USERINFO.match(value)
            or core.redact(value) != value
        )
    )


@tool("sys.env", "Environment variables with secrets masked, plus PATH entries that exist.",
      {"type": "object", "properties": {"match": {"type": "string"}}})
async def sys_env(args: dict, ctx: ToolContext) -> ToolOutcome:
    match = str(args.get("match") or "").lower()
    rows = {}
    masked = 0
    for key, value in sorted(os.environ.items()):
        if match and match not in key.lower():
            continue
        if any(hint in key.upper() for hint in SECRET_HINTS) or _value_is_secret(value):
            rows[key] = "***"
            masked += 1
        else:
            rows[key] = value[:300]
    tools = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p and Path(p).is_dir()]
    return ToolOutcome.success(
        f"{len(rows)} variables ({masked} masked), {len(tools)} PATH entries",
        variables=rows, path=tools,
    )


@tool("hw.list", "Enumerate hardware: cpu model, disks, usb ids, pci, thermal, power, gpio.", OBJ)
async def hw_list(args: dict, ctx: ToolContext) -> ToolOutcome:
    model = ""
    for line in _read("/proc/cpuinfo").splitlines():
        if line.lower().startswith("model name"):
            model = line.split(":", 1)[1].strip()
            break
    usb = []
    bus = Path("/sys/bus/usb/devices")
    for dev in sorted(bus.glob("*")) if bus.is_dir() else []:
        vendor = _read(dev / "idVendor").strip()
        product = _read(dev / "idProduct").strip()
        if vendor and product:
            name = _read(dev / "product").strip()
            usb.append(f"{vendor}:{product} {name}".strip())
    def names(pattern: str) -> list[str]:
        root = Path("/sys").joinpath(*pattern.split("/")[:-1])
        return sorted(p.name for p in root.glob(pattern.rsplit("/", 1)[-1])) if root.is_dir() else []
    thermal = [
        _read(zone / "type").strip() for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*"))
    ] if Path("/sys/class/thermal").is_dir() else []
    power = [f"{p.name}:{_read(p / 'capacity').strip() or '?'}%"
             for p in sorted(Path("/sys/class/power_supply").glob("*"))]
    pci = len(list(Path("/sys/bus/pci/devices").glob("*"))) if Path("/sys/bus/pci/devices").is_dir() else 0
    data = {
        "cpu": model or "unknown",
        "block_devices": names("block/*")[:20],
        "usb": usb[:20],
        "pci_devices": pci,
        "thermal_zones": thermal[:20],
        "power_supply": power[:10],
        "gpio_chips": names("class/gpio/gpiochip*")[:10],
    }
    return ToolOutcome.success(
        f"{model or 'unknown cpu'}, {len(data['block_devices'])} disks, "
        f"{len(usb)} usb, {pci} pci, {len(thermal)} thermal", **data)


@tool("hw.sensor", "Read thermal zone temperatures and power supply levels.", OBJ)
async def hw_sensor(args: dict, ctx: ToolContext) -> ToolOutcome:
    temps = {}
    for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*")) if Path("/sys/class/thermal").is_dir() else []:
        raw = _read(zone / "temp").strip()
        if raw.lstrip("-").isdigit():
            temps[_read(zone / "type").strip() or zone.name] = round(int(raw) / 1000, 1)
    power = {}
    for supply in sorted(Path("/sys/class/power_supply").glob("*")):
        for field in ("capacity", "status", "voltage_now"):
            value = _read(supply / field).strip()
            if value:
                power[f"{supply.name}.{field}"] = value
    if not temps and not power:
        return NOBODY("no thermal zones or power supplies exposed by this host")
    hot = max(temps.items(), key=lambda item: item[1]) if temps else ("none", 0)
    return ToolOutcome.success(
        f"hottest {hot[0]} at {hot[1]} C, {len(power)} power readings", temperatures=temps, power=power)


def _sysfs(path: Path, text: str) -> None:
    """Write a sysfs attribute directly.

    Atomic replace is impossible here: sysfs rejects rename(2), so the write has
    to go straight at the attribute the kernel exposes.
    """
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


@tool("hw.gpio", "Read or drive a Linux GPIO pin through /sys/class/gpio (needs privileges and real hardware).",
      {"type": "object", "properties": {
          "pin": {"type": "integer"}, "action": {"type": "string"}, "value": {"type": "integer"}},
       "required": ["pin", "action"]},
      side_effects="destructive", idempotent=False, permissions=("shell.exec",))
async def hw_gpio(args: dict, ctx: ToolContext) -> ToolOutcome:
    pin = guard.arg_int(args, "pin", -1)
    action = str(args.get("action") or "read").lower()
    base = Path("/sys/class/gpio")
    if pin < 0 or not base.is_dir():
        return NOBODY("no gpio class on this host (not Linux, or no gpiochip exposed)")
    node = base / f"gpio{pin}"
    try:
        if action in {"export", "write", "read"} and not node.exists():
            _sysfs(base / "export", str(pin))
            await asyncio.sleep(0.1)
        if action == "unexport":
            _sysfs(base / "unexport", str(pin))
            return ToolOutcome.success(f"unexported gpio{pin}", pin=pin, action=action)
        if action == "write":
            _sysfs(node / "direction", "out")
            bit = 1 if guard.arg_int(args, "value", 0) else 0
            _sysfs(node / "value", str(bit))
            return ToolOutcome.success(f"gpio{pin} set to {bit}", pin=pin, action=action, value=bit)
        value = (await asyncio.to_thread((node / "value").read_text)).strip()
        return ToolOutcome.success(f"gpio{pin} reads {value}", pin=pin, action="read",
                                   value=int(value or 0))
    except OSError as exc:
        return NOBODY(f"gpio{pin} {action} failed: {exc}")


@tool("net.ports", "Listening sockets with protocol and bind address, from /proc/net.",
      {"type": "object", "properties": {"all": {"type": "boolean"}}})
async def net_ports(args: dict, ctx: ToolContext) -> ToolOutcome:
    rows = []
    for path, proto in (("/proc/net/tcp", "tcp"), ("/proc/net/tcp6", "tcp6"), ("/proc/net/udp", "udp")):
        for line in _read(path).splitlines()[1:]:
            parts = line.split()
            if len(parts) < 4:
                continue
            if proto.startswith("tcp") and parts[3] != "0A" and not args.get("all"):
                continue
            addr, _, port = parts[1].partition(":")
            try:
                num = int(port, 16)
            except ValueError:
                continue
            ip = ".".join(str(int(addr[i:i + 2], 16)) for i in (6, 4, 2, 0)) if len(addr) == 8 else "::"
            rows.append({"proto": proto, "addr": ip, "port": num, "state": parts[3]})
    rows.sort(key=lambda row: row["port"])
    return ToolOutcome.success(f"{len(rows)} listening sockets", count=len(rows), sockets=rows[:200])


@tool("net.dns", "Resolve a hostname to addresses, with a reverse lookup for IP inputs.",
      {"type": "object", "properties": {"host": {"type": "string"}}, "required": ["host"]},
      side_effects="external", permissions=("net.out",))
async def net_dns(args: dict, ctx: ToolContext) -> ToolOutcome:
    host = str(args.get("host") or "").strip()
    if not host:
        return NOBODY("no host given")
    def resolve() -> tuple[list[str], list[str]]:
        infos = socket.getaddrinfo(host, None)
        found = sorted({info[4][0] for info in infos})
        try:
            reverse = [socket.gethostbyaddr(found[0])[0]] if found else []
        except OSError:
            reverse = []
        return found, reverse

    try:
        addrs, names = await asyncio.to_thread(resolve)
    except OSError as exc:
        return NOBODY(f"cannot resolve {host}: {exc}")
    return ToolOutcome.success(f"{host} -> {', '.join(addrs[:4])}", host=host,
                               addresses=addrs, names=names)


@tool("net.probe", "TCP connect probe with optional banner read and latency.",
      {"type": "object", "properties": {
          "host": {"type": "string"}, "port": {"type": "integer"},
          "banner": {"type": "boolean"}, "timeout": {"type": "number"}},
       "required": ["host", "port"]},
      side_effects="external", permissions=("net.out",))
async def net_probe(args: dict, ctx: ToolContext) -> ToolOutcome:
    host = str(args.get("host") or "127.0.0.1")
    try:
        port = guard.arg_int(args, "port", 0)
        timeout = guard.arg_float(args, "timeout", 3.0, lo=0.2, hi=15.0)
    except ValueError as exc:
        return NOBODY(str(exc))
    if not 1 <= port <= 65535:
        return NOBODY(f"invalid port {port}: TCP ports run 1..65535")
    banner_wanted = bool(args.get("banner"))

    def connect() -> tuple[float, str]:
        started = time.monotonic()
        with socket.create_connection((host, port), timeout=timeout) as sock:
            elapsed = round((time.monotonic() - started) * 1000)
            banner = ""
            if banner_wanted:
                sock.settimeout(1.0)
                try:
                    banner = sock.recv(256).decode("utf-8", "replace").strip()
                except OSError:
                    banner = ""
        return elapsed, banner

    try:
        # A refused port answers at once but a filtered one takes the full
        # timeout; in a thread that wait does not stall the other tools.
        elapsed, banner = await asyncio.to_thread(connect)
    except OSError as exc:
        return NOBODY(f"{host}:{port} unreachable: {exc}")
    return ToolOutcome.success(f"{host}:{port} open in {elapsed} ms", host=host, port=port,
                               latency_ms=elapsed, banner=banner)


KNOWN_CLI = ("git", "docker", "podman", "node", "npm", "bun", "python3", "pip3", "ffmpeg",
             "curl", "wget", "sqlite3", "chromium", "google-chrome", "playwright", "wrangler",
             "cargo", "rustc", "go", "java", "gcc", "make", "terraform", "kubectl", "ssh",
             "rsync", "jq", "tesseract")


@tool("apps.list", "Installed desktop applications and which CLI tools are on PATH.",
      {"type": "object", "properties": {"match": {"type": "string"}, "limit": {"type": "integer"}}})
async def apps_list(args: dict, ctx: ToolContext) -> ToolOutcome:
    limit = guard.arg_int(args, "limit", 40, lo=1, hi=500)
    match = str(args.get("match") or "").lower()
    apps = []
    for root in (Path("/usr/share/applications"), Path.home() / ".local/share/applications"):
        if not root.is_dir():
            continue
        for entry in sorted(root.glob("*.desktop")):
            name = exec_cmd = ""
            for line in _read(entry).splitlines():
                if line.startswith("Name=") and not name:
                    name = line.split("=", 1)[1].strip()
                elif line.startswith("Exec=") and not exec_cmd:
                    exec_cmd = line.split("=", 1)[1].strip()
            if name and (not match or match in name.lower()):
                apps.append({"name": name, "exec": exec_cmd[:120]})
    cli = [name for name in KNOWN_CLI if shutil.which(name)]
    return ToolOutcome.success(f"{len(apps)} desktop apps, {len(cli)} cli tools",
                               apps=apps[:limit], cli=cli)


@tool("pkg.query", "Installed package counts per manager, or inspect one package.",
      {"type": "object", "properties": {"name": {"type": "string"}}},
      permissions=("shell.exec",))
async def pkg_query(args: dict, ctx: ToolContext) -> ToolOutcome:
    name = str(args.get("name") or "").strip()
    checks = (
        ("dpkg", ["dpkg-query", "-W", "-f=${Package}\n"]),
        ("rpm", ["rpm", "-qa"]),
        ("pacman", ["pacman", "-Qq"]),
        ("apk", ["apk", "info"]),
        ("brew", ["brew", "list", "--formula"]),
        ("pip", ["pip3", "list", "--format=freeze"]),
        ("npm", ["npm", "ls", "-g", "--depth=0"]),
    )
    managers = {}
    for label, cmd in checks:
        if not shutil.which(cmd[0]):
            continue
        code, out = await _run(cmd, 20)
        if code == 0:
            managers[label] = len([ln for ln in out.splitlines() if ln.strip()])
    if not managers:
        return NOBODY("no known package manager found")
    detail = ""
    if name and shutil.which("dpkg-query"):
        code, out = await _run(["dpkg-query", "-s", name], 10)
        detail = _truncate(out, 1200) if code == 0 else ""
    summary = ", ".join(f"{key}:{count}" for key, count in managers.items())
    return ToolOutcome.success(f"managers {summary}" + (f"; {name} found" if detail else ""),
                               managers=managers, package=name, detail=detail)


@tool("headless.start", "Start a detached process that outlives this turn; returns id, pid and log path.",
      {"type": "object", "properties": {
          "command": {"type": "string"}, "name": {"type": "string"}, "cwd": {"type": "string"}},
       "required": ["command"]},
      side_effects="destructive", idempotent=False, permissions=("shell.exec",))
async def headless_start(args: dict, ctx: ToolContext) -> ToolOutcome:
    command = str(args.get("command") or "").strip()
    if not command:
        return NOBODY("no command given")
    cwd = _inside(ctx, str(args.get("cwd") or "."))
    if cwd is None:
        return NOBODY("cwd must stay inside the workspace")
    folder = _folder(ctx)
    ident = "h%d" % int(time.time() * 1000)
    log = folder / f"{ident}.log"
    handle = open(log, "ab")
    try:
        proc = subprocess.Popen(command, shell=True, cwd=str(cwd), stdin=subprocess.DEVNULL,
                                stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
                                env=guard.safe_env())
    except OSError as exc:
        handle.close()
        return NOBODY(f"cannot start: {exc}")
    handle.close()
    meta = {
        "id": ident, "name": str(args.get("name") or ident), "command": command,
        "pid": proc.pid, "pgid": os.getpgid(proc.pid), "cwd": str(cwd),
        "log": str(log.relative_to(ctx.workspace.resolve())), "started": time.time(),
    }
    guard.atomic_write_text(folder / f"{ident}.json", json.dumps(meta))
    await asyncio.sleep(0.15)
    state = "running" if _alive(proc.pid) else "exited"
    return ToolOutcome.success(f"{meta['name']} {state} pid {proc.pid}, log {meta['log']}", **meta, state=state)


def _meta(ctx: ToolContext, ident: str) -> tuple[dict | None, ToolOutcome | None]:
    path = _inside(ctx, f"{STATE}/{ident}.json")
    if path is None or not path.is_file():
        return None, NOBODY(f"unknown headless process {ident}")
    try:
        return json.loads(path.read_text()), None
    except ValueError as exc:
        return None, NOBODY(f"corrupt record for {ident}: {exc}")


@tool("headless.status", "Uptime, memory, liveness and log tail of a detached process.",
      {"type": "object", "properties": {"id": {"type": "string"}, "tail": {"type": "integer"}},
       "required": ["id"]})
async def headless_status(args: dict, ctx: ToolContext) -> ToolOutcome:
    meta, bad = _meta(ctx, str(args.get("id") or "").strip())
    if bad:
        return bad
    pid = int(meta.get("pid") or 0)
    alive = _alive(pid)
    tail = guard.arg_int(args, "tail", 8, lo=1, hi=200)
    log = _inside(ctx, str(meta.get("log") or ""))
    text = ""
    if log and log.is_file():
        text = "\n".join((await asyncio.to_thread(_read, log)).splitlines()[-tail:])
    uptime = round(time.time() - float(meta.get("started") or 0), 1)
    return ToolOutcome.success(
        f"{meta.get('name')} is {'running' if alive else 'gone'} ({uptime}s, {_rss_mb(pid)} MB)",
        **meta, alive=alive, uptime_s=uptime, rss_mb=_rss_mb(pid), log_tail=text)


@tool("headless.log", "Read a detached process log, optionally only bytes after an offset.",
      {"type": "object", "properties": {
          "id": {"type": "string"}, "lines": {"type": "integer"}, "offset": {"type": "integer"}},
       "required": ["id"]})
async def headless_log(args: dict, ctx: ToolContext) -> ToolOutcome:
    ident = str(args.get("id") or "").strip()
    meta, bad = _meta(ctx, ident)
    if bad:
        return bad
    log = _inside(ctx, str(meta.get("log") or ""))
    if log is None or not log.is_file():
        return NOBODY(f"no log yet for {ident}")
    raw = await asyncio.to_thread(log.read_bytes)
    offset = guard.arg_int(args, "offset", 0, lo=0, hi=len(raw))
    limit = guard.arg_int(args, "lines", 60, lo=1, hi=2000)
    chunk = "\n".join(raw[offset:].decode("utf-8", "replace").splitlines()[-limit:])
    return ToolOutcome.success(_truncate(chunk or "(no new output)", 12_000),
                               id=ident, bytes=len(raw), next_offset=len(raw))


@tool("headless.stop", "Stop a detached process group: SIGTERM, then SIGKILL if needed.",
      {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
      side_effects="destructive", idempotent=False, permissions=("shell.exec",))
async def headless_stop(args: dict, ctx: ToolContext) -> ToolOutcome:
    ident = str(args.get("id") or "").strip()
    meta, bad = _meta(ctx, ident)
    if bad:
        return bad
    pid = int(meta.get("pid") or 0)
    pgid = int(meta.get("pgid") or pid)
    if not _alive(pid):
        return ToolOutcome.success(f"{ident} already stopped", id=ident, stopped=True)
    signal_used = "term"
    try:
        os.killpg(pgid, signal.SIGTERM)
        for _ in range(20):
            if not _alive(pid):
                break
            await asyncio.sleep(0.1)
        if _alive(pid):
            os.killpg(pgid, signal.SIGKILL)
            signal_used = "kill"
            await asyncio.sleep(0.1)
    except OSError as exc:
        return NOBODY(f"cannot stop {ident}: {exc}")
    return ToolOutcome.success(f"{ident} stopped with SIG{signal_used.upper()}",
                               id=ident, stopped=True, signal=signal_used)


@tool("screen.capture", "Capture the display to a PNG in the workspace with whichever tool exists.",
      {"type": "object", "properties": {"path": {"type": "string"}}},
      side_effects="external", permissions=("shell.exec",))
async def screen_capture(args: dict, ctx: ToolContext) -> ToolOutcome:
    target = _inside(ctx, str(args.get("path") or f"{STATE}/screen.png"))
    if target is None:
        return NOBODY("path must stay inside the workspace")
    target.parent.mkdir(parents=True, exist_ok=True)
    attempts = (
        ("scrot", ["scrot", "-o", str(target)]),
        ("gnome-screenshot", ["gnome-screenshot", "-f", str(target)]),
        ("import", ["import", "-window", "root", str(target)]),
        ("screencapture", ["screencapture", "-x", str(target)]),
    )
    for name, cmd in attempts:
        if not shutil.which(name):
            continue
        code, out = await _run(cmd, 20)
        if code == 0 and target.is_file():
            rel = str(target.relative_to(ctx.workspace.resolve()))
            return ToolOutcome.success(f"captured {rel} with {name}", path=rel, tool=name,
                                       bytes=target.stat().st_size)
        return NOBODY(f"{name} failed (exit {code}): {_truncate(out, 400)}")
    reason = "no capture tool installed (scrot, gnome-screenshot, import, screencapture)"
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        reason += " and no DISPLAY or WAYLAND_DISPLAY, so this host is headless"
    return NOBODY(reason)
