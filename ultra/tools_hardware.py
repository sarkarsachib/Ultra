"""Device-bus access: serial, I2C, SPI, PWM, watchdog, IIO, USB and block devices.

Enumerating is pure /sys reading. Talking to a UART uses termios, a full-duplex
SPI transfer uses the spidev ioctls, and PWM channels are driven through sysfs,
all from the standard library, so a real sensor, motor driver or microcontroller
can be operated with no dependencies at all. Every write is declared destructive,
which routes it through TrustGate.
"""

from __future__ import annotations

import asyncio

import os
import struct
import time
from pathlib import Path

try:
    import ctypes
except ImportError:  # non-CPython host: SPI transfers degrade to a clean failure
    ctypes = None  # type: ignore[assignment]

try:
    import fcntl
except ImportError:  # non-POSIX host: ioctl-driven buses degrade to a clean failure
    fcntl = None  # type: ignore[assignment]

try:
    import termios
except ImportError:  # non-POSIX host: UART control degrades to a clean failure
    termios = None  # type: ignore[assignment]

from ultra import guard
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _truncate

OBJ = {"type": "object", "properties": {}}
RATES = {1200, 2400, 4800, 9600, 19200, 38400, 57600, 115200, 230400, 460800, 921600}


def _text(path: object) -> str:
    try:
        return Path(str(path)).read_text(errors="replace").strip()
    except OSError:
        return ""


def _entries(root: str) -> list[Path]:
    base = Path(root)
    return sorted(base.iterdir()) if base.is_dir() else []


def _bus(arg: object) -> str:
    return str(arg or "").strip()


def _safe_device(raw: object) -> Path | None:
    """Only /dev/tty* and /dev/serial/* are allowed as UART targets."""
    name = str(raw or "").strip()
    if not name:
        return None
    path = Path(name)
    if not path.is_absolute():
        path = Path("/dev") / name
    try:
        real = path.resolve()
    except OSError:
        return None
    allowed = str(real).startswith("/dev/tty") or str(real).startswith("/dev/serial/")
    return real if allowed and real.exists() else None


@tool("hw.serial", "List UART serial ports with driver, type and whether a device is attached.", OBJ)
async def hw_serial(args: dict, ctx: ToolContext) -> ToolOutcome:
    ports = []
    for node in _entries("/sys/class/tty"):
        name = node.name
        if not (name.startswith("ttyUSB") or name.startswith("ttyACM") or name.startswith("ttyS")):
            continue
        driver = ""
        link = node / "device" / "driver"
        if link.exists():
            driver = link.resolve().name
        ports.append({
            "device": f"/dev/{name}",
            "driver": driver,
            "type": _text(node / "type") or "unknown",
            "present": Path(f"/dev/{name}").exists(),
        })
    ports = [p for p in ports if p["present"]]
    if not ports:
        return ToolOutcome.failure("no serial ports exposed by this host")
    return ToolOutcome.success(f"{len(ports)} serial ports", count=len(ports), ports=ports)


@tool("hw.serial_read", "Read bytes from a UART with a fixed baud rate and a bounded timeout.",
      {"type": "object", "properties": {
          "device": {"type": "string"}, "baud": {"type": "integer"},
          "bytes": {"type": "integer"}, "timeout": {"type": "number"}},
       "required": ["device"]},
      permissions=("shell.exec",))
async def hw_serial_read(args: dict, ctx: ToolContext) -> ToolOutcome:
    device = _safe_device(args.get("device"))
    if device is None:
        return ToolOutcome.failure("device must be an existing /dev/tty* or /dev/serial/* path")
    if termios is None:
        return ToolOutcome.failure("serial control needs POSIX termios; this host has no UART layer")
    baud = guard.arg_int(args, "baud", 9600, lo=1)
    if baud not in RATES:
        return ToolOutcome.failure(f"baud must be one of {sorted(RATES)}")
    want = guard.arg_int(args, "bytes", 64, lo=1, hi=65536)
    delay = guard.arg_float(args, "timeout", 1.0, lo=0.1, hi=10.0)
    def read() -> bytes:
        fd = os.open(str(device), os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            attrs = termios.tcgetattr(fd)
            speed = getattr(termios, f"B{baud}", termios.B9600)
            attrs[4] = attrs[5] = speed
            termios.tcsetattr(fd, termios.TCSANOW, attrs)
            termios.tcflush(fd, termios.TCIFLUSH)
            import select
            ready, _, _ = select.select([fd], [], [], delay)
            return os.read(fd, want) if ready else b""
        finally:
            os.close(fd)

    try:
        chunk = await asyncio.to_thread(read)
    except OSError as exc:
        return ToolOutcome.failure(f"read from {device} failed: {exc}")
    if not chunk:
        return ToolOutcome.success(f"no data on {device} within {delay}s", device=str(device),
                                   bytes=0, data="", baud=baud)
    text = chunk.decode("utf-8", "replace")
    return ToolOutcome.success(f"{len(chunk)} bytes from {device}", device=str(device), baud=baud,
                               bytes=len(chunk), hex=chunk.hex(), data=_truncate(text, 4000))


@tool("hw.serial_write", "Write bytes to a UART (destructive: this drives real hardware).",
      {"type": "object", "properties": {
          "device": {"type": "string"}, "baud": {"type": "integer"},
          "data": {"type": "string"}, "hex": {"type": "string"}},
       "required": ["device"]},
      side_effects="destructive", idempotent=False, permissions=("shell.exec",))
async def hw_serial_write(args: dict, ctx: ToolContext) -> ToolOutcome:
    device = _safe_device(args.get("device"))
    if device is None:
        return ToolOutcome.failure("device must be an existing /dev/tty* or /dev/serial/* path")
    if termios is None:
        return ToolOutcome.failure("serial control needs POSIX termios; this host has no UART layer")
    baud = guard.arg_int(args, "baud", 9600, lo=1)
    raw_hex = _bus(args.get("hex"))
    try:
        payload = bytes.fromhex(raw_hex) if raw_hex else str(args.get("data") or "").encode("utf-8")
    except ValueError as exc:
        return ToolOutcome.failure(f"bad hex payload: {exc}")
    if not payload:
        return ToolOutcome.failure("nothing to write: give data or hex")
    def write() -> int:
        fd = os.open(str(device), os.O_WRONLY | os.O_NOCTTY)
        try:
            attrs = termios.tcgetattr(fd)
            speed = getattr(termios, f"B{baud}", termios.B9600)
            attrs[4] = attrs[5] = speed
            termios.tcsetattr(fd, termios.TCSANOW, attrs)
            return os.write(fd, payload)
        finally:
            os.close(fd)

    try:
        written = await asyncio.to_thread(write)
    except OSError as exc:
        return ToolOutcome.failure(f"write to {device} failed: {exc}")
    return ToolOutcome.success(f"wrote {written} bytes to {device}", device=str(device),
                               baud=baud, bytes=written, hex=payload.hex())


@tool("hw.i2c", "Enumerate I2C buses and attached device addresses.",
      {"type": "object", "properties": {"bus": {"type": "integer"}}})
async def hw_i2c(args: dict, ctx: ToolContext) -> ToolOutcome:
    buses = []
    for node in _entries("/sys/bus/i2c/devices"):
        name = node.name
        if "-" not in name:
            continue
        bus, _, addr = name.partition("-")
        if args.get("bus") is not None and str(args.get("bus")) != bus:
            continue
        buses.append({"bus": int(bus) if bus.isdigit() else bus, "address": f"0x{addr}",
                      "name": _text(node / "name") or "unknown"})
    if not buses:
        return ToolOutcome.failure("no I2C devices found under /sys/bus/i2c/devices")
    groups = {}
    for item in buses:
        groups.setdefault(item["bus"], []).append(item)
    return ToolOutcome.success(f"{len(buses)} I2C devices on {len(groups)} buses",
                               count=len(buses), devices=buses[:200], buses=sorted(groups))


@tool("hw.usb", "Detailed USB device tree with vendor, product, bus and speed.", OBJ)
async def hw_usb(args: dict, ctx: ToolContext) -> ToolOutcome:
    devices = []
    for node in _entries("/sys/bus/usb/devices"):
        vendor = _text(node / "idVendor")
        product = _text(node / "idProduct")
        if not (vendor and product):
            continue
        devices.append({
            "id": f"{vendor}:{product}",
            "vendor": _text(node / "manufacturer") or vendor,
            "product": _text(node / "product") or "unknown",
            "serial": _text(node / "serial"),
            "bus": _text(node / "busnum"),
            "speed_mbps": _text(node / "speed"),
        })
    if not devices:
        return ToolOutcome.failure("no USB devices visible in this container or host")
    return ToolOutcome.success(f"{len(devices)} USB devices", count=len(devices), devices=devices)


@tool("hw.block", "Block devices with size, model, rotational flag and mounted state.", OBJ)
async def hw_block(args: dict, ctx: ToolContext) -> ToolOutcome:
    mounted = set()
    for line in _text("/proc/mounts").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith("/dev/"):
            mounted.add(Path(parts[0]).name)
    disks = []
    for node in _entries("/sys/block"):
        sectors = _text(node / "size")
        try:
            gb = round(int(sectors) * 512 / 2**30, 1)
        except ValueError:
            gb = 0.0
        disks.append({
            "name": node.name,
            "size_gb": gb,
            "model": _text(node / "device" / "model") or "",
            "rotational": _text(node / "queue" / "rotational") == "1",
            "mounted": any(m == node.name or m.startswith(node.name) for m in mounted),
        })
    if not disks:
        return ToolOutcome.failure("no block devices exposed by this host")
    disks.sort(key=lambda d: d["size_gb"], reverse=True)
    total = sum(d["size_gb"] for d in disks)
    return ToolOutcome.success(f"{len(disks)} block devices, {total} GB total",
                               count=len(disks), total_gb=total, devices=disks)


def _int(path: object, fallback: int | None = None) -> int | None:
    try:
        return int(_text(path))
    except (TypeError, ValueError):
        return fallback


def _write(path: object, value: object) -> None:
    """Single sysfs write; the caller has already resolved an absolute path."""
    with open(str(path), "w") as handle:
        handle.write(str(value))


def _ioc(direction: int, kind: int, number: int, size: int) -> int:
    return (direction << 30) | (size << 16) | (kind << 8) | number


SPI_WR_MODE = _ioc(1, 0x6B, 1, 1)  # SPI_IOC_WR_MODE
SPI_TRANSFER = 32                   # sizeof(struct spi_ioc_transfer)
SPI_IOCTL = _ioc(1, 0x6B, 0, SPI_TRANSFER)  # SPI_IOC_MESSAGE(1)


def _spi_device(raw: object) -> Path | None:
    """Only /dev/spidev<bus>.<cs> nodes are allowed as SPI targets."""
    name = str(raw or "").strip()
    if not name:
        return None
    path = Path(name)
    if not path.is_absolute():
        path = Path("/dev") / name
    try:
        real = path.resolve()
    except OSError:
        return None
    if not str(real).startswith("/dev/spidev") or not real.exists():
        return None
    return real


def _transfer(device: str, payload: bytes, speed_hz: int, mode: int) -> bytes:
    """One full-duplex SPI message built by hand, no extension modules."""
    if fcntl is None or ctypes is None:
        raise OSError("no spidev ioctl layer on this host")
    fd = os.open(device, os.O_RDWR)
    try:
        fcntl.ioctl(fd, SPI_WR_MODE, struct.pack("<B", mode))
        tx = ctypes.create_string_buffer(payload, len(payload))
        rx = ctypes.create_string_buffer(len(payload))
        msg = struct.pack(
            "<QQIIHBBBBBB", ctypes.addressof(tx), ctypes.addressof(rx),
            len(payload), speed_hz, 0, 8, 0, 0, 0, 0, 0,
        )
        fcntl.ioctl(fd, SPI_IOCTL, bytearray(msg))
        return rx.raw
    finally:
        os.close(fd)


@tool("hw.spi", "Enumerate SPI buses and chip-select nodes from sysfs.", OBJ)
async def hw_spi(args: dict, ctx: ToolContext) -> ToolOutcome:
    nodes = []
    for node in _entries("/sys/class/spidev"):
        name = node.name
        if not name.startswith("spidev"):
            continue
        parts = name[len("spidev"):].split(".")
        device = f"/dev/{name}"
        nodes.append({
            "device": device,
            "bus": parts[0] or "0",
            "chip_select": parts[1] if len(parts) > 1 else "0",
            "modalias": _text(node / "device" / "modalias") or _text(node / "modalias"),
            "max_speed_hz": _int(node / "device" / "of_node" / "spi-max-frequency"),
            "present": Path(device).exists(),
        })
    if not nodes:
        for node in _entries("/sys/bus/spi/devices"):
            if not node.name.startswith("spi"):
                continue
            parts = node.name[len("spi"):].split(".")
            nodes.append({
                "device": "",
                "bus": parts[0] or "0",
                "chip_select": parts[1] if len(parts) > 1 else "0",
                "modalias": _text(node / "modalias"),
                "max_speed_hz": None,
                "present": False,
            })
    if not nodes:
        return ToolOutcome.failure("no SPI buses found under /sys/class/spidev")
    ready = [node for node in nodes if node["present"]]
    return ToolOutcome.success(f"{len(nodes)} SPI nodes, {len(ready)} with a /dev entry",
                               count=len(nodes), ready=len(ready), devices=nodes[:200])


@tool("hw.spi_xfer", "Full-duplex SPI transfer on /dev/spidev* (destructive: drives hardware).",
      {"type": "object", "properties": {
          "device": {"type": "string"}, "hex": {"type": "string"},
          "speed_hz": {"type": "integer"}, "mode": {"type": "integer"}},
       "required": ["device", "hex"]},
      side_effects="destructive", idempotent=False, permissions=("shell.exec",))
async def hw_spi_xfer(args: dict, ctx: ToolContext) -> ToolOutcome:
    device = _spi_device(args.get("device"))
    if device is None:
        return ToolOutcome.failure("device must be an existing /dev/spidev* node")
    if fcntl is None or ctypes is None:
        return ToolOutcome.failure("SPI transfers need POSIX fcntl and ctypes; this host has neither")
    try:
        payload = bytes.fromhex(_bus(args.get("hex")))
    except ValueError as exc:
        return ToolOutcome.failure(f"bad hex payload: {exc}")
    if not payload:
        return ToolOutcome.failure("nothing to send: give a non-empty hex payload")
    if len(payload) > 65536:
        return ToolOutcome.failure("hex payload must be at most 65536 bytes")
    speed = guard.arg_int(args, "speed_hz", 1000000, lo=1000, hi=100000000)
    mode = guard.arg_int(args, "mode", 0, lo=0, hi=3)
    try:
        received = _transfer(str(device), payload, speed, mode)
    except OSError as exc:
        return ToolOutcome.failure(
            f"SPI transfer on {device} failed: {_truncate(str(exc), 300)}")
    return ToolOutcome.success(
        f"{len(payload)} bytes exchanged with {device} at {speed} Hz mode {mode}",
        device=str(device), speed_hz=speed, mode=mode, sent=payload.hex(),
        received=received.hex(), bytes=len(payload))


def _chip(raw: object) -> Path | None:
    """Accept 0, pwmchip0, /sys/class/pwm/pwmchip0 and resolve the sysfs chip."""
    text = str(raw if raw is not None else "").strip().strip("/")
    if text.startswith("sys/class/pwm/"):
        text = text[len("sys/class/pwm/"):]
    if not text:
        return None
    if text.isdigit():
        text = f"pwmchip{text}"
    if not text.startswith("pwmchip"):
        return None
    path = Path("/sys/class/pwm") / text
    return path if path.is_dir() else None


@tool("hw.pwm", "Enumerate PWM chips, channel counts and already exported channels.", OBJ)
async def hw_pwm(args: dict, ctx: ToolContext) -> ToolOutcome:
    chips = []
    for chip in _entries("/sys/class/pwm"):
        if not chip.name.startswith("pwmchip"):
            continue
        exported = []
        for out in _entries(str(chip)):
            suffix = out.name[len("pwm"):] if out.name.startswith("pwm") else ""
            if not suffix.isdigit():
                continue
            exported.append({
                "channel": int(suffix),
                "period_ns": _int(out / "period"),
                "duty_ns": _int(out / "duty_cycle"),
                "enabled": _text(out / "enable") == "1",
            })
        chips.append({"chip": chip.name, "channels": _int(chip / "npwm") or 0,
                      "exported": sorted(exported, key=lambda r: r["channel"])})
    if not chips:
        return ToolOutcome.failure("no PWM chips found under /sys/class/pwm")
    return ToolOutcome.success(f"{len(chips)} PWM chips", count=len(chips), chips=chips)


@tool("hw.pwm_set", "Export and drive a PWM channel (destructive: this moves real hardware).",
      {"type": "object", "properties": {
          "chip": {"type": "integer"}, "channel": {"type": "integer"},
          "period_ns": {"type": "integer"}, "duty_ns": {"type": "integer"},
          "enable": {"type": "boolean"}},
       "required": ["chip", "channel", "period_ns", "duty_ns"]},
      side_effects="destructive", idempotent=False, permissions=("shell.exec",))
async def hw_pwm_set(args: dict, ctx: ToolContext) -> ToolOutcome:
    chip = _chip(args.get("chip"))
    if chip is None:
        return ToolOutcome.failure(f"no PWM chip {args.get('chip')} under /sys/class/pwm")
    channel = guard.arg_int(args, "channel", 0)
    period = guard.arg_int(args, "period_ns", 0)
    duty = guard.arg_int(args, "duty_ns", 0)
    if channel < 0 or period <= 0 or duty < 0 or duty > period:
        return ToolOutcome.failure(
            "need channel >= 0, period_ns > 0 and 0 <= duty_ns <= period_ns")
    out = chip / f"pwm{channel}"
    steps = []
    try:
        if not out.is_dir():
            _write(chip / "export", channel)
            steps.append(f"exported channel {channel}")
            for _ in range(20):
                if out.is_dir():
                    break
                await asyncio.sleep(0.05)
        if not out.is_dir():
            return ToolOutcome.failure(
                f"channel {channel} did not appear under {chip.name} after export")
        if _text(out / "enable") == "1":
            _write(out / "enable", 0)
            steps.append("disabled before reprogramming")
        _write(out / "period", period)
        _write(out / "duty_cycle", duty)
        steps.append(f"period {period} ns, duty {duty} ns")
        if args.get("enable") is not None:
            on = 1 if args.get("enable") else 0
            _write(out / "enable", on)
            steps.append("enabled" if on else "left disabled")
    except OSError as exc:
        return ToolOutcome.failure(f"cannot drive {chip.name} channel {channel}: {exc}")
    return ToolOutcome.success(
        f"{chip.name} channel {channel}: " + ", ".join(steps),
        chip=chip.name, channel=channel, period_ns=period, duty_ns=duty,
        enabled=_text(out / "enable") == "1", steps=steps)


@tool("hw.watchdog", "Watchdog timers with driver identity, timeout and boot status.", OBJ)
async def hw_watchdog(args: dict, ctx: ToolContext) -> ToolOutcome:
    timers = []
    for node in _entries("/sys/class/watchdog"):
        if not node.name.startswith("watchdog"):
            continue
        timers.append({
            "device": f"/dev/{node.name}",
            "identity": _text(node / "identity") or "unknown",
            "state": _text(node / "state"),
            "status": _text(node / "status"),
            "timeout_s": _int(node / "timeout"),
            "nowayout": _text(node / "nowayout") == "1",
            "bootstatus": _int(node / "bootstatus"),
            "present": Path(f"/dev/{node.name}").exists(),
        })
    if not timers:
        return ToolOutcome.failure("no watchdog timers registered on this host")
    return ToolOutcome.success(f"{len(timers)} watchdog timers",
                               count=len(timers), timers=timers)


IIO_KINDS = ("raw", "input", "scale", "offset")


@tool("hw.iio", "Industrial I/O sensors with their raw value and scale channels.", OBJ)
async def hw_iio(args: dict, ctx: ToolContext) -> ToolOutcome:
    devices = []
    for node in _entries("/sys/bus/iio/devices"):
        if not node.name.startswith("iio:device"):
            continue
        channels: dict[str, dict[str, str]] = {}
        for item in _entries(str(node)):
            if not item.is_file() or item.name.startswith(("name", "uevent", "dev", "buffer")):
                continue
            if not item.name.endswith(IIO_KINDS):
                continue
            channel, _, kind = item.name.rpartition("_")
            channels.setdefault(channel, {})[kind] = _text(item)
        devices.append({"device": node.name, "name": _text(node / "name") or "unknown",
                        "channels": channels})
    if not devices:
        return ToolOutcome.failure("no IIO devices found under /sys/bus/iio/devices")
    return ToolOutcome.success(f"{len(devices)} IIO devices",
                               count=len(devices), devices=devices)
