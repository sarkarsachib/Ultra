"""V4L2 capture plus a dependency-free frame renderer for vision.

Devices come from /sys/class/video4linux and are driven through the V4L2 read
interface with nothing but fcntl, struct and zlib from the standard library.
Frames in YUYV, UYVY, GREY, RGB3 or BGR3 are converted to RGB and encoded as
real PNG, so the vision tools (dHash, metadata, thumbnails) consume camera
output without any imaging package installed. A host with no camera says so.
"""

from __future__ import annotations

import asyncio

import os
import struct
import time
import zlib
from pathlib import Path

try:
    import fcntl
except ImportError:  # non-POSIX host: capture degrades to a clean failure
    fcntl = None  # type: ignore[assignment]

from ultra import guard
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _contained, _truncate

OBJ = {"type": "object", "properties": {}}
CAPTURE = 1
VIDIOC_G_FMT = 0xC0D05604
VIDIOC_S_FMT = 0xC0D05605
PIXELS = {
    "YUYV": (0x56595559, 2),
    "UYVY": (0x59565955, 2),
    "GREY": (0x59455247, 1),
    "RGB3": (0x33424752, 3),
    "BGR3": (0x33475242, 3),
}
CODES = {code: (name, step) for name, (code, step) in PIXELS.items()}
MAX_SIDE = 4096
MAX_FRAMES = 8


def _text(path: object) -> str:
    try:
        return Path(str(path)).read_text(errors="replace").strip()
    except OSError:
        return ""


def _chunk(tag: bytes, data: bytes) -> bytes:
    return (struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))


def _png(width: int, height: int, rows: list[bytes]) -> bytes:
    raw = b"".join(b"\x00" + row for row in rows)
    head = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", head)
            + _chunk(b"IDAT", zlib.compress(raw, 6)) + _chunk(b"IEND", b""))


def _clamp(value: int) -> int:
    return 0 if value < 0 else 255 if value > 255 else value


def _yuv(luma: int, u: int, v: int) -> bytes:
    c, d, e = luma - 16, u - 128, v - 128
    return bytes((_clamp((298 * c + 409 * e + 128) >> 8),
                  _clamp((298 * c - 100 * d - 208 * e + 128) >> 8),
                  _clamp((298 * c + 516 * d + 128) >> 8)))


def _rows_yuyv(data: bytes, width: int, height: int) -> list[bytes]:
    span = width * 2
    rows = []
    for y in range(height):
        line = data[y * span:(y + 1) * span]
        out = bytearray()
        for at in range(0, len(line) - 3, 4):
            luma0, u, luma1, v = line[at:at + 4]
            out += _yuv(luma0, u, v) + _yuv(luma1, u, v)
        rows.append(bytes(out[:width * 3]).ljust(width * 3, b"\x00"))
    return rows


def _rows_uyvy(data: bytes, width: int, height: int) -> list[bytes]:
    span = width * 2
    rows = []
    for y in range(height):
        line = data[y * span:(y + 1) * span]
        out = bytearray()
        for at in range(0, len(line) - 3, 4):
            u, luma0, v, luma1 = line[at:at + 4]
            out += _yuv(luma0, u, v) + _yuv(luma1, u, v)
        rows.append(bytes(out[:width * 3]).ljust(width * 3, b"\x00"))
    return rows


def _rows_grey(data: bytes, width: int, height: int) -> list[bytes]:
    rows = []
    for y in range(height):
        line = data[y * width:(y + 1) * width].ljust(width, b"\x00")
        out = bytearray()
        for value in line:
            out += bytes((value, value, value))
        rows.append(bytes(out))
    return rows


def _rows_planar(data: bytes, width: int, height: int, order: tuple[int, int, int]) -> list[bytes]:
    span = width * 3
    rows = []
    for y in range(height):
        line = data[y * span:(y + 1) * span].ljust(span, b"\x00")
        out = bytearray()
        for at in range(0, span, 3):
            pixel = line[at:at + 3]
            out += bytes((pixel[order[0]], pixel[order[1]], pixel[order[2]]))
        rows.append(bytes(out))
    return rows


def _rows(name: str, data: bytes, width: int, height: int) -> list[bytes]:
    if name == "YUYV":
        return _rows_yuyv(data, width, height)
    if name == "UYVY":
        return _rows_uyvy(data, width, height)
    if name == "GREY":
        return _rows_grey(data, width, height)
    if name == "RGB3":
        return _rows_planar(data, width, height, (0, 1, 2))
    return _rows_planar(data, width, height, (2, 1, 0))


def _nodes() -> list[dict]:
    root = Path("/sys/class/video4linux")
    if not root.is_dir():
        return []
    out = []
    for node in sorted(root.glob("video*")):
        device = Path("/dev") / node.name
        out.append({
            "device": str(device),
            "name": _text(node / "name") or "unknown",
            "index": _text(node / "index"),
            "present": device.exists(),
        })
    return out


def _format(width: int, height: int, code: int) -> bytearray:
    body = struct.pack("<I", CAPTURE) + struct.pack(
        "<IIIIIIII", width, height, code, 1, 0, 0, 8, 0)
    return bytearray(body + b"\x00" * (204 - len(body)))


def _configure(fd: int, width: int, height: int, code: int) -> tuple[int, int, int, int]:
    fcntl.ioctl(fd, VIDIOC_S_FMT, _format(width, height, code))
    got = bytearray(204)
    fcntl.ioctl(fd, VIDIOC_G_FMT, got)
    got_w, got_h, got_code, _field, _bpl, size = struct.unpack_from("<IIIIII", got, 4)
    return got_w, got_h, got_code, size


def _read_frame(fd: int, size: int, timeout: float) -> bytes:
    buf = bytearray()
    deadline = time.time() + timeout
    while len(buf) < size and time.time() <= deadline:
        chunk = os.read(fd, size - len(buf))
        if not chunk:
            time.sleep(0.01)
            continue
        buf += chunk
    return bytes(buf)


def _capture(device: str, width: int, height: int, timeout: float) -> dict:
    """Open a V4L2 node, negotiate YUYV, read one frame, return RGB rows."""
    fd = os.open(device, os.O_RDWR | os.O_NONBLOCK)
    try:
        got_w, got_h, code, size = _configure(fd, width, height, PIXELS["YUYV"][0])
        if code not in CODES:
            raise OSError(f"unsupported pixel format 0x{code:08x} from {device}")
        name, step = CODES[code]
        size = size or got_w * got_h * step
        data = _read_frame(fd, size, timeout)
    finally:
        os.close(fd)
    if len(data) < got_w * got_h * step:
        raise OSError(f"short frame from {device}: {len(data)} of {got_w * got_h * step} bytes")
    rows = _rows(name, data, got_w, got_h)
    return {"rows": rows, "width": got_w, "height": got_h, "format": name,
            "bytes": len(data)}


def _luma(rows: list[bytes]) -> float:
    total = count = 0
    for row in rows:
        for at in range(0, len(row) - 2, 3):
            total += (299 * row[at] + 587 * row[at + 1] + 114 * row[at + 2]) // 1000
            count += 1
    return round(total / count, 1) if count else 0.0


def _motion(before: list[bytes], after: list[bytes]) -> float:
    total = count = 0
    for row_a, row_b in zip(before, after):
        for at in range(0, len(row_a) - 2, 12):
            luma_a = (row_a[at] + row_a[at + 1] + row_a[at + 2]) // 3
            luma_b = (row_b[at] + row_b[at + 1] + row_b[at + 2]) // 3
            total += abs(luma_a - luma_b)
            count += 1
    return round(total / count, 1) if count else 0.0


def _strip(frames: list[list[bytes]], width: int) -> list[bytes]:
    rows = []
    for index in range(len(frames[0])):
        rows.append(b"".join(frame[index] for frame in frames))
    return rows


def _target(ctx: ToolContext, raw: object, suffix: str) -> tuple[Path | None, ToolOutcome | None]:
    text = str(raw or "").strip()
    if not text:
        text = f".ultra/cam/frame-{int(time.time() * 1000)}{suffix}"
    path, bad = _contained(ctx, text)
    if bad:
        return None, bad
    path.parent.mkdir(parents=True, exist_ok=True)
    return path, None


def _side(raw: object) -> int:
    return max(16, min(int(raw or 320), MAX_SIDE))


@tool("cam.list", "List V4L2 video devices with name and index from sysfs.", OBJ)
async def cam_list(args: dict, ctx: ToolContext) -> ToolOutcome:
    nodes = _nodes()
    present = [node for node in nodes if node["present"]]
    if not present:
        return ToolOutcome.failure("no video capture devices on this host")
    return ToolOutcome.success(f"{len(present)} video devices", count=len(present),
                               devices=present)


@tool("cam.grab", "Capture one V4L2 frame and render it to a PNG for the vision tools.",
      {"type": "object", "properties": {
          "device": {"type": "string"}, "out": {"type": "string"},
          "width": {"type": "integer"}, "height": {"type": "integer"},
          "timeout": {"type": "number"}},
       "required": ["device"]},
      side_effects="workspace", idempotent=False, permissions=("fs.write",))
async def cam_grab(args: dict, ctx: ToolContext) -> ToolOutcome:
    device = str(args.get("device") or "").strip()
    if not device.startswith("/dev/video"):
        return ToolOutcome.failure("device must be a /dev/video* node")
    if not Path(device).exists():
        return ToolOutcome.failure(f"no such video device: {device}")
    if fcntl is None:
        return ToolOutcome.failure("capture needs POSIX fcntl; this host has no V4L2 layer")
    target, bad = _target(ctx, args.get("out"), ".png")
    if bad:
        return bad
    width, height = _side(args.get("width")), _side(args.get("height"))
    timeout = guard.arg_float(args, "timeout", 3.0, lo=0.2, hi=15.0)
    try:
        frame = await asyncio.to_thread(_capture, device, width, height, timeout)
    except OSError as exc:
        return ToolOutcome.failure(f"capture from {device} failed: {_truncate(str(exc), 300)}")
    await asyncio.to_thread(guard.atomic_write, target,
                            _png(frame["width"], frame["height"], frame["rows"]))
    rel = str(target.relative_to(ctx.workspace.resolve()))
    return ToolOutcome.success(
        f"{rel} {frame['width']}x{frame['height']} {frame['format']}",
        path=rel, width=frame["width"], height=frame["height"], format=frame["format"],
        bytes=frame["bytes"], luma=_luma(frame["rows"]), png_bytes=target.stat().st_size)


@tool("cam.watch", "Sample several live frames into one PNG strip and report motion.",
      {"type": "object", "properties": {
          "device": {"type": "string"}, "out": {"type": "string"},
          "frames": {"type": "integer"}, "interval": {"type": "number"},
          "width": {"type": "integer"}, "height": {"type": "integer"},
          "timeout": {"type": "number"}},
       "required": ["device"]},
      side_effects="workspace", idempotent=False, permissions=("fs.write",))
async def cam_watch(args: dict, ctx: ToolContext) -> ToolOutcome:
    device = str(args.get("device") or "").strip()
    if not device.startswith("/dev/video"):
        return ToolOutcome.failure("device must be a /dev/video* node")
    if not Path(device).exists():
        return ToolOutcome.failure(f"no such video device: {device}")
    if fcntl is None:
        return ToolOutcome.failure("capture needs POSIX fcntl; this host has no V4L2 layer")
    target, bad = _target(ctx, args.get("out"), ".png")
    if bad:
        return bad
    want = guard.arg_int(args, "frames", 4, lo=2, hi=MAX_FRAMES)
    gap = guard.arg_float(args, "interval", 0.2, lo=0.0, hi=2.0)
    width, height = _side(args.get("width")), _side(args.get("height"))
    timeout = guard.arg_float(args, "timeout", 3.0, lo=0.2, hi=15.0)
    shots = []
    try:
        for index in range(want):
            if index and gap:
                await asyncio.sleep(gap)
            shots.append(await asyncio.to_thread(_capture, device, width, height, timeout))
    except OSError as exc:
        if not shots:
            return ToolOutcome.failure(f"capture from {device} failed: {_truncate(str(exc), 300)}")
    if not shots:
        return ToolOutcome.failure(f"no frames read from {device}")
    rows = _strip([shot["rows"] for shot in shots], shots[0]["width"])
    await asyncio.to_thread(
        guard.atomic_write, target,
        _png(shots[0]["width"] * len(shots), shots[0]["height"], rows))
    rel = str(target.relative_to(ctx.workspace.resolve()))
    levels = [_luma(shot["rows"]) for shot in shots]
    motion = [_motion(shots[i - 1]["rows"], shots[i]["rows"]) for i in range(1, len(shots))]
    peak = max(motion) if motion else 0.0
    return ToolOutcome.success(
        f"{rel} {len(shots)} frames, peak motion {peak}",
        path=rel, frames=len(shots), width=shots[0]["width"] * len(shots),
        height=shots[0]["height"], format=shots[0]["format"],
        luma=levels, motion=motion, peak_motion=peak, png_bytes=target.stat().st_size)
