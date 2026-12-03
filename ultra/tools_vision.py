"""Vision primitives with no third-party imports.

Dimensions and EXIF are parsed out of the container bytes themselves, PNG pixels
are inflated with zlib to build a real perceptual (dHash) fingerprint, and OCR
shells out to tesseract when the binary exists. Anything this host cannot do is
reported as an explicit unavailable outcome, never as an exception.
"""

from __future__ import annotations

import hashlib
import shutil
import zlib
from pathlib import Path

from ultra import external, guard
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _contained, _truncate

MAX_IMAGE = 64 * 1024 * 1024
OBJ = {"type": "object", "properties": {}}


def _bytes(path: Path) -> bytes:
    with path.open("rb") as handle:
        return handle.read(MAX_IMAGE)


def _jpeg_size(data: bytes) -> tuple[int, int]:
    at = 2
    while at + 9 < len(data):
        if data[at] != 0xFF:
            at += 1
            continue
        marker = data[at + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            at += 2
            continue
        if marker == 0xD9:
            break
        span = int.from_bytes(data[at + 2:at + 4], "big")
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            return (int.from_bytes(data[at + 7:at + 9], "big"),
                    int.from_bytes(data[at + 5:at + 7], "big"))
        at += 2 + span
    return 0, 0


def _size(data: bytes) -> tuple[str, int, int]:
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        return "png", int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "gif", int.from_bytes(data[6:8], "little"), int.from_bytes(data[8:10], "little")
    if data[:2] == b"BM" and len(data) >= 26:
        return "bmp", int.from_bytes(data[18:22], "little"), int.from_bytes(data[22:26], "little")
    if data[:2] == b"\xff\xd8":
        width, height = _jpeg_size(data)
        return "jpeg", width, height
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP" and len(data) >= 30:
        tag = data[12:16]
        if tag == b"VP8X":
            return "webp", int.from_bytes(data[24:27], "little") + 1, int.from_bytes(data[27:30], "little") + 1
        if tag == b"VP8 ":
            return "webp", int.from_bytes(data[26:28], "little") & 0x3FFF, int.from_bytes(data[28:30], "little") & 0x3FFF
        return "webp", 0, 0
    if data[:4] == b"%PDF":
        return "pdf", 0, 0
    return "unknown", 0, 0


_TYPES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8}
_TAGS = {271: "make", 272: "model", 274: "orientation", 305: "software", 306: "datetime",
         36867: "taken", 33434: "exposure", 33437: "fnumber", 34855: "iso",
         37386: "focal_mm", 42036: "lens"}
_GPS = {1: "lat_ref", 2: "lat", 3: "lon_ref", 4: "lon"}


def _ifd(blob: bytes, base: int, tags: dict[int, str], order: str) -> tuple[dict, int]:
    found: dict[str, object] = {}
    pick = (lambda o, n: int.from_bytes(blob[o:o + n], order))
    def u16(o: int) -> int:
        return pick(o, 2)
    try:
        count = u16(base)
    except IndexError:
        return found, 0
    nxt = 0
    for index in range(min(count, 128)):
        at = base + 2 + index * 12
        try:
            tag = u16(at)
            kind = u16(at + 2)
            many = pick(at + 4, 4)
        except IndexError:
            break
        width = _TYPES.get(kind, 1)
        if tag == 0x8825:
            nxt = pick(at + 8, 4)
            continue
        if tag not in tags:
            continue
        spot = at + 8 if width * many <= 4 else pick(at + 8, 4)
        try:
            if kind == 2:
                found[tags[tag]] = blob[spot:spot + many].split(b"\x00")[0].decode("utf-8", "replace")
            elif kind in (5, 10):
                num = pick(spot, 4 if kind == 5 else 4)
                den = pick(spot + 4, 4) or 1
                found[tags[tag]] = round(num / den, 4)
            elif kind == 3:
                found[tags[tag]] = pick(spot, 2)
            else:
                found[tags[tag]] = pick(spot, 4)
        except (IndexError, ZeroDivisionError):
            continue
    return found, nxt


def _exif(data: bytes) -> dict:
    if not data.startswith(b"\xff\xd8"):
        return {}
    at, blob = 2, None
    while at + 10 < len(data):
        if data[at] != 0xFF:
            at += 1
            continue
        marker = data[at + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            at += 2
            continue
        if marker == 0xDA:
            break
        span = int.from_bytes(data[at + 2:at + 4], "big")
        if marker == 0xE1:
            seg = data[at + 4:at + 2 + span]
            if seg[:6] == b"Exif\x00\x00":
                blob = seg[6:]
                break
        at += 2 + span
    if not blob or len(blob) < 8 or blob[:2] not in (b"II", b"MM"):
        return {}
    order = "little" if blob[:2] == b"II" else "big"
    first = int.from_bytes(blob[4:8], order)
    found, gps = _ifd(blob, first, _TAGS, order)
    if gps:
        extra, _ = _ifd(blob, gps, _GPS, order)
        found.update(extra)
    return found


def _paeth(a: int, b: int, c: int) -> int:
    guess = a + b - c
    pa, pb, pc = abs(guess - a), abs(guess - b), abs(guess - c)
    return a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)


def _unfilter(kind: int, line: bytearray, prev: bytes, step: int) -> None:
    if kind == 0:
        return
    for index in range(len(line)):
        left = line[index - step] if index >= step else 0
        up = prev[index] if index < len(prev) else 0
        if kind == 1:
            line[index] = (line[index] + left) & 0xFF
        elif kind == 2:
            line[index] = (line[index] + up) & 0xFF
        elif kind == 3:
            line[index] = (line[index] + ((left + up) >> 1)) & 0xFF
        elif kind == 4:
            corner = prev[index - step] if (index >= step and index - step < len(prev)) else 0
            line[index] = (line[index] + _paeth(left, up, corner)) & 0xFF


def _png_dhash(data: bytes) -> str | None:
    """64-bit difference hash straight from inflated PNG scanlines."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    at, width, height, depth, ctype, interlace = 8, 0, 0, 0, 0, 0
    idat = bytearray()
    while at + 8 <= len(data):
        span = int.from_bytes(data[at:at + 4], "big")
        kind = data[at + 4:at + 8]
        chunk = data[at + 8:at + 8 + span]
        at += 12 + span
        if kind == b"IHDR":
            width = int.from_bytes(chunk[0:4], "big")
            height = int.from_bytes(chunk[4:8], "big")
            depth, ctype, interlace = chunk[8], chunk[9], chunk[12]
        elif kind == b"IDAT":
            idat += chunk
        elif kind == b"IEND":
            break
    step = {0: 1, 2: 3, 4: 2, 6: 4}.get(ctype)
    if not step or depth != 8 or interlace or not idat or width < 9 or height < 8:
        return None
    try:
        raw = zlib.decompress(bytes(idat))
    except zlib.error:
        return None
    stride = width * step
    if len(raw) < (stride + 1) * height:
        return None
    rows, prev, cursor = [], bytes(stride), 0
    for _ in range(height):
        kind = raw[cursor]
        line = bytearray(raw[cursor + 1:cursor + 1 + stride])
        cursor += 1 + stride
        _unfilter(kind, line, prev, step)
        rows.append(line)
        prev = bytes(line)

    def light(row: bytearray, x: int) -> int:
        spot = x * step
        if step >= 3:
            return (row[spot] * 299 + row[spot + 1] * 587 + row[spot + 2] * 114) // 1000
        return row[spot]

    grid = []
    for gy in range(8):
        top, low = gy * height // 8, max(gy * height // 8 + 1, (gy + 1) * height // 8)
        band = []
        for gx in range(9):
            start = gx * width // 9
            stop = max(start + 1, (gx + 1) * width // 9)
            total = seen = 0
            for y in range(top, min(low, height), max(1, (low - top) // 4)):
                row = rows[y]
                for x in range(start, min(stop, width), max(1, (stop - start) // 8)):
                    total += light(row, x)
                    seen += 1
            band.append(total / seen if seen else 0.0)
        grid.append(band)
    bits = 0
    for gy in range(8):
        for gx in range(8):
            bits = (bits << 1) | (1 if grid[gy][gx] > grid[gy][gx + 1] else 0)
    return f"{bits:016x}"


def _distance(left: str, right: str) -> int:
    try:
        return bin(int(left, 16) ^ int(right, 16)).count("1")
    except ValueError:
        return 64


@tool("image.info", "Format, pixel size, dHash fingerprint and EXIF metadata of an image.",
      {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]})
async def image_info(args: dict, ctx: ToolContext) -> ToolOutcome:
    path, bad = _contained(ctx, str(args.get("path") or ""))
    if bad:
        return bad
    if not path.is_file():
        return ToolOutcome.failure(f"no such file: {args.get('path')}")
    data = _bytes(path)
    kind, width, height = _size(data)
    exif = _exif(data)
    digest = _png_dhash(data)
    rel = str(path.relative_to(ctx.workspace.resolve()))
    bits = ""
    if digest:
        bits = f", phash {digest}"
    label = f"{kind} {width}x{height}, {len(data)} bytes{bits}"
    return ToolOutcome.success(
        label, path=rel, format=kind, width=width, height=height, bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(), phash=digest or "",
        exif=exif, exif_fields=len(exif),
    )


@tool("image.diff", "Compare two images: pixel-size, digest and perceptual distance.",
      {"type": "object", "properties": {"left": {"type": "string"}, "right": {"type": "string"}},
       "required": ["left", "right"]})
async def image_diff(args: dict, ctx: ToolContext) -> ToolOutcome:
    one, bad = _contained(ctx, str(args.get("left") or ""))
    if bad:
        return bad
    two, bad = _contained(ctx, str(args.get("right") or ""))
    if bad:
        return bad
    if not one.is_file() or not two.is_file():
        return ToolOutcome.failure("both images must exist")
    first, second = _bytes(one), _bytes(two)
    kind_a, width_a, height_a = _size(first)
    kind_b, width_b, height_b = _size(second)
    hash_a, hash_b = _png_dhash(first), _png_dhash(second)
    same_bytes = hashlib.sha256(first).digest() == hashlib.sha256(second).digest()
    if hash_a and hash_b:
        gap = _distance(hash_a, hash_b)
        similarity = round(1 - gap / 64, 3)
        method = "dhash"
    else:
        gap, similarity, method = None, (1.0 if same_bytes else 0.0), "digest"
    verdict = "identical" if same_bytes else ("similar" if similarity >= 0.9 else "different")
    note = f"{verdict} ({method}, similarity {similarity})"
    if (width_a, height_a) != (width_b, height_b):
        note += f"; sizes differ {width_a}x{height_a} vs {width_b}x{height_b}"
    return ToolOutcome.success(
        note, identical=same_bytes, similarity=similarity, hamming=gap, method=method,
        left={"format": kind_a, "width": width_a, "height": height_a},
        right={"format": kind_b, "width": width_b, "height": height_b},
    )


@tool("image.ocr", "Read text from an image with tesseract, if it is installed.",
      {"type": "object", "properties": {
          "path": {"type": "string"}, "lang": {"type": "string"}, "psm": {"type": "integer"}},
       "required": ["path"]},
      permissions=("shell.exec",))
async def image_ocr(args: dict, ctx: ToolContext) -> ToolOutcome:
    if not shutil.which("tesseract"):
        return ToolOutcome.failure("tesseract is not installed on this host, so OCR is unavailable")
    path, bad = _contained(ctx, str(args.get("path") or ""))
    if bad:
        return bad
    if not path.is_file():
        return ToolOutcome.failure(f"no such file: {args.get('path')}")
    cmd = ["tesseract", str(path), "stdout", "-l", str(args.get("lang") or "eng")]
    if args.get("psm"):
        cmd += ["--psm", str(guard.arg_int(args, "psm", 0, lo=0))]
    done = await external.run(cmd, timeout=90)
    text = done.out.strip()
    if done.code != 0:
        return ToolOutcome.failure(f"tesseract exit {done.code}: {_truncate(done.err, 400)}")
    return ToolOutcome.success(
        _truncate(text, 6000) if text else "no text recognised",
        characters=len(text), lines=len(text.splitlines()), text=text[:6000])


@tool("image.thumb", "Downscale an image with ImageMagick or ffmpeg, if either exists.",
      {"type": "object", "properties": {
          "path": {"type": "string"}, "out": {"type": "string"}, "max_px": {"type": "integer"}},
       "required": ["path"]},
      side_effects="workspace", permissions=("shell.exec",))
async def image_thumb(args: dict, ctx: ToolContext) -> ToolOutcome:
    source, bad = _contained(ctx, str(args.get("path") or ""))
    if bad:
        return bad
    target, bad = _contained(ctx, str(args.get("out") or ""))
    if bad:
        return bad
    if not source.is_file():
        return ToolOutcome.failure(f"no such file: {args.get('path')}")
    if target == Path() or not str(args.get("out") or "").strip():
        target = source.with_name(f"{source.stem}.thumb{source.suffix or '.png'}")
    target.parent.mkdir(parents=True, exist_ok=True)
    span = guard.arg_int(args, "max_px", 320, lo=16, hi=4096)
    attempts = (
        ("magick", ["magick", str(source), "-resize", f"{span}x{span}>", str(target)]),
        ("convert", ["convert", str(source), "-resize", f"{span}x{span}>", str(target)]),
        ("ffmpeg", ["ffmpeg", "-y", "-loglevel", "error", "-i", str(source),
                    "-vf", f"scale='min({span},iw)':-1", str(target)]),
    )
    for name, cmd in attempts:
        if not shutil.which(name):
            continue
        done = await external.run(cmd, timeout=90)
        if done.code == 0 and target.is_file():
            rel = str(target.relative_to(ctx.workspace.resolve()))
            kind, width, height = _size(_bytes(target))
            return ToolOutcome.success(f"{rel} {width}x{height} via {name}",
                                       path=rel, tool=name, width=width, height=height,
                                       bytes=target.stat().st_size, format=kind)
        return ToolOutcome.failure(f"{name} exit {done.code}: {_truncate(done.err, 300)}")
    return ToolOutcome.failure(
        "no image resizer installed (magick, convert, ffmpeg), so downscaling is unavailable")
