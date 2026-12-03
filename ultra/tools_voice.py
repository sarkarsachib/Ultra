"""Live voice for the agent: local speech, optional third-party adapters.

The kernel imports with the standard library alone. Talking to the machine
prefers binaries the host may ship (espeak/espeak-ng/say, arecord/rec, whisper)
and falls back to optional Python packages (pyttsx3 for output, faster-whisper
for transcription) that are imported lazily. Every missing piece says which
backend is absent instead of pretending audio worked. The CLI ``voice`` session
pairs these with the agent and can attach live camera context.
"""

from __future__ import annotations

import asyncio
import importlib
import shutil
import time
from pathlib import Path

from ultra import external
from ultra.ports import ToolContext, ToolOutcome, tool
from ultra.tools import _contained, _truncate

OBJ = {"type": "object", "properties": {}}
STATE = ".ultra/voice"
TTS = ("espeak-ng", "espeak", "say")
RECORDERS = ("arecord", "rec")
STT = ("whisper", "whisper-cli")
MAX_TEXT = 4000


def _which(names: tuple[str, ...]) -> str:
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    return ""


def _module(name: str):
    """Optional dependency: absent is a fact, not an error."""
    try:
        return importlib.import_module(name)
    except Exception:
        return None


def backends() -> dict:
    """What this host can actually do, resolved the same way the tools do."""
    speak = _which(TTS) or ("pyttsx3" if _module("pyttsx3") else "")
    transcribe = _which(STT) or ("faster-whisper" if _module("faster_whisper") else "")
    return {
        "speak": speak,
        "record": _which(RECORDERS),
        "transcribe": transcribe,
    }


def _rate(raw: object, low: int, high: int, default: int) -> int:
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return max(low, min(value, high))


async def _run(cmd: list[str], timeout: float) -> tuple[int, str]:
    """Run one speech/transcription CLI through the shared runner."""
    done = await external.run(cmd, timeout=timeout)
    if done.timed_out:
        return 124, f"timed out after {timeout:.0f}s"
    return done.code, done.display or ""


@tool("voice.status", "Report which speech output, capture and transcription backends exist.", OBJ)
async def voice_status(args: dict, ctx: ToolContext) -> ToolOutcome:
    have = backends()
    if not any(have.values()):
        return ToolOutcome.failure(
            "no voice backends on this host (espeak/say, arecord, whisper)")
    return ToolOutcome.success(
        f"speak: {have['speak'] or 'none'}, record: {have['record'] or 'none'}, "
        f"transcribe: {have['transcribe'] or 'none'}",
        **have, state=STATE,
        extras=[name for name, module in (("pyttsx3", "pyttsx3"),
                                          ("faster-whisper", "faster_whisper"))
                if _module(module)])


@tool("voice.speak", "Say text out loud through a local speech synthesizer.",
      {"type": "object", "properties": {
          "text": {"type": "string"}, "rate": {"type": "integer"}},
       "required": ["text"]},
      side_effects="external", idempotent=False, permissions=("shell.exec",))
async def voice_speak(args: dict, ctx: ToolContext) -> ToolOutcome:
    text = _truncate(str(args.get("text") or "").strip(), MAX_TEXT)
    if not text:
        return ToolOutcome.failure("nothing to say: give a text argument")
    binary = _which(TTS)
    engine = None if binary else _module("pyttsx3")
    if not binary and engine is None:
        return ToolOutcome.failure(
            "no speech output backend on this host (espeak/espeak-ng/say or pyttsx3)")
    rate = _rate(args.get("rate"), 80, 450, 165)
    if engine is not None:
        try:
            speaker = engine.init()
            speaker.setProperty("rate", rate)
            speaker.say(text)
            speaker.runAndWait()
        except Exception as exc:  # noqa: BLE001 - an adapter reports, never crashes
            return ToolOutcome.failure(
                f"speech output via pyttsx3 failed: {_truncate(str(exc), 200)}")
        return ToolOutcome.success(f"spoke {len(text)} chars via pyttsx3",
                                   backend="pyttsx3", chars=len(text), rate=rate)
    name = Path(binary).name
    if name == "say":
        cmd = [binary, "-r", str(rate), text]
    else:
        cmd = [binary, "-s", str(rate), text]
    budget = max(2.0, min(len(text) / 10.0, 60.0))
    code, detail = await _run(cmd, budget)
    if code != 0:
        return ToolOutcome.failure(f"speech output via {name} failed: {_truncate(detail, 200)}")
    return ToolOutcome.success(f"spoke {len(text)} chars via {name}",
                               backend=name, chars=len(text), rate=rate)


async def _record(binary: str, path: Path, seconds: int) -> tuple[int, str]:
    name = Path(binary).name
    if name == "rec":
        cmd = [binary, "-q", "-r", "16000", "-c", "1", str(path), "trim", "0", str(seconds)]
    else:
        cmd = [binary, "-q", "-f", "S16_LE", "-r", "16000", "-c", "1",
               "-d", str(seconds), str(path)]
    return await _run(cmd, seconds + 10.0)


async def _transcribe(binary: str, path: Path) -> tuple[int, str]:
    name = Path(binary).name
    if name == "whisper-cli":
        cmd = [binary, "-f", str(path), "-nt"]
    else:
        cmd = [binary, str(path), "--output_format", "txt", "--output_dir", str(path.parent)]
    code, detail = await _run(cmd, 120.0)
    script = path.with_suffix(".txt")
    if script.exists():
        text = (await asyncio.to_thread(script.read_text, errors="replace")).strip()
        script.unlink()
        return code, text
    return code, detail


def _transcribe_faster(path: Path) -> tuple[str, str]:
    """Optional adapter: faster-whisper runs locally, no service or key."""
    module = _module("faster_whisper")
    if module is None:
        return "", "faster_whisper is not installed"
    try:
        model = module.WhisperModel("base")
        segments, _info = model.transcribe(str(path))
    except Exception as exc:  # noqa: BLE001 - an adapter reports, never crashes
        return "", f"{type(exc).__name__}: {exc}"
    return " ".join(getattr(seg, "text", "").strip() for seg in segments).strip(), ""


@tool("voice.listen", "Record (or take an audio file) and transcribe what was said.",
      {"type": "object", "properties": {
          "seconds": {"type": "integer"}, "out": {"type": "string"},
          "path": {"type": "string"}},
       "required": []},
      side_effects="workspace", idempotent=False, permissions=("fs.write", "shell.exec"))
async def voice_listen(args: dict, ctx: ToolContext) -> ToolOutcome:
    seconds = _rate(args.get("seconds"), 1, 30, 5)
    source = str(args.get("path") or "").strip()
    if source:
        path, bad = _contained(ctx, source)
        if bad:
            return bad
        if not path.is_file():
            return ToolOutcome.failure(f"no audio file: {source}")
    else:
        recorder = _which(RECORDERS)
        if not recorder:
            return ToolOutcome.failure(
                "no microphone capture backend on this host (arecord/rec); "
                "pass path= to transcribe an existing file")
        target = str(args.get("out") or "").strip()
        if target:
            path, bad = _contained(ctx, target)
            if bad:
                return bad
            path.parent.mkdir(parents=True, exist_ok=True)
        else:
            folder = ctx.workspace.resolve() / STATE
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"in-{int(time.time() * 1000)}.wav"
        code, detail = await _record(recorder, path, seconds)
        if code != 0 or not path.exists() or path.stat().st_size == 0:
            return ToolOutcome.failure(
                f"recording via {Path(recorder).name} failed: "
                f"{_truncate(detail or 'no audio', 200)}")

    binary = _which(STT)
    if binary:
        code, text = await _transcribe(binary, path)
        backend = Path(binary).name
        if code != 0 and not text:
            return ToolOutcome.failure(
                f"transcription via {backend} failed: {_truncate(text or '', 200)}")
    else:
        text, error = _transcribe_faster(path)
        backend = "faster-whisper"
        if error:
            return ToolOutcome.failure(
                "no speech-to-text backend on this host (whisper or faster-whisper): "
                + _truncate(error, 160))
    text = " ".join(text.split())
    rel = str(path.relative_to(ctx.workspace.resolve()))
    if not text:
        return ToolOutcome.failure(f"no speech recognised in {path.name} ({rel})")
    return ToolOutcome.success(f"heard {len(text)} chars from {path.name}",
                               text=text, audio=rel, seconds=seconds, backend=backend)