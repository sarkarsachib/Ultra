"""Command line interface: run, replay, sessions, domains, tools."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from ultra.bootstrap import Settings, build_agent
from ultra.core import EventLog
from ultra.domains import load_domains
from ultra.models import OpenAICompatModel
from ultra.ports import ToolContext, all_tools, handler_of, validate_args


def _print_run(result, settings: Settings, quiet: bool = False) -> None:
    if quiet:
        print(result.status)
        return
    print(f"session : {result.session}")
    print(f"domain  : {result.domain}")
    print(f"status  : {result.status}")
    print(
        f"usage   : {result.steps} steps, {result.tokens} tokens, "
        f"{result.tool_calls} tool calls, {result.events} events"
    )
    if result.artifacts:
        print(f"artifacts: {len(result.artifacts)}")
    for check in result.checks:
        state = "ok" if check.get("ok") else "FAIL"
        print(f"verify  : {state} {check.get('checks')}")
        if not check.get("ok") and check.get("feedback"):
            print(f"          {check['feedback']}")
    if result.summary:
        print(f"summary : {result.summary}")
    print(f"state   : {settings.state_path()}")
    print(f"replay  : python -m ultra replay {result.session}")


async def _cmd_run(args, settings: Settings) -> int:
    task = " ".join(args.task).strip()
    if not task:
        print("empty task", file=sys.stderr)
        return 2

    settings.workspace = Path(args.workspace).resolve()
    if args.state:
        settings.state = Path(args.state).resolve()
    settings.workspace.mkdir(parents=True, exist_ok=True)

    toolsets = [name.strip() for name in (args.toolsets or "").split(",") if name.strip()]
    agent = build_agent(settings, toolsets=toolsets or None)
    try:
        result = await agent.run(task, domain_id=args.domain)
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        _print_run(result, settings, quiet=args.quiet)
    if args.verbose:
        log = EventLog(settings.state_path())
        for event in log.read(result.session):
            print(f"  [{event.seq:03d}] {event.kind} {json.dumps(event.payload)[:160]}")
    return 0 if result.status in {"finished", "stalled"} else 1


def _cmd_replay(args, settings: Settings) -> int:
    log = EventLog(settings.state_path())
    events = log.read(args.session)
    if not events:
        print(f"no events for session {args.session}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps([e.to_dict() for e in events], indent=2))
        return 0
    print(f"session {args.session} — {len(events)} events, chain valid: {log.verify_chain(args.session)}")
    for event in events:
        payload = json.dumps(event.payload, ensure_ascii=False)
        print(f"[{event.seq:03d}] {event.kind:<22} {payload[:180]}")
    return 0


def _cmd_sessions(_args, settings: Settings) -> int:
    log = EventLog(settings.state_path())
    rows = log.sessions()
    if not rows:
        print("(no sessions)")
        return 0
    print(f"{'session':<22} {'events':>7}  last")
    for row in rows:
        print(f"{row['session']:<22} {row['seq']:>7}  {row['ts']:.0f}")
    return 0


def _cmd_domains(_args, _settings: Settings) -> int:
    from ultra.bootstrap import DOMAIN_ROOT

    packs = load_domains(DOMAIN_ROOT)
    print(f"{'id':<16} {'verify':<28} toolsets")
    for pack in packs.values():
        print(f"{pack.id:<16} {','.join(pack.verify):<28} {','.join(pack.toolsets)}")
    return 0


def _cmd_tools(args, _settings: Settings) -> int:
    from ultra.bootstrap import DOMAIN_ROOT

    specs = all_tools()
    allowed = None
    if args.domain:
        packs = load_domains(DOMAIN_ROOT)
        pack = packs.get(args.domain)
        if pack is None:
            print(f"unknown domain {args.domain!r}", file=sys.stderr)
            return 1
        allowed = set(pack.tools)
    for name, spec in sorted(specs.items()):
        if allowed is not None and name not in allowed:
            continue
        print(
            f"{name:<18} {spec.side_effects:<11} "
            f"{','.join(sorted(spec.permissions)):<20} {spec.description}"
        )
    return 0


async def _invoke(name: str, payload: dict, settings: Settings, *,
                  as_json: bool, allow_destructive: bool) -> int:
    """Run one registered tool without a model; the operator is the caller."""
    spec = all_tools().get(name)
    if spec is None:
        print(f"unknown tool {name!r}; try `python -m ultra tools`", file=sys.stderr)
        return 2
    if spec.side_effects == "destructive" and not allow_destructive:
        print(f"{name} has side effects ({spec.side_effects}); pass --yes to allow it",
              file=sys.stderr)
        return 2
    errors = validate_args(spec, payload)
    if errors:
        print("bad arguments: " + "; ".join(errors), file=sys.stderr)
        return 2
    ctx = ToolContext(
        workspace=settings.workspace.resolve(),
        log=EventLog(settings.state_path()),
        session="cli",
    )
    out = await handler_of(name)(payload, ctx)
    if as_json:
        print(json.dumps(
            {"tool": name, "ok": out.ok, "summary": out.summary, "data": out.data},
            indent=2, default=str,
        ))
    else:
        print(out.summary)
    return 0 if out.ok else 1


def _capture_payload(args) -> dict:
    payload = {"device": args.device}
    for key in ("out", "width", "height", "timeout"):
        value = getattr(args, key, None)
        if value is not None:
            payload[key] = value
    return payload


async def _cmd_tool_command(args, settings: Settings) -> int:
    if args.cmd == "call":
        try:
            payload = json.loads(args.args)
        except json.JSONDecodeError as exc:
            print(f"bad --args JSON: {exc}", file=sys.stderr)
            return 2
        if not isinstance(payload, dict):
            print("--args must be a JSON object", file=sys.stderr)
            return 2
        return await _invoke(args.tool, payload, settings,
                             as_json=args.json, allow_destructive=args.yes)

    if args.cmd == "cam":
        if args.cam_cmd == "list":
            return await _invoke("cam.list", {}, settings,
                                 as_json=args.json, allow_destructive=True)
        name = f"cam.{args.cam_cmd}"
        payload = _capture_payload(args)
        if getattr(args, "frames", None) is not None:
            payload["frames"] = args.frames
        if getattr(args, "interval", None) is not None:
            payload["interval"] = args.interval
        return await _invoke(name, payload, settings,
                             as_json=args.json, allow_destructive=True)

    if args.cmd == "supervise":
        if args.sup_cmd == "start":
            payload = {"command": args.command}
            for key in ("name", "policy", "max_restarts", "backoff_s"):
                value = getattr(args, key, None)
                if value is not None:
                    payload[key] = value
            name = "supervise.start"
        else:
            payload = {"id": args.id} if args.id else {}
            name = f"supervise.{args.sup_cmd}"
        return await _invoke(name, payload, settings,
                             as_json=args.json, allow_destructive=True)

    if args.cmd == "hw":
        name = {"spi": "hw.spi", "spi-xfer": "hw.spi_xfer", "pwm": "hw.pwm",
                "pwm-set": "hw.pwm_set", "watchdog": "hw.watchdog",
                "iio": "hw.iio"}[args.hw_cmd]
        payload = {}
        for key in ("device", "hex", "speed_hz", "mode", "chip", "channel",
                    "period_ns", "duty_ns", "enable"):
            value = getattr(args, key, None)
            if value is not None:
                payload[key] = value
        return await _invoke(name, payload, settings,
                             as_json=args.json, allow_destructive=args.yes)

    if args.cmd == "term":
        payload: dict = {}
        for key in ("name", "command", "cwd", "data", "timeout", "chars"):
            value = getattr(args, key, None)
            if value is not None:
                payload[key] = value
        if args.term_cmd == "write" and args.no_newline:
            payload["newline"] = False
        return await _invoke(f"term.{args.term_cmd}", payload, settings,
                             as_json=args.json, allow_destructive=True)

    if args.cmd == "ssh":
        if args.ssh_cmd == "hosts":
            return await _invoke("ssh.hosts", {}, settings,
                                 as_json=args.json, allow_destructive=False)
        payload = {}
        for key in ("host", "command", "user", "port", "identity", "name",
                    "source", "dest", "direction", "connect_timeout", "timeout"):
            value = getattr(args, key, None)
            if value is not None:
                payload[key] = value
        if args.ssh_cmd == "copy" and args.recursive:
            payload["recursive"] = True
        return await _invoke(f"ssh.{args.ssh_cmd}", payload, settings,
                             as_json=args.json, allow_destructive=True)

    if args.cmd == "browser":
        payload = {}
        for key in ("url", "format", "path", "wait_ms", "timeout", "port", "host",
                    "name", "id", "task"):
            value = getattr(args, key, None)
            if value is not None:
                payload[key] = value
        return await _invoke(f"browser.{args.br_cmd}", payload, settings,
                             as_json=args.json, allow_destructive=args.yes)

    if args.cmd == "vm":
        payload = {}
        for key in ("backend", "name", "image", "cpus", "memory_mb", "ssh_port",
                    "id", "command", "user", "timeout"):
            value = getattr(args, key, None)
            if value is not None:
                payload[key] = value
        if getattr(args, "force", False):
            payload["force"] = True
        return await _invoke(f"vm.{args.vm_cmd}", payload, settings,
                             as_json=args.json, allow_destructive=args.yes)

    if args.cmd == "phone":
        payload = {}
        for key in ("device", "path", "x", "y", "x2", "y2", "duration_ms", "text",
                    "key", "command", "timeout", "limit", "source", "dest"):
            value = getattr(args, key, None)
            if value is not None:
                payload[key] = value
        name = f"phone.{args.ph_cmd}" if args.ph_cmd != "ui" else "phone.ui"
        if args.ph_cmd in {"tap", "swipe", "type", "key", "back", "home", "wake", "lock"}:
            payload["action"] = "text" if args.ph_cmd == "type" else args.ph_cmd
            name = "phone.input"
        return await _invoke(name, payload, settings,
                             as_json=args.json, allow_destructive=args.yes)

    if args.cmd == "computer":
        payload = {}
        for key in ("path", "display", "action", "x", "y", "button", "text", "key",
                    "amount"):
            value = getattr(args, key, None)
            if value is not None:
                payload[key] = value
        name = "computer.input" if args.comp_cmd == "input" else f"computer.{args.comp_cmd}"
        return await _invoke(name, payload, settings,
                             as_json=args.json, allow_destructive=args.yes)

    if args.cmd == "sandbox":
        payload = {}
        for key in ("command", "wall_s", "cpu_s", "memory_mb", "stdin"):
            value = getattr(args, key, None)
            if value is not None:
                payload[key] = value
        if getattr(args, "net", False):
            payload["net"] = True
        name = "sandbox.run" if args.sb_cmd == "run" else "sandbox.status"
        return await _invoke(name, payload, settings,
                             as_json=args.json, allow_destructive=args.yes)

    if args.cmd == "swarm":
        if args.sw_cmd == "status":
            return await _invoke("swarm.status", {}, settings,
                                 as_json=args.json, allow_destructive=False)
        payload: dict = {"tasks": list(args.tasks)}
        for key in ("width", "max_steps", "label"):
            value = getattr(args, key, None)
            if value is not None:
                payload[key] = value
        if args.toolsets:
            payload["toolsets"] = [t.strip() for t in args.toolsets.split(",") if t.strip()]
        return await _invoke("swarm.run", payload, settings,
                             as_json=args.json, allow_destructive=args.yes)

    if args.cmd == "decide":
        if args.dec_cmd == "status":
            return await _invoke("decision.status", {}, settings,
                                 as_json=args.json, allow_destructive=False)
        try:
            questions = json.loads(args.questions)
        except json.JSONDecodeError as exc:
            print(f"bad --questions JSON: {exc}", file=sys.stderr)
            return 2
        payload = {"state": args.situation, "questions": questions}
        for key in ("backend", "model"):
            value = getattr(args, key, None)
            if value is not None:
                payload[key] = value
        if args.route_only:
            payload["route_only"] = True
        return await _invoke("decision.decide", payload, settings,
                             as_json=args.json, allow_destructive=False)

    if args.cmd == "guard":
        if args.gr_cmd == "rules":
            return await _invoke("guard.rules", {}, settings,
                                 as_json=args.json, allow_destructive=False)
        payload = {"text": args.text}
        for key in ("direction", "profile"):
            value = getattr(args, key, None)
            if value is not None:
                payload[key] = value
        return await _invoke("guard.check", payload, settings,
                             as_json=args.json, allow_destructive=False)

    if args.cmd == "gateway":
        payload = {}
        for key in ("name", "kind", "url", "token_env", "chat", "session",
                    "command", "text", "username", "base", "limit"):
            value = getattr(args, key, None)
            if value is not None:
                payload[key] = value
        if getattr(args, "allow", None):
            payload["allow"] = args.allow
        return await _invoke(f"gateway.{args.gw_cmd}", payload, settings,
                             as_json=args.json, allow_destructive=args.yes)

    if args.cmd == "autopilot":
        if args.ap_cmd == "start":
            payload: dict = {"goal": args.goal}
            for key in ("name", "interval_s", "domain", "max_steps"):
                value = getattr(args, key, None)
                if value is not None:
                    payload[key] = value
            if getattr(args, "toolsets", None):
                payload["toolsets"] = [t.strip() for t in args.toolsets.split(",") if t.strip()]
            if getattr(args, "start_now", False):
                payload["start_now"] = True
            name = "autopilot.start"
        else:
            payload = {"id": args.id} if getattr(args, "id", None) else {}
            if args.ap_cmd == "log" and getattr(args, "limit", None) is not None:
                payload["limit"] = args.limit
            name = f"autopilot.{args.ap_cmd}"
        return await _invoke(name, payload, settings,
                             as_json=args.json, allow_destructive=args.yes)

    if args.cmd == "flashback":
        payload = {}
        for key in ("id", "path", "label", "limit", "keep"):
            value = getattr(args, key, None)
            if value is not None:
                payload[key] = value
        if args.fb_cmd == "snapshot":
            payload["paths"] = list(args.paths)
        return await _invoke(f"flashback.{args.fb_cmd}", payload, settings,
                             as_json=args.json, allow_destructive=args.yes)

    if args.cmd == "checkpoint":
        payload = {}
        for key in ("id", "label", "note", "step", "keep", "limit"):
            value = getattr(args, key, None)
            if value is not None:
                payload[key] = value
        table = {
            "create": "checkpoint.create",
            "list": "checkpoint.list",
            "show": "checkpoint.show",
            "restore": "checkpoint.restore",
            "prune": "checkpoint.prune",
            "fork": "fork.create",
            "forks": "fork.list",
            "compare": "fork.compare",
            "keep": "fork.keep",
            "drop": "fork.drop",
        }
        return await _invoke(table[args.cp_cmd], payload, settings,
                             as_json=args.json, allow_destructive=args.yes)

    if args.cmd == "needle":
        if args.nd_cmd == "status":
            return await _invoke("needle.status", {}, settings,
                                 as_json=args.json, allow_destructive=False)
        payload = {"instruction": args.instruction}
        if getattr(args, "controls", None):
            payload["controls"] = [c.strip() for c in args.controls.split(",") if c.strip()]
        if getattr(args, "execute", False):
            payload["execute"] = True
        return await _invoke("needle.route", payload, settings,
                             as_json=args.json, allow_destructive=args.yes)

    if args.cmd == "kiri":
        payload = {}
        for key in ("image", "command", "name", "workdir", "timeout_s", "container",
                    "tail", "action", "file", "service"):
            value = getattr(args, key, None)
            if value is not None:
                payload[key] = value
        for key in ("ports", "volumes"):
            value = getattr(args, key, None)
            if value:
                payload[key] = [item for item in value.split(",") if item]
        if getattr(args, "env", None):
            payload["env"] = dict(
                pair.split("=", 1) for pair in args.env.split(",") if "=" in pair)
        if getattr(args, "detach", False):
            payload["detach"] = True
        if getattr(args, "all", False):
            payload["all"] = True
        return await _invoke(f"kiri.{args.kr_cmd}", payload, settings,
                             as_json=args.json, allow_destructive=args.yes)

    if args.cmd == "context":
        payload = {}
        for key in ("text", "label", "path", "query", "limit", "port", "id"):
            value = getattr(args, key, None)
            if value is not None:
                payload[key] = value
        return await _invoke(f"context.{args.cx_cmd}", payload, settings,
                             as_json=args.json, allow_destructive=args.yes)

    if args.cmd == "codegraph":
        payload = {}
        for key in ("query", "depth"):
            value = getattr(args, key, None)
            if value is not None:
                payload[key] = value
        if getattr(args, "rebuild", False):
            payload["rebuild"] = True
        if getattr(args, "check_only", False):
            payload["check_only"] = True
        return await _invoke(f"codegraph.{args.cg_cmd}", payload, settings,
                             as_json=args.json, allow_destructive=args.yes)

    if args.cmd == "desktop":
        payload = {}
        for key in ("app", "window_id", "root", "action", "ref", "text", "key",
                    "amount", "query", "role", "target", "set"):
            value = getattr(args, key, None)
            if value is not None:
                payload[key] = value
        if getattr(args, "skeleton", False):
            payload["skeleton"] = True
        if getattr(args, "compact", False):
            payload["compact"] = True
        if getattr(args, "clear", False):
            payload["clear"] = True
        if getattr(args, "windows", False):
            payload["windows"] = True
        return await _invoke(f"desktop.{args.dk_cmd}", payload, settings,
                             as_json=args.json, allow_destructive=args.yes)

    if args.cmd == "rea":
        payload = {}
        for key in ("target", "goal", "mode", "name", "timeout_s", "id", "path", "port"):
            value = getattr(args, key, None)
            if value is not None:
                payload[key] = value
        return await _invoke(f"rea.{args.re_cmd}", payload, settings,
                             as_json=args.json, allow_destructive=args.yes)

    if args.cmd == "flowsint":
        payload = {}
        for key in ("dir", "tail", "seed", "kind", "name", "investigation", "limit"):
            value = getattr(args, key, None)
            if value is not None:
                payload[key] = value
        if getattr(args, "prod", False):
            payload["prod"] = True
        return await _invoke(f"flowsint.{args.fs_cmd}", payload, settings,
                             as_json=args.json, allow_destructive=args.yes)

    print(f"unknown tool command {args.cmd!r}", file=sys.stderr)
    return 2


async def _cmd_voice(args, settings: Settings) -> int:
    """Live session: typed or dictated turns, spoken replies, optional camera."""
    from ultra.tools_voice import backends

    have = backends()
    can_speak = bool(have["speak"])
    can_listen = bool(have["record"] and have["transcribe"])
    if not can_speak:
        print("voice: no speech output backend; replies print only", file=sys.stderr)
    if not can_listen:
        print("voice: no capture+transcription backend; type your turns", file=sys.stderr)
    ctx = ToolContext(
        workspace=settings.workspace.resolve(),
        log=EventLog(settings.state_path()),
        session="voice",
    )
    agent = build_agent(settings)
    turn = 0
    while args.turns <= 0 or turn < args.turns:
        turn += 1
        if args.listen and can_listen:
            heard = await handler_of("voice.listen")({"seconds": args.seconds}, ctx)
            if not heard.ok:
                print(f"voice: {heard.summary}", file=sys.stderr)
                line = input("you> ")
            else:
                line = heard.data["text"]
                print(f"you> {line}")
        else:
            try:
                line = input("you> ")
            except EOFError:
                break
        if line.strip().lower() in {"exit", "quit", "bye"}:
            break
        if not line.strip():
            continue

        task = line.strip()
        if args.video:
            shot = await handler_of("cam.watch")(
                {"frames": 2, "interval": 0.1,
                 "out": f".ultra/voice/frame-{turn}.png"}, ctx)
            task += "\n\n" + (
                f"Live camera: {shot.summary}" if shot.ok
                else f"Live camera unavailable: {shot.summary}"
            )
        result = await agent.run(task, domain_id=args.domain)
        reply = (result.summary or "").strip() or f"({result.status})"
        print(f"ultra> {reply}")
        if can_speak and not args.silent:
            spoke = await handler_of("voice.speak")({"text": reply}, ctx)
            if not spoke.ok:
                print(f"voice: {spoke.summary}", file=sys.stderr)
    return 0


async def _cmd_gateway_serve(args, settings: Settings) -> int:
    """Answer inbound connector messages with agent runs, bounded by --turns."""
    from ultra.tools_gateway import connectors, poll_messages, send_text

    ctx = ToolContext(
        workspace=settings.workspace.resolve(),
        log=EventLog(settings.state_path()),
        session="gateway",
    )
    if not connectors(ctx):
        print("no connectors configured; add one with `python -m ultra gateway add`",
              file=sys.stderr)
        return 1
    agent = build_agent(settings)
    # Remote messages are authenticated and risky tools need a second factor.
    agent.config["channel_auth"] = True
    token = os.environ.get("ULTRA_CHANNEL_CONFIRM_TOKEN", "").strip()
    if token:
        agent.config["channel_token"] = token
    handled = 0
    while args.turns <= 0 or handled < args.turns:
        messages, notes, skipped = await poll_messages(ctx, args.name, limit=20)
        for note in notes:
            print(f"gateway: {note}", file=sys.stderr)
        if skipped:
            print(f"gateway: skipped {skipped} message(s) not on an allowlist",
                  file=sys.stderr)
        if not messages:
            if args.turns > 0:
                if skipped:
                    print(f"no new messages; skipped {skipped} not on an allowlist")
                else:
                    print("no new messages")
                return 0
            await asyncio.sleep(max(0.5, float(args.interval or 2.0)))
            continue
        for message in messages:
            if not message.get("allowed"):
                print(f"skip {message['connector']} from {message['sender']}: "
                      "not on the allowlist")
                continue
            if not message.get("trusted"):
                print(f"skip {message['connector']} from {message['sender']}: "
                      "channel is not authenticated (bind it with channel.bind)")
                continue
            print(f"[{message['connector']}] {message['sender']}> {message['text']}")
            result = await agent.run(message["text"], domain_id=args.domain)
            reply = (result.summary or "").strip() or f"({result.status})"
            print(f"ultra> {reply}")
            sent = await send_text(ctx, message["connector"], reply,
                                   chat=message["chat"] or None)
            if not sent.ok:
                print(f"gateway: reply failed: {sent.summary}", file=sys.stderr)
            elif args.json:
                print(json.dumps({
                    "connector": message["connector"],
                    "sender": message["sender"],
                    "chat": message["chat"],
                    "reply": reply,
                    "delivery": sent.data,
                }, default=str))
            handled += 1
            if args.turns > 0 and handled >= args.turns:
                break
    return 0


def _emit_doctor(report: dict, as_json: bool) -> None:
    if as_json:
        print(json.dumps(report, indent=2))
        return
    print(f"base_url   : {report['base_url']}")
    print(f"model      : {report['alias']} -> {report['model']}")
    print(f"api key    : {report['api_key']} (OPENAI_API_KEY / ULTRA_API_KEY)")
    print(f"reachable  : {report['reachable']}  ({report['latency_ms']} ms)")
    if report["models"] is not None:
        print(f"models     : {report['models']} listed")
    if report["tool_calling"] is not None:
        print(f"tool calls : {report['tool_calling']}")
    if report["probe_args"] is not None:
        print(f"probe args : {report['probe_args']}")
    if report["reachable"] == "offline":
        return
    if report["api_key"] == "missing":
        print(
            "next       : set OPENAI_API_KEY in project Secrets, "
            "then rerun `python -m ultra doctor --probe`"
        )
    elif report["tool_calling"] == "none":
        print(
            "next       : the model answered but called no tool; the agent will "
            "reply without acting on this endpoint"
        )


def _cmd_doctor(args, settings: Settings) -> int:
    """Preflight: reachable endpoint, usable auth, and a model that calls tools.

    The probe runs through ``OpenAICompatModel`` -- the same client the agent
    uses -- so a green result is evidence about the agent, not a lookalike.
    """
    try:
        name, base = settings.resolve_model(settings.model)
    except ValueError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    key = os.environ.get("OPENAI_API_KEY") or os.environ.get("ULTRA_API_KEY") or ""
    base = (base or settings.base_url).rstrip("/")
    report: dict = {
        "base_url": base,
        "alias": settings.model,
        "model": name,
        "api_key": "set" if key else "missing",
        "reachable": None,
        "models": None,
        "tool_calling": None,
        "probe_args": None,
    }
    if name == "scripted":
        report.update(
            base_url="offline (no network)",
            reachable="offline",
            tool_calling="n/a (scripted)",
            latency_ms=0,
        )
        _emit_doctor(report, args.json)
        return 0

    headers = {"Authorization": f"Bearer {key}"} if key else {}

    started = time.time()
    try:
        request = urllib.request.Request(f"{base}/models", headers=headers)
        with urllib.request.urlopen(request, timeout=20) as response:
            body = response.read(200_000)
            report["reachable"] = response.status
            try:
                data = json.loads(body)
                items = data.get("data") if isinstance(data, dict) else None
                report["models"] = len(items) if isinstance(items, list) else None
            except json.JSONDecodeError:
                pass
    except urllib.error.HTTPError as exc:  # type: ignore[attr-defined]
        report["reachable"] = exc.code
    except Exception as exc:  # noqa: BLE001 - network probe must not crash
        report["reachable"] = f"error: {type(exc).__name__}: {exc}"
    report["latency_ms"] = int((time.time() - started) * 1000)

    if args.probe:
        if not key:
            report["tool_calling"] = "skipped: no API key"
        else:
            probe = OpenAICompatModel(model=name, base_url=base, timeout=90)
            try:
                reply = asyncio.run(
                    probe.complete(
                        [
                            {
                                "role": "user",
                                "content": "Call the ping tool with no arguments.",
                            }
                        ],
                        tools=[
                            {
                                "type": "function",
                                "function": {
                                    "name": "ping",
                                    "description": "Ping the server.",
                                    "parameters": {
                                        "type": "object",
                                        "properties": {},
                                        "required": [],
                                    },
                                },
                            }
                        ],
                    )
                )
            except Exception as exc:  # noqa: BLE001 - a probe reports, never raises
                report["tool_calling"] = f"{type(exc).__name__}: {exc}"
            else:
                report["tool_calling"] = [c["name"] for c in reply.tool_calls] or "none"
                report["probe_args"] = [c["arguments"] for c in reply.tool_calls] or None

    _emit_doctor(report, args.json)

    # 0 ok, 1 unreachable, 2 auth missing/rejected, 3 probe failed or no tool calls.
    if isinstance(report["reachable"], str):
        return 1
    if report["api_key"] == "missing" or report["reachable"] in (401, 403):
        return 2
    if args.probe:
        calls = report["tool_calling"]
        if not isinstance(calls, list) or not calls:
            return 3
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ultra",
        description="Ultra: a universal, event-sourced agent runtime.",
    )
    parser.add_argument("--config", default=None, help="path to a ultra.toml")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run a task")
    run.add_argument("task", nargs="+")
    run.add_argument("--workspace", default=".")
    run.add_argument("--state", default=None, help="event log path")
    run.add_argument("--model", default=None, help="alias (grok|deepseek|glm) | raw model | fake")
    run.add_argument("--base-url", default=None, help="override provider base URL")
    run.add_argument(
        "--approvals", default=None, choices=["off", "smart", "manual"]
    )
    run.add_argument("--interactive", action="store_true", help="prompt for approvals")
    run.add_argument(
        "--guardrails", default=None, choices=["strict", "balanced", "off"],
        help="screen the task and the reply (default balanced)",
    )
    run.add_argument("--domain", default=None, help="force a domain pack id")
    run.add_argument(
        "--toolsets", default=None,
        help="comma-separated toolsets to expose, e.g. camera,supervise",
    )
    run.add_argument("--json", action="store_true")
    run.add_argument("--quiet", action="store_true")
    run.add_argument("--verbose", action="store_true", help="print the event trail")

    replay = sub.add_parser("replay", help="print the event log for a session")
    replay.add_argument("session")
    replay.add_argument("--state", default=None)
    replay.add_argument("--json", action="store_true")

    doctor = sub.add_parser("doctor", help="check provider reachability, auth and tool calling")
    doctor.add_argument(
        "--model",
        default=None,
        help="alias from [provider.models] | raw model name | fake",
    )
    doctor.add_argument("--base-url", default=None, help="override provider base URL")
    doctor.add_argument("--probe", action="store_true", help="send one tool-calling request (needs a key)")
    doctor.add_argument("--json", action="store_true")

    sessions = sub.add_parser("sessions", help="list sessions")
    sessions.add_argument("--state", default=None)

    sub.add_parser("domains", help="list domain packs")

    tools = sub.add_parser("tools", help="list registered tools")
    tools.add_argument("--domain", default=None)

    leaf = argparse.ArgumentParser(add_help=False)
    leaf.add_argument("--json", action="store_true")
    leaf.add_argument("--yes", action="store_true", help="allow destructive tools")
    leaf.add_argument("--workspace", default=".")
    leaf.add_argument("--state", default=None)

    call = sub.add_parser("call", parents=[leaf], help="invoke one registered tool directly")
    call.add_argument("tool")
    call.add_argument("--args", default="{}", help="JSON object of tool arguments")

    cam = sub.add_parser("cam", help="camera capture without a model")
    cam_sub = cam.add_subparsers(dest="cam_cmd", required=True)
    cam_sub.add_parser("list", parents=[leaf], help="list V4L2 devices")

    def capture_flags(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--device", required=True)
        parser.add_argument("--out", default=None)
        parser.add_argument("--width", type=int, default=None)
        parser.add_argument("--height", type=int, default=None)
        parser.add_argument("--timeout", type=float, default=None)

    grab = cam_sub.add_parser("grab", parents=[leaf], help="capture one frame to PNG")
    capture_flags(grab)
    watch = cam_sub.add_parser("watch", parents=[leaf], help="sample frames into one strip")
    capture_flags(watch)
    watch.add_argument("--frames", type=int, default=None)
    watch.add_argument("--interval", type=float, default=None)

    sup = sub.add_parser("supervise", help="supervised processes without a model")
    sup_sub = sup.add_subparsers(dest="sup_cmd", required=True)
    s_start = sup_sub.add_parser("start", parents=[leaf], help="start a supervised process")
    s_start.add_argument("--command", required=True)
    s_start.add_argument("--name", default=None)
    s_start.add_argument("--policy", choices=["never", "on-failure", "always"], default=None)
    s_start.add_argument("--max-restarts", type=int, default=None)
    s_start.add_argument("--backoff", type=float, default=None)
    for verb in ("status", "stop"):
        p = sup_sub.add_parser(verb, parents=[leaf])
        p.add_argument("--id", required=True)
    s_sweep = sup_sub.add_parser("sweep", parents=[leaf], help="reconcile supervised processes")
    s_sweep.add_argument("--id", default=None)

    hw = sub.add_parser("hw", help="hardware buses without a model")
    hw_sub = hw.add_subparsers(dest="hw_cmd", required=True)
    for verb in ("spi", "pwm", "watchdog", "iio"):
        hw_sub.add_parser(verb, parents=[leaf])
    xfer = hw_sub.add_parser("spi-xfer", parents=[leaf], help="one SPI transfer")
    xfer.add_argument("--device", required=True)
    xfer.add_argument("--hex", required=True)
    xfer.add_argument("--speed-hz", type=int, default=None)
    xfer.add_argument("--mode", type=int, default=None)
    pset = hw_sub.add_parser("pwm-set", parents=[leaf], help="drive a PWM channel")
    pset.add_argument("--chip", type=int, required=True)
    pset.add_argument("--channel", type=int, required=True)
    pset.add_argument("--period-ns", type=int, required=True)
    pset.add_argument("--duty-ns", type=int, required=True)
    pset.add_argument("--enable", action="store_true", default=None)

    voice = sub.add_parser("voice", help="live voice session (typed fallback)")
    voice.add_argument("--turns", type=int, default=0, help="stop after N turns; 0 is no limit")
    voice.add_argument("--listen", action="store_true", help="record and transcribe each turn")
    voice.add_argument("--seconds", type=int, default=5, help="record length per turn")
    voice.add_argument("--video", action="store_true", help="attach live camera context per turn")
    voice.add_argument("--silent", action="store_true", help="never speak the reply")
    voice.add_argument("--domain", default=None)
    voice.add_argument("--model", default=None)
    voice.add_argument("--base-url", default=None)
    voice.add_argument("--approvals", default=None, choices=["off", "smart", "manual"])
    voice.add_argument("--workspace", default=".")
    voice.add_argument("--state", default=None)

    term = sub.add_parser("term", help="persistent terminal sessions without a model")
    term_sub = term.add_subparsers(dest="term_cmd", required=True)
    t_open = term_sub.add_parser("open", parents=[leaf], help="start a PTY session")
    t_open.add_argument("--name", required=True)
    t_open.add_argument("--command", default=None, help="default: $SHELL")
    t_open.add_argument("--cwd", default=None)
    t_run = term_sub.add_parser("run", parents=[leaf], help="run one command in a session")
    t_run.add_argument("--name", required=True)
    t_run.add_argument("--command", required=True)
    t_run.add_argument("--timeout", type=float, default=None)
    t_read = term_sub.add_parser("read", parents=[leaf], help="read new session output")
    t_read.add_argument("--name", required=True)
    t_read.add_argument("--chars", type=int, default=None)
    t_write = term_sub.add_parser("write", parents=[leaf], help="type into a session")
    t_write.add_argument("--name", required=True)
    t_write.add_argument("--data", required=True)
    t_write.add_argument("--no-newline", action="store_true")
    term_sub.add_parser("list", parents=[leaf], help="list sessions")
    t_close = term_sub.add_parser("close", parents=[leaf], help="end a session")
    t_close.add_argument("--name", required=True)

    ssh = sub.add_parser("ssh", help="remote hosts over OpenSSH")
    ssh_sub = ssh.add_subparsers(dest="ssh_cmd", required=True)
    ssh_sub.add_parser("hosts", parents=[leaf], help="read ~/.ssh/config")
    r_run = ssh_sub.add_parser("run", parents=[leaf], help="run one remote command")
    r_run.add_argument("--host", required=True)
    r_run.add_argument("--command", required=True)
    r_run.add_argument("--user", default=None)
    r_run.add_argument("--port", type=int, default=None)
    r_run.add_argument("--identity", default=None)
    r_run.add_argument("--connect-timeout", type=float, default=None)
    r_run.add_argument("--timeout", type=float, default=None)
    r_open = ssh_sub.add_parser("open", parents=[leaf],
                                help="interactive ssh in a terminal session")
    r_open.add_argument("--host", required=True)
    r_open.add_argument("--name", default=None)
    r_open.add_argument("--user", default=None)
    r_open.add_argument("--port", type=int, default=None)
    r_open.add_argument("--identity", default=None)
    r_copy = ssh_sub.add_parser("copy", parents=[leaf], help="scp a file or directory")
    r_copy.add_argument("--host", required=True)
    r_copy.add_argument("--source", required=True)
    r_copy.add_argument("--dest", required=True)
    r_copy.add_argument("--direction", choices=["push", "pull"], default="push")
    r_copy.add_argument("--user", default=None)
    r_copy.add_argument("--port", type=int, default=None)
    r_copy.add_argument("--recursive", action="store_true")

    gw = sub.add_parser("gateway", help="chat connectors and inbound routing")
    gw_sub = gw.add_subparsers(dest="gw_cmd", required=True)
    gw_sub.add_parser("list", parents=[leaf], help="list connectors")
    gw_sub.add_parser("status", parents=[leaf], help="per-connector spool counts")
    g_add = gw_sub.add_parser("add", parents=[leaf], help="register a connector")
    g_add.add_argument("--name", required=True)
    g_add.add_argument("--kind", required=True,
                       choices=["file", "webhook", "slack", "discord", "telegram", "command"])
    g_add.add_argument("--url", default=None)
    g_add.add_argument("--token-env", default=None)
    g_add.add_argument("--chat", default=None)
    g_add.add_argument("--allow", default=None, help="comma-separated sender allowlist")
    g_add.add_argument("--session", default=None)
    g_add.add_argument("--command", default=None)
    g_add.add_argument("--username", default=None)
    g_add.add_argument("--base", default=None)
    g_remove = gw_sub.add_parser("remove", parents=[leaf], help="remove a connector")
    g_remove.add_argument("--name", required=True)
    g_send = gw_sub.add_parser("send", parents=[leaf], help="deliver one message")
    g_send.add_argument("--name", required=True)
    g_send.add_argument("--text", required=True)
    g_send.add_argument("--chat", default=None)
    g_poll = gw_sub.add_parser("poll", parents=[leaf], help="pull inbound messages")
    g_poll.add_argument("--name", default=None)
    g_poll.add_argument("--limit", type=int, default=None)
    g_serve = gw_sub.add_parser("serve", parents=[leaf],
                                help="answer inbound messages with runs")
    g_serve.add_argument("--name", default=None)
    g_serve.add_argument("--turns", type=int, default=1)
    g_serve.add_argument("--interval", type=float, default=2.0)
    g_serve.add_argument("--domain", default=None)
    g_serve.add_argument("--model", default=None)
    g_serve.add_argument("--base-url", default=None)
    g_serve.add_argument("--approvals", default=None, choices=["off", "smart", "manual"])

    br = sub.add_parser("browser", help="Lightpanda headless browser")
    br_sub = br.add_subparsers(dest="br_cmd", required=True)
    br_sub.add_parser("status", parents=[leaf], help="is lightpanda installed")
    br_sub.add_parser("sessions", parents=[leaf], help="list served browsers")
    b_fetch = br_sub.add_parser("fetch", parents=[leaf], help="render a page to markdown or a file")
    b_fetch.add_argument("--url", required=True)
    b_fetch.add_argument("--format", default=None, choices=["html", "markdown", "png", "pdf",
                                                             "structured_data"])
    b_fetch.add_argument("--path", default=None)
    b_fetch.add_argument("--wait-ms", type=int, default=None)
    b_fetch.add_argument("--timeout", type=float, default=None)
    b_serve = br_sub.add_parser("serve", parents=[leaf], help="start a CDP server")
    b_serve.add_argument("--port", type=int, default=None)
    b_serve.add_argument("--host", default=None)
    b_serve.add_argument("--name", default=None)
    b_stop = br_sub.add_parser("stop", parents=[leaf], help="stop a served browser")
    b_stop.add_argument("--id", required=True)
    b_agent = br_sub.add_parser("agent", parents=[leaf], help="run one browser agent task")
    b_agent.add_argument("--task", required=True)
    b_agent.add_argument("--url", default=None)
    b_agent.add_argument("--timeout", type=float, default=None)

    vmp = sub.add_parser("vm", help="real virtual machines")
    vm_sub = vmp.add_subparsers(dest="vm_cmd", required=True)
    vm_sub.add_parser("status", parents=[leaf], help="which backends exist")
    v_list = vm_sub.add_parser("list", parents=[leaf], help="list VMs")
    v_list.add_argument("--backend", default=None, choices=["auto", "lima", "qemu", "vagrant"])
    v_start = vm_sub.add_parser("start", parents=[leaf], help="start a VM")
    v_start.add_argument("--backend", default=None, choices=["auto", "lima", "qemu", "vagrant"])
    v_start.add_argument("--name", default=None)
    v_start.add_argument("--image", default=None)
    v_start.add_argument("--cpus", type=int, default=None)
    v_start.add_argument("--memory-mb", type=int, default=None)
    v_start.add_argument("--ssh-port", type=int, default=None)
    v_exec = vm_sub.add_parser("exec", parents=[leaf], help="run a command in a VM")
    v_exec.add_argument("--id", required=True)
    v_exec.add_argument("--command", required=True)
    v_exec.add_argument("--user", default=None)
    v_exec.add_argument("--timeout", type=float, default=None)
    v_stop = vm_sub.add_parser("stop", parents=[leaf], help="stop a VM")
    v_stop.add_argument("--id", required=True)
    v_stop.add_argument("--force", action="store_true")

    ph = sub.add_parser("phone", help="Android devices over adb")
    ph_sub = ph.add_subparsers(dest="ph_cmd", required=True)
    for verb in ("devices", "info", "screenshot", "ui"):
        p = ph_sub.add_parser(verb, parents=[leaf])
        p.add_argument("--device", default=None)
        if verb == "screenshot":
            p.add_argument("--path", default=None)
        if verb == "ui":
            p.add_argument("--limit", type=int, default=None)
    for verb in ("tap", "swipe", "key", "back", "home", "wake", "lock"):
        p = ph_sub.add_parser(verb, parents=[leaf])
        p.add_argument("--device", default=None)
        if verb in {"tap", "swipe"}:
            p.add_argument("--x", type=int, required=True)
            p.add_argument("--y", type=int, required=True)
        if verb == "swipe":
            p.add_argument("--x2", type=int, default=None)
            p.add_argument("--y2", type=int, default=None)
            p.add_argument("--duration-ms", type=int, default=None)
        if verb == "key":
            p.add_argument("--key", required=True)
    ph_type = ph_sub.add_parser("type", parents=[leaf], help="type text on the device")
    ph_type.add_argument("--device", default=None)
    ph_type.add_argument("--text", required=True)
    ph_shell = ph_sub.add_parser("shell", parents=[leaf], help="run one device shell command")
    ph_shell.add_argument("--device", default=None)
    ph_shell.add_argument("--command", required=True)
    ph_shell.add_argument("--timeout", type=float, default=None)
    ph_pull = ph_sub.add_parser("pull", parents=[leaf], help="copy a file out of the device")
    ph_pull.add_argument("--device", default=None)
    ph_pull.add_argument("--source", required=True)
    ph_pull.add_argument("--dest", default=None)
    ph_push = ph_sub.add_parser("push", parents=[leaf], help="copy a file into the device")
    ph_push.add_argument("--device", default=None)
    ph_push.add_argument("--source", required=True)
    ph_push.add_argument("--dest", required=True)

    comp = sub.add_parser("computer", help="desktop screen and real input")
    comp_sub = comp.add_subparsers(dest="comp_cmd", required=True)
    comp_sub.add_parser("status", parents=[leaf], help="describe the desktop session")
    c_shot = comp_sub.add_parser("screenshot", parents=[leaf], help="capture the desktop")
    c_shot.add_argument("--path", default=None)
    c_shot.add_argument("--display", default=None)
    c_in = comp_sub.add_parser("input", parents=[leaf], help="click, type, key or scroll")
    c_in.add_argument("--action", required=True,
                      choices=["click", "move", "type", "key", "scroll"])
    c_in.add_argument("--x", type=int, default=None)
    c_in.add_argument("--y", type=int, default=None)
    c_in.add_argument("--button", default=None, choices=["left", "middle", "right"])
    c_in.add_argument("--text", default=None)
    c_in.add_argument("--key", default=None)
    c_in.add_argument("--amount", type=int, default=None)

    sb = sub.add_parser("sandbox", help="fenced command execution")
    sb_sub = sb.add_subparsers(dest="sb_cmd", required=True)
    sb_sub.add_parser("status", parents=[leaf], help="which fence is available")
    sb_run = sb_sub.add_parser("run", parents=[leaf], help="run a command in the sandbox")
    sb_run.add_argument("--command", required=True)
    sb_run.add_argument("--net", action="store_true", help="allow network access")
    sb_run.add_argument("--wall-s", type=float, default=None)
    sb_run.add_argument("--cpu-s", type=int, default=None)
    sb_run.add_argument("--memory-mb", type=int, default=None)
    sb_run.add_argument("--stdin", default=None)

    swm = sub.add_parser("swarm", help="parallel subagents")
    sw_sub = swm.add_subparsers(dest="sw_cmd", required=True)
    sw_sub.add_parser("status", parents=[leaf], help="recorded swarm runs")
    sw_run = sw_sub.add_parser("run", parents=[leaf], help="fan tasks out across children")
    sw_run.add_argument("tasks", nargs="+")
    sw_run.add_argument("--width", type=int, default=None)
    sw_run.add_argument("--toolsets", default=None)
    sw_run.add_argument("--max-steps", type=int, default=None)
    sw_run.add_argument("--label", default=None)
    sw_run.add_argument("--model", default=None)
    sw_run.add_argument("--base-url", default=None)

    dec = sub.add_parser("decide", help="typed decisions from a decision model")
    dec_sub = dec.add_subparsers(dest="dec_cmd", required=True)
    dec_sub.add_parser("status", parents=[leaf], help="which backends are available")
    d_run = dec_sub.add_parser("run", parents=[leaf], help="ask one decision")
    d_run.add_argument("--situation", required=True, help="the text to decide on")
    d_run.add_argument("--questions", required=True, help="JSON object of id -> question")
    d_run.add_argument("--backend", default=None, choices=["auto", "laya", "jev"])
    d_run.add_argument("--model", default=None)
    d_run.add_argument("--route-only", action="store_true")

    grd = sub.add_parser("guard", help="guardrail screening")
    gr_sub = grd.add_subparsers(dest="gr_cmd", required=True)
    gr_sub.add_parser("rules", parents=[leaf], help="list the rule table")
    g_check = gr_sub.add_parser("check", parents=[leaf], help="screen one string")
    g_check.add_argument("--text", required=True)
    g_check.add_argument("--direction", default=None, choices=["input", "output"])
    g_check.add_argument("--profile", default=None, choices=["strict", "balanced", "off"])

    ap = sub.add_parser("autopilot", help="24/7 supervised autopilot")
    ap_sub = ap.add_subparsers(dest="ap_cmd", required=True)
    ap_start = ap_sub.add_parser("start", parents=[leaf], help="record a supervised loop")
    ap_start.add_argument("--goal", required=True)
    ap_start.add_argument("--name", default=None)
    ap_start.add_argument("--interval-s", type=int, default=None)
    ap_start.add_argument("--domain", default=None)
    ap_start.add_argument("--toolsets", default=None)
    ap_start.add_argument("--max-steps", type=int, default=None)
    ap_start.add_argument("--start-now", action="store_true")
    ap_sub.add_parser("status", parents=[leaf], help="autopilot records")
    ap_tick = ap_sub.add_parser("tick", parents=[leaf], help="run the cycles that are due")
    ap_tick.add_argument("--id", default=None)
    ap_stop = ap_sub.add_parser("stop", parents=[leaf], help="stop a loop")
    ap_stop.add_argument("--id", required=True)
    ap_log = ap_sub.add_parser("log", parents=[leaf], help="cycle history")
    ap_log.add_argument("--id", required=True)
    ap_log.add_argument("--limit", type=int, default=None)

    fb = sub.add_parser("flashback", help="snapshot and rewind workspace changes")
    fb_sub = fb.add_subparsers(dest="fb_cmd", required=True)
    fb_list = fb_sub.add_parser("list", parents=[leaf], help="recent snapshots")
    fb_list.add_argument("--limit", type=int, default=None)
    fb_show = fb_sub.add_parser("show", parents=[leaf], help="one snapshot and its diff")
    fb_show.add_argument("--id", default=None)
    fb_rw = fb_sub.add_parser("rewind", parents=[leaf], help="restore a snapshot")
    fb_rw.add_argument("--id", default=None)
    fb_rw.add_argument("--path", default=None)
    fb_snap = fb_sub.add_parser("snapshot", parents=[leaf], help="snapshot files now")
    fb_snap.add_argument("paths", nargs="+")
    fb_snap.add_argument("--label", default=None)
    fb_prune = fb_sub.add_parser("prune", parents=[leaf], help="drop the oldest snapshots")
    fb_prune.add_argument("--keep", type=int, default=None)

    cp = sub.add_parser("checkpoint", help="whole-task checkpoints and forks")
    cp_sub = cp.add_subparsers(dest="cp_cmd", required=True)
    cp_create = cp_sub.add_parser("create", parents=[leaf], help="capture full task state")
    cp_create.add_argument("--label", default=None)
    cp_create.add_argument("--note", default=None)
    cp_create.add_argument("--step", type=int, default=None)
    cp_list = cp_sub.add_parser("list", parents=[leaf], help="recent checkpoints")
    cp_list.add_argument("--limit", type=int, default=None)
    cp_show = cp_sub.add_parser("show", parents=[leaf], help="one checkpoint and its diff")
    cp_show.add_argument("--id", default=None)
    cp_restore = cp_sub.add_parser("restore", parents=[leaf], help="restore full state")
    cp_restore.add_argument("--id", default=None)
    cp_prune = cp_sub.add_parser("prune", parents=[leaf], help="drop the oldest checkpoints")
    cp_prune.add_argument("--keep", type=int, default=None)
    fk_create = cp_sub.add_parser("fork", parents=[leaf], help="fork from a checkpoint or step")
    fk_create.add_argument("--id", default=None)
    fk_create.add_argument("--step", type=int, default=None)
    fk_create.add_argument("--label", default=None)
    cp_sub.add_parser("forks", parents=[leaf], help="list forks")
    fk_compare = cp_sub.add_parser("compare", parents=[leaf], help="diff a fork against its base")
    fk_compare.add_argument("--id", required=True)
    fk_keep = cp_sub.add_parser("keep", parents=[leaf], help="adopt a fork's files")
    fk_keep.add_argument("--id", required=True)
    fk_drop = cp_sub.add_parser("drop", parents=[leaf], help="delete a fork")
    fk_drop.add_argument("--id", required=True)

    nd = sub.add_parser("needle", help="Cactus Needle 3 system-control routing")
    nd_sub = nd.add_subparsers(dest="nd_cmd", required=True)
    nd_sub.add_parser("status", parents=[leaf], help="is needle installed")
    nd_route = nd_sub.add_parser("route", parents=[leaf], help="route a sentence to one control")
    nd_route.add_argument("--instruction", required=True)
    nd_route.add_argument("--controls", default=None, help="comma-separated tool names")
    nd_route.add_argument("--execute", action="store_true", help="run the chosen control")

    kr = sub.add_parser("kiri", help="containers on kiri")
    kr_sub = kr.add_subparsers(dest="kr_cmd", required=True)
    kr_sub.add_parser("status", parents=[leaf], help="is kiri available")
    kr_run = kr_sub.add_parser("run", parents=[leaf], help="start a container")
    kr_run.add_argument("--image", required=True)
    kr_run.add_argument("--command", default=None)
    kr_run.add_argument("--name", default=None)
    kr_run.add_argument("--ports", default=None, help="comma-separated host:container")
    kr_run.add_argument("--volumes", default=None, help="comma-separated host:container")
    kr_run.add_argument("--env", default=None, help="comma-separated KEY=VALUE")
    kr_run.add_argument("--workdir", default=None)
    kr_run.add_argument("--detach", action="store_true")
    kr_run.add_argument("--timeout-s", type=float, default=None)
    kr_ps = kr_sub.add_parser("ps", parents=[leaf], help="list containers")
    kr_ps.add_argument("--all", action="store_true")
    kr_logs = kr_sub.add_parser("logs", parents=[leaf], help="container logs")
    kr_logs.add_argument("--container", required=True)
    kr_logs.add_argument("--tail", type=int, default=None)
    kr_exec = kr_sub.add_parser("exec", parents=[leaf], help="run a command in a container")
    kr_exec.add_argument("--container", required=True)
    kr_exec.add_argument("--command", required=True)
    kr_exec.add_argument("--timeout-s", type=float, default=None)
    kr_comp = kr_sub.add_parser("compose", parents=[leaf], help="apply a compose file")
    kr_comp.add_argument("--action", required=True,
                         choices=["up", "build", "ps", "logs", "down", "pull", "config"])
    kr_comp.add_argument("--file", default=None)
    kr_comp.add_argument("--service", default=None)
    kr_comp.add_argument("--tail", type=int, default=None)
    kr_sub.add_parser("doctor", parents=[leaf], help="runtime diagnosis")
    kr_free = kr_sub.add_parser("free", parents=[leaf], help="reclaim space")
    kr_free.add_argument("--image", required=True)
    kr_free.add_argument("--command", default=None)
    kr_free.add_argument("--name", default=None)

    cx = sub.add_parser("context", help="billion-context compression")
    cx_sub = cx.add_subparsers(dest="cx_cmd", required=True)
    cx_sub.add_parser("status", parents=[leaf], help="is bili installed and listening")
    cx_start = cx_sub.add_parser("start", parents=[leaf], help="start the bili proxy")
    cx_start.add_argument("--port", type=int, default=None)
    cx_stop = cx_sub.add_parser("stop", parents=[leaf], help="stop the proxy")
    cx_stop.add_argument("--id", default=None)
    cx_comp = cx_sub.add_parser("compress", parents=[leaf], help="compress text or a file")
    cx_comp.add_argument("--text", default=None)
    cx_comp.add_argument("--path", default=None)
    cx_comp.add_argument("--label", default=None)
    cx_search = cx_sub.add_parser("search", parents=[leaf], help="search compressed blocks")
    cx_search.add_argument("--query", required=True)
    cx_search.add_argument("--limit", type=int, default=None)
    cx_dec = cx_sub.add_parser("decompress", parents=[leaf], help="expand one block")
    cx_dec.add_argument("--label", required=True)

    cg = sub.add_parser("codegraph", help="code graph index and queries")
    cg_sub = cg.add_subparsers(dest="cg_cmd", required=True)
    cg_sub.add_parser("status", parents=[leaf], help="is codegraph installed and indexed")
    cg_index = cg_sub.add_parser("index", parents=[leaf], help="build or refresh the graph")
    cg_index.add_argument("--rebuild", action="store_true")
    cg_explore = cg_sub.add_parser("explore", parents=[leaf], help="walk the graph")
    cg_explore.add_argument("--query", required=True)
    cg_explore.add_argument("--depth", type=int, default=None)
    cg_up = cg_sub.add_parser("upgrade", parents=[leaf], help="update codegraph")
    cg_up.add_argument("--check-only", action="store_true")

    dk = sub.add_parser("desktop", help="accessibility-tree computer use")
    dk_sub = dk.add_subparsers(dest="dk_cmd", required=True)
    dk_sub.add_parser("status", parents=[leaf], help="agent-desktop status")
    dk_sub.add_parser("permissions", parents=[leaf], help="accessibility permissions")
    dk_snap = dk_sub.add_parser("snapshot", parents=[leaf], help="read an accessibility tree")
    dk_snap.add_argument("--app", default=None)
    dk_snap.add_argument("--window-id", default=None)
    dk_snap.add_argument("--root", default=None)
    dk_snap.add_argument("--skeleton", action="store_true")
    dk_snap.add_argument("--compact", action="store_true")
    dk_act = dk_sub.add_parser("act", parents=[leaf], help="act on one ref")
    dk_act.add_argument("--action", required=True,
                        choices=["click", "type", "press", "set_value", "scroll", "focus"])
    dk_act.add_argument("--ref", required=True)
    dk_act.add_argument("--text", default=None)
    dk_act.add_argument("--key", default=None)
    dk_act.add_argument("--amount", type=int, default=None)
    dk_act.add_argument("--clear", action="store_true")
    dk_find = dk_sub.add_parser("find", parents=[leaf], help="find nodes by name or role")
    dk_find.add_argument("--query", required=True)
    dk_find.add_argument("--app", default=None)
    dk_find.add_argument("--role", default=None)
    dk_apps = dk_sub.add_parser("apps", parents=[leaf], help="list apps or windows")
    dk_apps.add_argument("--windows", action="store_true")
    dk_launch = dk_sub.add_parser("launch", parents=[leaf], help="launch an app")
    dk_launch.add_argument("--target", required=True)
    dk_clip = dk_sub.add_parser("clipboard", parents=[leaf], help="read or write the clipboard")
    dk_clip.add_argument("--set", default=None)

    rea = sub.add_parser("rea", help="reverse engineering sessions")
    rea_sub = rea.add_subparsers(dest="re_cmd", required=True)
    rea_sub.add_parser("status", parents=[leaf], help="is rea installed")
    rea_an = rea_sub.add_parser("analyze", parents=[leaf], help="start an analysis")
    rea_an.add_argument("--target", required=True)
    rea_an.add_argument("--goal", default=None)
    rea_an.add_argument("--mode", default=None,
                        choices=["auto", "app", "network", "binary", "protocol"])
    rea_an.add_argument("--name", default=None)
    rea_an.add_argument("--timeout-s", type=float, default=None)
    rea_sub.add_parser("sessions", parents=[leaf], help="recorded sessions")
    rea_rep = rea_sub.add_parser("report", parents=[leaf], help="read one report")
    rea_rep.add_argument("--id", required=True)
    rea_rep.add_argument("--path", default=None)
    rea_srv = rea_sub.add_parser("serve", parents=[leaf], help="run the rea workspace server")
    rea_srv.add_argument("--port", type=int, default=None)
    rea_srv.add_argument("--target", default=None)

    fsi = sub.add_parser("flowsint", help="graph research pipelines")
    fs_sub = fsi.add_subparsers(dest="fs_cmd", required=True)
    fs_sub.add_parser("status", parents=[leaf], help="is the stack answering")
    fs_up = fs_sub.add_parser("up", parents=[leaf], help="start the stack")
    fs_up.add_argument("--dir", default=None)
    fs_up.add_argument("--prod", action="store_true")
    fs_down = fs_sub.add_parser("down", parents=[leaf], help="stop the stack")
    fs_down.add_argument("--dir", default=None)
    fs_logs = fs_sub.add_parser("logs", parents=[leaf], help="stack logs")
    fs_logs.add_argument("--dir", default=None)
    fs_logs.add_argument("--tail", type=int, default=None)
    fs_inv = fs_sub.add_parser("investigate", parents=[leaf], help="create an investigation")
    fs_inv.add_argument("--seed", required=True)
    fs_inv.add_argument("--kind", default=None)
    fs_inv.add_argument("--name", default=None)
    fs_enr = fs_sub.add_parser("enrich", parents=[leaf], help="run one enricher")
    fs_enr.add_argument("--seed", required=True)
    fs_enr.add_argument("--kind", required=True)
    fs_enr.add_argument("--investigation", default=None)
    fs_graph = fs_sub.add_parser("graph", parents=[leaf], help="read an investigation graph")
    fs_graph.add_argument("--investigation", required=True)
    fs_graph.add_argument("--limit", type=int, default=None)

    args = parser.parse_args(argv)
    overrides = {}
    for key in ("workspace", "state", "model", "approvals", "interactive", "base_url",
                "guardrails"):
        value = getattr(args, key, None)
        if value is not None:
            overrides[key] = value
    try:
        settings = Settings.load(args.config, **overrides)
    except (ValueError, OSError) as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    if args.cmd == "gateway" and args.gw_cmd == "serve":
        return asyncio.run(_cmd_gateway_serve(args, settings))
    if args.cmd in {
        "call", "cam", "supervise", "hw", "term", "ssh", "gateway",
        "browser", "vm", "phone", "computer", "sandbox", "swarm", "decide", "guard",
        "autopilot", "flashback", "checkpoint", "needle", "kiri", "context", "codegraph",
        "desktop", "rea", "flowsint",
    }:
        return asyncio.run(_cmd_tool_command(args, settings))
    if args.cmd == "voice":
        return asyncio.run(_cmd_voice(args, settings))
    if args.cmd == "run":
        return asyncio.run(_cmd_run(args, settings))
    if args.cmd == "doctor":
        return _cmd_doctor(args, settings)
    if args.cmd == "replay":
        return _cmd_replay(args, settings)
    if args.cmd == "sessions":
        return _cmd_sessions(args, settings)
    if args.cmd == "domains":
        return _cmd_domains(args, settings)
    if args.cmd == "tools":
        return _cmd_tools(args, settings)
    parser.error("unknown command")
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
