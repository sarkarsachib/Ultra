"""Composition root: the only module that names concrete adapters."""

from __future__ import annotations

import asyncio
import os
import tomllib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

from ultra.agent import UltraAgent
from ultra.core import Budget, EventLog
from ultra.domains import Router, load_domains
from ultra.models import ModelClient, OpenAICompatModel, ScriptedModel, demo_script
from ultra.policy import CliApprover, DenyAll, TrustGate
from ultra.tools import *  # noqa: F401,F403 - importing registers every built-in tool
from ultra.tools_edit import *  # noqa: F401,F403 - structured editor tools
from ultra.tools_web import *  # noqa: F401,F403 - extract / crawl / multi-search
from ultra.tools_data import *  # noqa: F401,F403 - profiling, table query, charts
from ultra.tools_plan import *  # noqa: F401,F403 - planning, human hand-off, discovery
from ultra.tools_mcp import *  # noqa: F401,F403 - MCP stdio client
from ultra.tools_llm import *  # noqa: F401,F403 - nested model calls, text ops
from ultra.tools_native import *  # noqa: F401,F403 - native backend status and benchmark
from ultra.tools_system import *  # noqa: F401,F403 - host, services, headless, screen
from ultra.tools_supervision import *  # noqa: F401,F403 - declared-intent process supervision
from ultra.tools_hardware import *  # noqa: F401,F403 - serial, i2c, usb, block, spi, pwm
from ultra.tools_vision import *  # noqa: F401,F403 - image metadata, diff, ocr, thumbnails
from ultra.tools_camera import *  # noqa: F401,F403 - V4L2 capture rendered to PNG
from ultra.tools_voice import *  # noqa: F401,F403 - local speech output and capture
from ultra.tools_shape import *  # noqa: F401,F403 - voxel shape kernel and STL
from ultra.tools_gesture import *  # noqa: F401,F403 - camera gesture classification
from ultra.tools_actions import *  # noqa: F401,F403 - gesture to tool bindings
from ultra.tools_schedule import *  # noqa: F401,F403 - due-time tool scheduling
from ultra.tools_monitor import *  # noqa: F401,F403 - supervision and host health
from ultra.tools_terminal import *  # noqa: F401,F403 - persistent PTY sessions
from ultra.tools_ssh import *  # noqa: F401,F403 - remote hosts over OpenSSH
from ultra.tools_gateway import *  # noqa: F401,F403 - chat connectors and cursors
from ultra.tools_design import *  # noqa: F401,F403 - diagrams, schema, ERD, API specs
from ultra.tools_decide import *  # noqa: F401,F403 - typed decisions from a decision model
from ultra.tools_guard import *  # noqa: F401,F403 - guardrail screening and the rule table
from ultra.tools_browser import *  # noqa: F401,F403 - Lightpanda headless browser
from ultra.tools_computer import *  # noqa: F401,F403 - desktop screen and input
from ultra.tools_vm import *  # noqa: F401,F403 - lima, qemu and vagrant VMs
from ultra.tools_phone import *  # noqa: F401,F403 - Android devices over adb
from ultra.tools_sandbox import *  # noqa: F401,F403 - fenced command execution
from ultra.tools_swarm import *  # noqa: F401,F403 - bounded parallel subagents
from ultra.tools_autopilot import *  # noqa: F401,F403 - 24/7 supervision loop
from ultra.tools_flashback import *  # noqa: F401,F403 - snapshot and rewind
from ultra.tools_checkpoint import *  # noqa: F401,F403 - whole-task checkpoints and forks
from ultra.tools_speculate import *  # noqa: F401,F403 - overlay dry runs
from ultra.tools_skills import *  # noqa: F401,F403 - learned skill library
from ultra.tools_needle import *  # noqa: F401,F403 - Cactus Needle 3 system controls
from ultra.tools_kiri import *  # noqa: F401,F403 - kiri container runtime
from ultra.tools_context import *  # noqa: F401,F403 - billion-context compression
from ultra.tools_codegraph import *  # noqa: F401,F403 - code graph queries
from ultra.tools_desktop import *  # noqa: F401,F403 - accessibility-tree computer use
from ultra.tools_rea import *  # noqa: F401,F403 - reverse engineering sessions
from ultra.tools_flowsint import *  # noqa: F401,F403 - graph research pipelines
from ultra.tools_watchdog import *  # noqa: F401,F403 - provider states, queue, notify, auth
from ultra.tools_tiers import *  # noqa: F401,F403 - intentional effort tiers

DOMAIN_ROOT = Path(__file__).resolve().parent / "domains"
DEFAULT_BASE_URL = "https://api.openai.com/v1"

DEFAULT_PERMISSIONS = frozenset(
    {
        "fs.read",
        "fs.write",
        "shell.exec",
        "python.exec",
        "net.out",
        "agent.spawn",
        "memory.read",
        "memory.write",
    }
)


RESERVED_ALIASES = frozenset({"fake", "demo", "scripted"})


def _parse_aliases(raw: dict) -> dict[str, str]:
    """Normalise ``[provider.models]`` to ``{lowercase alias: model name}``.

    Rejects aliases that can never be reached (reserved names) and silent
    collisions (``Grok`` and ``grok`` in the same table).
    """
    aliases: dict[str, str] = {}
    for key, value in (raw or {}).items():
        alias = str(key).strip().lower()
        if not alias:
            raise ValueError("empty alias name in [provider.models]")
        if alias in RESERVED_ALIASES:
            raise ValueError(f"alias {alias!r} is reserved for the offline model")
        if alias in aliases:
            raise ValueError(f"duplicate alias {alias!r} in [provider.models]")
        name = str(value).strip()
        if not name:
            raise ValueError(f"alias {alias!r} maps to an empty model name")
        aliases[alias] = name
    return aliases


def _normalize_base_url(value: object) -> str:
    """Return a usable ``scheme://host/path`` base URL or raise ValueError.

    Accepts a bare host (``host/v1``) and strips a trailing slash. Rejects a
    URL that already points at an operation, which would produce
    ``.../chat/completions/chat/completions`` at request time.
    """
    url = str(value or "").strip().rstrip("/")
    if not url:
        raise ValueError("provider base_url is empty")
    if "://" not in url:
        url = "https://" + url
    if url.rsplit("/", 1)[-1] in {"chat/completions", "completions", "models"}:
        raise ValueError(
            f"provider base_url must be the API root, not an endpoint (got {url!r})"
        )
    return url


def _resolve_base_url(known: dict, provider: dict) -> str:
    """CLI override beats config, config beats env, env beats the default.

    An explicit empty override is an error rather than a silent fallback.
    """
    if "base_url" in known:
        return _normalize_base_url(known["base_url"])
    for candidate in (provider.get("base_url"), os.environ.get("OPENAI_BASE_URL")):
        if str(candidate or "").strip():
            return _normalize_base_url(candidate)
    return DEFAULT_BASE_URL


@dataclass
class Settings:
    workspace: Path = field(default_factory=lambda: Path.cwd())
    state: Path | None = None
    model: str = "fake"
    base_url: str = DEFAULT_BASE_URL
    model_aliases: dict[str, str] = field(default_factory=dict)
    approvals: str = "off"
    unattended: str = "deny"
    guardrails: str = "balanced"
    #: Route each task to a provider rung by its effort tier (``ultra.tiers``).
    #: Off by default: with one model there is no other rung to pick. When on,
    #: ``_apply_routing`` filters the provider ladder to the routed family.
    tier_routing: bool = False
    interactive: bool = False
    budget: Budget = field(default_factory=Budget)
    permissions: frozenset[str] = DEFAULT_PERMISSIONS
    allow_hosts: tuple[str, ...] = ("*",)

    def state_path(self) -> Path:
        if self.state:
            return self.state
        return self.workspace / ".ultra" / "state.db"

    # -- model resolution -------------------------------------------------- #

    def resolve_model(self, spec: str | None = None) -> tuple[str, str]:
        """Map a model spec to ``(model_name, base_url)``.

        One provider per invocation: every network model goes to ``base_url``.
        - ``fake``/``demo``/``scripted`` -> the deterministic offline model
        - a configured alias, case-insensitive (e.g. ``grok``) -> its model name
        - anything else -> treated as a raw model name on ``base_url``

        Aliases win over raw names, so a provider model that happens to be
        called ``grok`` cannot be addressed while that alias exists.
        """
        spec = (spec or self.model or "fake").strip()
        if spec.lower() in {"fake", "demo", "scripted"}:
            return "scripted", ""
        if not spec:
            raise ValueError("empty model spec")
        alias = spec.lower()
        if alias in self.model_aliases:
            return self.model_aliases[alias], self.base_url
        return spec, self.base_url

    # -- loading ----------------------------------------------------------- #

    @classmethod
    def load(cls, config_path: str | Path | None = None, **overrides) -> "Settings":
        path: Path | None = Path(config_path) if config_path else None
        if path is None:
            candidate = Path("ultra.toml")
            if candidate.exists():
                path = candidate
        elif not path.is_file():
            raise ValueError(f"config not found: {path}")
        data: dict = {}
        if path is not None:
            data = tomllib.loads(path.read_text(encoding="utf-8"))

        provider = data.get("provider") or {}
        known = {k: v for k, v in overrides.items() if v is not None}

        budget = Budget(
            steps=int(known.get("budget_steps", data.get("budget_steps", Budget.steps))),
            tokens=int(known.get("budget_tokens", data.get("budget_tokens", Budget.tokens))),
            tool_calls=int(
                known.get("budget_tool_calls", data.get("budget_tool_calls", Budget.tool_calls))
            ),
            wall_clock_s=float(
                known.get("budget_wall_clock_s", data.get("budget_wall_clock_s", Budget.wall_clock_s))
            ),
            no_progress_steps=int(
                known.get("no_progress_steps", data.get("no_progress_steps", Budget.no_progress_steps))
            ),
        )

        state = known.get("state")
        return cls(
            workspace=Path(known.get("workspace", data.get("workspace", "."))).resolve(),
            state=Path(state).resolve() if state else None,
            model=str(known.get("model", data.get("model", "fake"))),
            base_url=_resolve_base_url(known, provider),
            model_aliases=_parse_aliases(provider.get("models") or {}),
            approvals=str(known.get("approvals", data.get("approvals", "off"))),
            unattended=str(known.get("unattended", data.get("unattended", "deny"))),
            guardrails=str(known.get("guardrails", data.get("guardrails", "balanced"))),
            tier_routing=bool(known.get("tier_routing", data.get("tier_routing", False))),
            interactive=bool(known.get("interactive", data.get("interactive", False))),
            budget=budget,
            allow_hosts=tuple(data.get("allow_hosts", ["*"])),
        )


def _human_asker() -> Callable[[str, list[str]], Awaitable[str]]:
    """Read an operator answer from stdin on a worker thread."""

    async def ask(question: str, options: list[str]) -> str:
        def prompt() -> str:
            print(f"\n  agent question: {question}")
            if options:
                print("  options: " + " | ".join(options))
            try:
                return input("  answer: ").strip()
            except EOFError:
                return ""

        return await asyncio.to_thread(prompt)

    return ask


def build_model(spec: str, settings: Settings | None = None) -> ModelClient:
    settings = settings or Settings()
    name, base_url = settings.resolve_model(spec)
    if name == "scripted":
        return ScriptedModel(demo_script(), label="scripted-demo")
    return OpenAICompatModel(model=name, base_url=base_url)


def build_agent(
    settings: Settings, *, toolsets: list[str] | None = None, depth: int = 0
) -> UltraAgent:
    log = EventLog(settings.state_path())
    packs = load_domains(DOMAIN_ROOT)
    if not packs:
        raise RuntimeError(f"no domain packs found in {DOMAIN_ROOT}")

    router = Router(packs)
    approver = (
        CliApprover()
        if settings.interactive and settings.approvals != "off"
        else DenyAll()
    )
    policy = TrustGate(
        mode=settings.approvals,
        unattended=settings.unattended,
        permissions=settings.permissions,
        fence_roots=(settings.workspace,),
        allow_hosts=settings.allow_hosts,
        approver=approver,
        log=log,
    )
    model_name, base_url = settings.resolve_model(settings.model)
    return UltraAgent(
        model=build_model(settings.model, settings),
        log=log,
        workspace=settings.workspace,
        router=router,
        policy=policy,
        budget=settings.budget,
        toolsets=toolsets,
        interactive=settings.interactive,
        depth=depth,
        model_factory=lambda: build_model(settings.model, settings),
        config={
            "ask_human": _human_asker() if settings.interactive else None,
            "guardrails": settings.guardrails,
            "tier_routing": settings.tier_routing,
            "provider": {"name": "primary", "tier": "strong",
                         "model": model_name, "base_url": base_url},
        },
    )
