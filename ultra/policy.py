"""The single trust gate: permissions, fences, host allowlists, approvals."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ultra.core import redact


@dataclass(frozen=True)
class Action:
    tool: str
    args: dict = field(default_factory=dict)
    side_effects: str = "none"
    required: frozenset[str] = frozenset()
    paths: tuple[str, ...] = ()
    hosts: tuple[str, ...] = ()
    command: str | None = None


@dataclass(frozen=True)
class Decision:
    verdict: str  # allow | deny | approve
    reason: str = ""
    approval_id: str | None = None


class Approver(Protocol):
    async def request(self, action: Action, reason: str) -> bool: ...


class DenyAll:
    async def request(self, action: Action, reason: str) -> bool:
        return False


class AutoApprove:
    async def request(self, action: Action, reason: str) -> bool:
        return True


class ScriptedApprover:
    """Deterministic approver for tests: consumes a queue of booleans."""

    def __init__(self, answers: list[bool]):
        self.answers = list(answers)
        self.seen: list[Action] = []

    async def request(self, action: Action, reason: str) -> bool:
        self.seen.append(action)
        if not self.answers:
            return False
        return self.answers.pop(0)


class CliApprover:
    def __init__(self, stream=None):
        self.stream = stream

    async def request(self, action: Action, reason: str) -> bool:
        def ask() -> bool:
            detail = action.command or ", ".join(f"{k}={v!r}" for k, v in action.args.items())
            print(f"\n  approval required: {action.tool} ({action.side_effects})")
            print(f"  reason: {reason}")
            print(f"  detail: {redact(str(detail))[:400]}")
            try:
                answer = input("  allow? [y/N] ").strip().lower()
            except EOFError:
                return False
            return answer in {"y", "yes"}

        return await asyncio.to_thread(ask)


class TrustGate:
    """Decides every committable action. Nothing else may authorize a side effect."""

    def __init__(
        self,
        *,
        mode: str = "off",
        unattended: str = "deny",
        permissions: frozenset[str] = frozenset(),
        fence_roots: tuple[Path, ...] = (),
        allow_hosts: tuple[str, ...] = ("*",),
        approver: Approver | None = None,
        log: Any = None,
        session: str = "",
    ):
        if mode not in {"off", "smart", "manual"}:
            raise ValueError(f"approvals mode must be off|smart|manual, got {mode!r}")
        if unattended not in {"deny", "approve"}:
            raise ValueError(f"unattended must be deny|approve, got {unattended!r}")
        self.mode = mode
        self.unattended = unattended
        self.permissions = frozenset(permissions)
        self.fence_roots = tuple(p.resolve() for p in fence_roots)
        self.allow_hosts = tuple(allow_hosts)
        self.approver = approver
        self.log = log
        self.session = session

    # -- public ------------------------------------------------------------ #

    async def check(self, action: Action, session: str | None = None) -> Decision:
        missing = action.required - self.permissions
        if missing:
            return Decision("deny", f"missing permissions: {sorted(missing)}")

        escape = self._fence_violation(action.paths)
        if escape:
            return Decision("deny", escape)

        host = self._host_violation(action.hosts)
        if host:
            return Decision("deny", host)

        if self.mode == "off":
            return Decision("allow", "approvals disabled; fence and permissions still apply")

        if self.mode == "manual":
            if action.side_effects == "none":
                return Decision("allow", "read-only")
            return await self._request(action, "manual approval mode", session)

        # smart
        if action.side_effects in {"none", "workspace"}:
            return Decision("allow", "fenced workspace action")
        return await self._request(
            action, f"{action.side_effects} action in smart mode", session
        )

    # -- internals --------------------------------------------------------- #

    def _fence_violation(self, paths: tuple[str, ...]) -> str | None:
        if not paths or not self.fence_roots:
            return None
        root = self.fence_roots[0]
        for raw in paths:
            if not raw:
                continue
            candidate = Path(raw)
            if not candidate.is_absolute():
                candidate = root / candidate
            try:
                resolved = candidate.resolve()
            except OSError:
                resolved = candidate.absolute()
            if not any(
                resolved == r or r in resolved.parents for r in self.fence_roots
            ):
                return f"path escapes the project fence: {raw}"
        return None

    def _host_violation(self, hosts: tuple[str, ...]) -> str | None:
        if not hosts or "*" in self.allow_hosts:
            return None
        allowed = {h.lower() for h in self.allow_hosts}
        for host in hosts:
            bare = host.lower().split(":")[0]
            if bare not in allowed:
                return f"host not allowed: {host}"
        return None

    async def _request(
        self, action: Action, reason: str, session: str | None = None
    ) -> Decision:
        session = session or self.session
        if self.approver is None:
            return Decision(
                "deny",
                f"{reason}: no approver configured (fail fast instead of blocking)",
            )

        approval_id = None
        if self.log is not None and session:
            approval_id = self.log.request_approval(
                session,
                action.tool,
                {"args": {k: redact(str(v))[:500] for k, v in action.args.items()},
                 "side_effects": action.side_effects},
            )

        granted = await self.approver.request(action, reason)

        if approval_id and self.log is not None:
            self.log.resolve_approval(approval_id, granted)

        if granted:
            return Decision("allow", f"approved: {reason}", approval_id)
        return Decision("deny", f"denied: {reason}", approval_id)
