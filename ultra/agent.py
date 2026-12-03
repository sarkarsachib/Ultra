"""The universal agent: one event-sourced step loop, wrapped in a graph.

Composition: Router -> [execute <-> verify/repair] -> final status.
Nothing here imports an adapter; model, store, tools and policy are injected.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ultra import channel, checkpoint, degrade, guardrails, skills, taskqueue, tiers, watchdog
from ultra.core import (
    Budget,
    EventLog,
    ProgressTracker,
    Usage,
    digest,
    new_id,
    redact,
)
from ultra.domains import DomainPack, Router
from ultra.graph import Flow, FuncNode
from ultra.models import ModelClient
from ultra.policy import Action, TrustGate
from ultra.ports import (
    ToolContext,
    ToolOutcome,
    handler_of,
    resolve,
    spec_of,
    validate_args,
)


@dataclass
class RunResult:
    session: str
    status: str
    summary: str
    domain: str
    artifacts: list[str] = field(default_factory=list)
    checks: list[dict] = field(default_factory=list)
    steps: int = 0
    tokens: int = 0
    tool_calls: int = 0
    events: int = 0
    checkpoint: str = ""
    queued: str = ""
    tier: str = ""
    routing: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "session": self.session,
            "status": self.status,
            "summary": self.summary,
            "domain": self.domain,
            "artifacts": self.artifacts,
            "checks": self.checks,
            "steps": self.steps,
            "tokens": self.tokens,
            "tool_calls": self.tool_calls,
            "events": self.events,
            "checkpoint": self.checkpoint,
            "queued": self.queued,
            "tier": self.tier,
            "routing": self.routing,
        }


class ProvidersDown(RuntimeError):
    """No rung of the model ladder can answer right now."""


class UltraAgent:
    """One agent. Every run is a durable, replayable session."""

    def __init__(
        self,
        *,
        model: ModelClient,
        log: EventLog,
        workspace: str | Path,
        router: Router,
        policy: TrustGate,
        budget: Budget | None = None,
        toolsets: list[str] | None = None,
        interactive: bool = False,
        depth: int = 0,
        max_depth: int = 2,
        model_factory: Callable[[], ModelClient] | None = None,
        config: dict | None = None,
    ):
        self.model = model
        self.log = log
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.router = router
        self.policy = policy
        self.budget = budget or Budget()
        self.toolsets_override = toolsets
        self.interactive = interactive
        self.depth = depth
        self.max_depth = max_depth
        self.model_factory = model_factory
        self.config = dict(config or {})
        self.usage = Usage()
        self._ladder: list[dict] = []
        self._ladder_all: list[dict] = []
        self._active_tier = "strong"
        self._active_provider = ""
        self._recovered = False
        self._routed_tier = "T2"
        self._routing: dict = {}
        self._routing_id = ""
        self._escalations = 0

    # -- public ------------------------------------------------------------ #

    async def run(
        self, task: str, session: str | None = None, domain_id: str | None = None
    ) -> RunResult:
        session = session or new_id("s")
        self.usage = Usage()
        self._active_tier = "strong"
        self._active_provider = ""
        self._ladder = []
        self._ladder_all = []
        self._recovered = False
        self._routed_tier = "T2"
        self._routing = {}
        self._routing_id = ""
        self._escalations = 0
        fence = self.log.acquire_turn(session)
        self.log.append(session, "session.prompt", {"text": redact(task)}, fence)

        screened = guardrails.screen_input(task, self._profile())
        self.log.append(
            session,
            "guardrail.input",
            {"verdict": screened.verdict, **screened.to_dict()},
            fence,
        )
        if not screened.ok:
            reason = screened.summary()
            self.log.append(
                session, "turn.finished", {"status": "blocked", "reason": reason}, fence
            )
            self.log.finish_turn(session, "blocked")
            return RunResult(session, "blocked", reason, "none")

        if domain_id:
            pack = self.router.require(domain_id)
            decision_reason = f"domain forced to {domain_id}"
            confidence = 1.0
        else:
            decision = self.router.decide(task)
            pack = decision.value
            decision_reason = decision.rationale
            confidence = decision.confidence

        if pack is None:
            status = "error"
            self.log.append(
                session, "turn.finished", {"status": status, "reason": "no domain pack"}, fence
            )
            self.log.finish_turn(session, status)
            return RunResult(session, status, "no domain pack available", "none")

        self.log.append(
            session,
            "turn.started",
            {"domain": pack.id, "confidence": round(confidence, 3), "reason": decision_reason},
            fence,
        )

        # Whole-task time travel: the turn starts from a checkpoint that can be
        # restored, or forked into a second approach. Best effort, never fatal.
        checkpoint_id = ""
        try:
            entry, _error = await asyncio.to_thread(
                checkpoint.create,
                ToolContext(workspace=self.workspace, log=self.log, session=session,
                            usage=self.usage, agent=self, config=dict(self.config)),
                session=session,
                label=f"turn start: {screened.text[:100]}",
            )
            if entry is not None:
                checkpoint_id = str(entry.get("id") or "")
                self.log.append(
                    session,
                    "checkpoint.created",
                    {"id": checkpoint_id, "step": entry.get("step", 0),
                     "files": len(entry.get("files") or []),
                     "state": len(entry.get("state") or [])},
                    fence,
                )
        except Exception:  # noqa: BLE001 - a checkpoint must never fail a turn
            checkpoint_id = ""

        await self._prepare_providers()

        # Effort is chosen before the first model call: deterministic gates set
        # the floor and ceiling, a cheap score guesses, and a conflict asks.
        routing = tiers.route(screened.text, self._routing_ctx(screened.text))
        self._routing = routing.to_dict()
        self._routed_tier = routing.tier
        try:
            entry = tiers.log_decision(self.workspace, routing)
            self._routing_id = str(entry.get("id") or "")
        except Exception:  # noqa: BLE001 - the log is data, never a gate
            self._routing_id = ""
        self.log.append(session, "tier.routed", routing.to_dict(), fence)

        if routing.action == "ask":
            self.log.append(
                session, "turn.finished",
                {"status": "needs_input", "reason": routing.ask}, fence)
            self.log.finish_turn(session, "needs_input")
            return RunResult(session, "needs_input", routing.ask, pack.id,
                             tier=routing.tier, routing=self._routing)

        if routing.action == "queue":
            queued = ""
            try:
                item = taskqueue.push(
                    self.workspace, screened.text, priority="normal",
                    needs=routing.tier, note=routing.note[:300],
                    source=f"session:{session}")
                queued = str(item["id"])
            except ValueError:
                pass
            summary = routing.note or f"{routing.tier} is not available."
            if queued:
                summary += f" The task is queued as {queued}."
            if self._routing_id:
                try:
                    tiers.record_outcome(self.workspace, self._routing_id,
                                         ok=False, note=summary)
                except Exception:  # noqa: BLE001 - never fail a queue over stats
                    pass
            self.log.append(
                session, "turn.finished",
                {"status": "queued", "reason": summary, "queued": queued}, fence)
            self.log.finish_turn(session, "queued")
            return RunResult(session, "queued", summary, pack.id,
                             tier=routing.tier, routing=self._routing, queued=queued)

        self._apply_routing()

        shared: dict[str, Any] = {
            "task": screened.text,
            "pack": pack,
            "session": session,
            "fence": fence,
            "artifacts": [],
            "written": [],
            "checks": [],
            "repairs": 0,
            "summary": "",
            "queued": "",
            "_trail": [],
        }

        flow = self._build_flow(pack)
        action = await flow.run(shared)

        status = {"ok": "finished", "give_up": "failed"}.get(action, action)
        summary = shared.get("summary", "")
        produced = bool(shared.get("written")) or bool(shared.get("artifacts"))
        reply = guardrails.screen_output(summary, self._profile(), produced=produced)
        if reply.redactions or reply.findings:
            self.log.append(
                session,
                "guardrail.output",
                {"verdict": reply.verdict, **reply.to_dict()},
                fence,
            )
        if not reply.ok:
            shared["summary"] = (
                f"(reply withheld by guardrails: {reply.summary()})"
            )
            status = "blocked"
        else:
            shared["summary"] = reply.text
        if routing.anti_overspend and routing.note and status == "finished":
            shared["summary"] = (str(shared.get("summary") or "").rstrip()
                                 + "\n\n" + routing.note).strip()
        self.log.append(
            session,
            "turn.finished",
            {
                "status": status,
                "summary": shared.get("summary", "")[:2000],
                "artifacts": shared.get("artifacts", []),
                "checks": shared.get("checks", []),
            },
            fence,
        )
        self.log.finish_turn(session, status)

        # The strong model just came back: drain a bounded slice of the queue.
        if self._recovered and self.config.get("drain_on_recovery", True):
            try:
                await self._drain_after_recovery()
            except Exception:  # noqa: BLE001 - draining must never undo a turn
                pass

        # A successful run is raw material for the skill library. Best effort:
        # a distillation problem must never change the result of the turn.
        if status == "finished" and self.config.get("skills", True) and self.usage.tool_calls >= 2:
            try:
                await asyncio.to_thread(
                    skills.distill,
                    ToolContext(workspace=self.workspace, log=self.log, session=session,
                                usage=self.usage, agent=self, config=dict(self.config)),
                    session=session,
                )
            except Exception:  # noqa: BLE001 - learning is optional
                pass

        if self._routing_id:
            try:
                self._routing_id = str(tiers.record_outcome(
                    self.workspace, self._routing_id, tier=self._routed_tier,
                    ok=status == "finished", tokens=self.usage.tokens,
                    escalations=self._escalations) or self._routing_id)
            except Exception:  # noqa: BLE001 - stats never change a result
                pass

        return RunResult(
            session=session,
            status=status,
            summary=shared.get("summary", ""),
            domain=pack.id,
            artifacts=list(shared.get("artifacts", [])),
            checks=list(shared.get("checks", [])),
            steps=self.usage.steps,
            tokens=self.usage.tokens,
            tool_calls=self.usage.tool_calls,
            events=len(self.log.read(session)),
            checkpoint=checkpoint_id,
            queued=str(shared.get("queued") or ""),
            tier=self._routed_tier,
            routing=self._routing,
        )

    async def spawn_subagent(
        self, task: str, toolsets: list[str] | None = None, max_steps: int = 12
    ) -> dict:
        """Delegate to a child with a strictly smaller budget and toolset."""
        if self.depth >= self.max_depth:
            return {"status": "error", "summary": "max subagent depth reached"}

        child_budget = self.budget.child()
        child_budget.steps = min(child_budget.steps, max_steps)
        child_budget.wall_clock_s = min(child_budget.wall_clock_s, 600.0)

        child_model = self.model_factory() if self.model_factory else self.model
        child = UltraAgent(
            model=child_model,
            log=self.log,
            workspace=self.workspace,
            router=self.router,
            policy=self.policy,
            budget=child_budget,
            toolsets=toolsets,
            interactive=False,
            depth=self.depth + 1,
            max_depth=self.max_depth,
            model_factory=self.model_factory,
            config=dict(self.config),
        )
        result = await child.run(task)
        return {
            "status": result.status,
            "summary": result.summary,
            "session": result.session,
            "artifacts": result.artifacts,
            "steps": result.steps,
            "tokens": result.tokens,
        }

    # -- providers --------------------------------------------------------- #

    async def _prepare_providers(self) -> None:
        """Register the primary and build the rung list for this run."""
        platform = dict(self.config.get("provider") or {})
        primary_name = str(platform.get("name") or "primary")
        if platform.get("name"):
            try:
                watchdog.register(
                    self.workspace, name=primary_name,
                    tier=str(platform.get("tier") or "strong"),
                    model=str(platform.get("model") or ""),
                    base_url=str(platform.get("base_url") or ""),
                    key_env=str(platform.get("key_env") or ""))
            except ValueError:
                pass
        extra = [dict(row) for row in self.config.get("fallbacks") or []
                 if isinstance(row, dict) and row.get("name")]
        try:
            rows = await asyncio.to_thread(
                degrade.candidates, self.workspace, None, extra, None, False)
        except Exception:  # noqa: BLE001 - a broken store must not block a run
            rows = []
        rows = [row for row in rows if row.get("name") != primary_name]
        # The injected model is always tried first, whatever the store says.
        if watchdog.state(self.workspace, primary_name)["state"] == "ok":
            rows.insert(0, {"name": primary_name, "tier": "strong",
                            "model": str(platform.get("model") or ""),
                            "client": self.model, "state": "ok"})
        self._ladder = rows
        self._ladder_all = [dict(row) for row in rows]

    def _tier_routing_enabled(self) -> bool:
        """Filtering the provider ladder by tier is opt-in.

        With one model configured there is no other rung to pick, so routing
        stays advisory until the operator declares tier providers (or enables
        it explicitly). The decision is still logged and still escalates.
        """
        return bool(self.config.get("tier_routing"))

    def _tier_available(self, tier: str) -> bool:
        family = tiers.provider_tiers(tier)
        rows = self._ladder_all or self._ladder
        if any(str(row.get("tier")) in family for row in rows):
            return True
        return str(tier) == "T0" and degrade.floor(self.workspace) is not None

    def _routing_ctx(self, task: str) -> dict:
        def number(key: str, default: int) -> int:
            try:
                return int(self.config.get(key) or default)
            except (TypeError, ValueError):
                return default

        ctx = {
            "workspace": self.workspace,
            "project": str(self.config.get("project") or ""),
            "tools": [str(name) for name in (self.config.get("requested_tools") or [])],
            "context_tokens": number("context_tokens", 0) + max(1, len(task) // 4),
            "small_window": number("small_window", tiers.DEFAULT_SMALL_WINDOW),
            "skills": self.config.get("skills_hint") or [],
            "prior_failures": self.config.get("prior_failures") or 0,
            "user_override": str(self.config.get("tier") or ""),
            "weights": self.config.get("tier_weights") or None,
        }
        if self._tier_routing_enabled():
            ctx["available"] = self._tier_available
        return ctx

    def _apply_routing(self) -> None:
        """Restrict the ladder to the routed tier's provider family, if enabled."""
        if not self._tier_routing_enabled() or not self._routing:
            return
        family = tiers.provider_tiers(self._routed_tier)
        source = self._ladder_all or self._ladder
        rows = [row for row in source if str(row.get("tier")) in family]
        if rows:
            self._ladder = [dict(row) for row in rows]
        else:
            self._ladder = [dict(row) for row in source]

    async def _complete(self, messages, specs, system):
        """Try each rung in order; a failed provider moves to the next one."""
        errors: list[str] = []
        ladder = self._ladder or [{"name": "primary", "tier": "strong",
                                   "client": self.model}]
        for row in ladder:
            name = str(row.get("name") or "")
            if not name:
                continue
            if watchdog.state(self.workspace, name)["state"] != "ok":
                continue
            model = row.get("client") or degrade.client(row)
            if model is None:
                continue
            schemas = [spec.to_openai() for spec in specs
                       if degrade.allowed(spec.name, str(row.get("tier") or "strong"))]
            try:
                reply = await watchdog.call(
                    self.workspace, name,
                    lambda model=model, schemas=schemas: model.complete(
                        messages, schemas, system))
            except watchdog.ProviderUnavailable as exc:
                errors.append(str(exc))
                continue
            self._active_tier = str(row.get("tier") or "strong")
            self._active_provider = name
            await self._set_mode(self._active_tier, errors)
            return reply
        # The local floor is the last resort; its endpoint is checked only now,
        # so a healthy primary never pays for a TCP probe.
        local = degrade.floor(self.workspace)
        if local is not None:
            model = degrade.client(local)
            if model is not None:
                schemas = [spec.to_openai() for spec in specs
                           if degrade.allowed(spec.name, "local")]
                try:
                    reply = await watchdog.call(
                        self.workspace, "local",
                        lambda: model.complete(messages, schemas, system))
                except watchdog.ProviderUnavailable as exc:
                    errors.append(str(exc))
                else:
                    self._active_tier = "local"
                    self._active_provider = "local"
                    await self._set_mode("local", errors)
                    return reply
        raise ProvidersDown(
            "; ".join(errors[-3:]) or "no model provider is configured")

    async def _drain_after_recovery(self) -> None:
        """Run at most a few queued tasks after a strong provider returns."""
        if taskqueue.waiting_count(self.workspace) <= 0:
            return
        try:
            max_items = int(self.config.get("drain_max_items", 1))
            budget = int(self.config.get("drain_token_budget", 20_000))
        except (TypeError, ValueError):
            max_items, budget = 1, 20_000
        toolsets = self.config.get("drain_toolsets") or [
            "files", "editor", "shell", "web", "text", "memory"]

        async def runner(task: str) -> dict:
            return await self.spawn_subagent(
                task=task, toolsets=list(toolsets), max_steps=10)

        await taskqueue.drain(
            self.workspace, runner, max_items=max(1, min(max_items, 5)),
            token_budget=max(1000, budget))

    async def _set_mode(self, tier: str, errors: list[str]) -> None:
        """Record a rung change and tell the operator once."""
        if tier != "strong":
            mode, changed = degrade.enter(
                self.workspace, tier, errors[-1] if errors else "")
        else:
            mode, changed = degrade.recover(self.workspace)
        if not changed:
            return
        if tier == "strong":
            self._recovered = True
        try:
            from ultra import notify

            ctx = ToolContext(
                workspace=self.workspace, log=self.log, session="watchdog",
                usage=self.usage, agent=self, config=dict(self.config))
            text = (degrade.notice(tier, str(mode.get("reason") or ""))
                    if tier != "strong" else
                    "Recovered: the strong model is back. Queued work can drain "
                    "with queue.drain.")
            await asyncio.wait_for(
                notify.submit(ctx, text, category="status"), timeout=10)
        except Exception:  # noqa: BLE001 - a notice must never fail a turn
            pass

    # -- graph ------------------------------------------------------------- #

    def _build_flow(self, pack: DomainPack) -> Flow:
        exec_node = FuncNode("execute", lambda shared: self._step_loop(shared))

        async def verify(shared: dict) -> str:
            check = self.verify(shared, shared["pack"])
            shared["checks"].append(check)
            self.log.append(
                shared["session"],
                "check.result",
                {"ok": check["ok"], "checks": check["checks"], "feedback": check["feedback"]},
                shared["fence"],
            )
            return "ok" if check["ok"] else "fail"

        async def repair(shared: dict) -> str:
            shared["repairs"] += 1
            last = shared["checks"][-1] if shared["checks"] else {}
            feedback = last.get("feedback") or "verification failed"
            if shared["repairs"] > 2:
                self.log.append(
                    shared["session"],
                    "repair.exhausted",
                    {"feedback": feedback},
                    shared["fence"],
                )
                return "give_up"
            self.log.append(
                shared["session"],
                "repair.requested",
                {"feedback": feedback, "attempt": shared["repairs"]},
                shared["fence"],
            )
            # Verification failed: escalate one tier and carry the lesson.
            # Never step down, and never skip the rung above.
            upper = tiers.next_tier(self._routed_tier)
            if upper:
                previous = self._routed_tier
                self._routed_tier = upper
                self._escalations += 1
                self.log.append(
                    shared["session"],
                    "tier.escalated",
                    {"from": previous, "to": upper, "attempt": shared["repairs"],
                     "reason": str(feedback)[:400]},
                    shared["fence"],
                )
                self._apply_routing()
            return "retry"

        flow = Flow("execute")
        flow.add(
            exec_node,
            FuncNode("verify", verify),
            FuncNode("repair", repair),
            FuncNode("done", self._terminal),
        )
        flow.edge("execute", "finished", "verify")
        flow.edge("verify", "ok", "done")
        flow.edge("verify", "fail", "repair")
        flow.edge("repair", "retry", "execute", max_iterations=3)
        return flow

    async def _terminal(self, shared: dict) -> str:
        return "ok"

    # -- the step contract ------------------------------------------------- #

    async def _step_loop(self, shared: dict) -> str:
        session: str = shared["session"]
        fence: int = shared["fence"]
        pack: DomainPack = shared["pack"]
        names = self.toolsets_override or pack.toolsets
        from ultra.ports import toolset as expand

        allowed = set(expand(*names))
        specs = [spec for spec in resolve(sorted(allowed)) if spec is not None]
        tracker = ProgressTracker(limit=self.budget.no_progress_steps)
        shared["tool_names"] = [s.name for s in specs]

        skill_hint = ""
        try:
            hint_ctx = ToolContext(
                workspace=self.workspace, log=self.log, session=session,
                usage=self.usage, agent=self, config=dict(self.config))
            rows = await asyncio.to_thread(
                skills.recall, hint_ctx, str(shared.get("task") or ""), 3)
            if rows:
                skill_hint = "\n".join(
                    f"- {row['slug']} (score {row.get('score')}): {row.get('description')}"
                    for row in rows)
        except Exception:  # noqa: BLE001 - recall is an optimisation, never a gate
            skill_hint = ""

        while True:
            reason = self.usage.exceeded(self.budget)
            if reason:
                self.log.append(
                    session,
                    "budget.exceeded",
                    {"reason": reason, "usage": self.usage.steps, "tokens": self.usage.tokens},
                    fence,
                )
                return "exhausted"

            messages = self._messages(session)
            system = self._system_prompt(pack, specs, skill_hint)
            try:
                reply = await self._complete(messages, specs, system)
            except ProvidersDown as exc:
                queued = ""
                try:
                    item = taskqueue.push(
                        self.workspace, str(shared.get("task") or ""),
                        priority="normal", needs="strong",
                        note=str(exc)[:300], source=f"session:{session}")
                    queued = item["id"]
                except ValueError:
                    pass
                shared["queued"] = queued
                shared["summary"] = (
                    "No model provider is available right now.")
                if queued:
                    shared["summary"] += (
                        f" The task is queued as {queued} and will run when a "
                        "strong provider recovers.")
                self.log.append(
                    session, "provider.unavailable",
                    {"reason": str(exc)[:500], "queued": queued}, fence)
                return "queued"
            self.usage.steps += 1
            self.usage.tokens_in += reply.usage_in
            self.usage.tokens_out += reply.usage_out
            self.log.append(
                session,
                "step.llm.finished",
                {
                    "content": redact(reply.content)[:8000],
                    "tool_calls": [c["name"] for c in reply.tool_calls],
                    "tokens_in": reply.usage_in,
                    "tokens_out": reply.usage_out,
                    "model": self._active_provider or getattr(self.model, "name", "model"),
                    "tier": self._active_tier,
                },
                fence,
            )

            if not reply.tool_calls:
                shared["summary"] = reply.content.strip()
                return "finished"

            signatures: list[str] = []
            for call in reply.tool_calls:
                name = call.get("name", "")
                args = call.get("arguments") or {}
                signatures.append(digest({"name": name, "args": args}))

                if name == "finish":
                    outcome = await self._execute(
                        call, session, fence, shared, allowed=allowed
                    )
                    shared["summary"] = str(
                        outcome.data.get("summary_text") or outcome.summary
                    )
                    return "finished" if outcome.ok else "finished"

                await self._execute(call, session, fence, shared, allowed=allowed)

            signature = digest({"calls": signatures, "artifacts": len(shared["artifacts"])})
            if tracker.record(signature):
                self.log.append(
                    session,
                    "turn.stalled",
                    {"repeats": tracker.repeats, "signature": signature[:12]},
                    fence,
                )
                return "stalled"

    async def _execute(
        self,
        call: dict,
        session: str,
        fence: int,
        shared: dict,
        *,
        allowed: set[str],
    ) -> ToolOutcome:
        name = call.get("name", "")
        args = call.get("arguments") or {}
        call_id = call.get("id") or new_id("call")
        spec = spec_of(name)

        def record(status: str, summary: str, extra: dict | None = None) -> None:
            self.log.append(
                session,
                "step.tool.outcome",
                {
                    "call_id": call_id,
                    "tool": name,
                    "status": status,
                    "summary": redact(summary)[:2000],
                    **(extra or {}),
                },
                fence,
            )

        if spec is None:
            record("rejected", f"unknown tool {name!r}")
            return ToolOutcome.failure(f"unknown tool {name!r}", status="rejected")

        if name not in allowed:
            record("rejected", f"tool {name!r} is not in this domain's toolset")
            return ToolOutcome.failure("tool not allowed here", status="rejected")

        if (self._active_tier != "strong" and name != "finish"
                and not degrade.allowed(name, self._active_tier)):
            queued = ""
            try:
                item = taskqueue.push(
                    self.workspace, str(shared.get("task") or ""),
                    priority="normal", needs="strong",
                    note=f"degraded run blocked on {name}",
                    source=f"session:{session}")
                queued = item["id"]
                shared["queued"] = queued
            except ValueError:
                pass
            record("queued", f"{name} needs the strong model; queued {queued or 'no'}")
            return ToolOutcome.failure(
                f"{name} needs the strong model. "
                + (f"The task is queued as {queued}; " if queued else "")
                + "answer with what you can do safely now.")

        errors = validate_args(spec, args)
        if errors:
            record("rejected", "; ".join(errors))
            return ToolOutcome.failure("; ".join(errors), status="rejected")

        if self.config.get("channel_auth") and channel.risky(name):
            token = str(self.config.get("channel_token") or "")
            if not channel.consume(self.workspace, token, name, args):
                record("denied", f"{name} needs a channel confirmation token")
                return ToolOutcome.failure(
                    f"{name} needs a second confirmation on a remote channel: issue "
                    "one with channel.confirm and pass it as "
                    "ULTRA_CHANNEL_CONFIRM_TOKEN", status="denied")

        screened = guardrails.check_action(name, args, self._profile())
        if not screened.ok:
            record("blocked", screened.summary(), {"guardrail": screened.to_dict()})
            return ToolOutcome.failure(
                f"blocked by guardrails: {screened.summary()}", status="blocked"
            )

        action = Action(
            tool=name,
            args=args,
            side_effects=spec.side_effects,
            required=spec.permissions,
            paths=self._paths(args),
            hosts=self._hosts(args),
            command=args.get("command"),
        )
        decision = await self.policy.check(action, session=session)
        if decision.verdict != "allow":
            record("denied", decision.reason, {"verdict": decision.verdict})
            return ToolOutcome.failure(decision.reason, status="denied")

        handler = handler_of(name)
        ctx = ToolContext(
            workspace=self.workspace,
            log=self.log,
            session=session,
            usage=self.usage,
            agent=self,
            config=dict(self.config),
        )

        flashback_id = ""
        flashback_warnings: list[str] = []
        # Only actions that change local files are snapshotted. An external
        # action's "target" is a program, host or recipient, not a path: a
        # snapshot of it produced an entry whose rewind could delete a file
        # that happened to share the name.
        if spec.side_effects in {"workspace", "destructive"} and not name.startswith("flashback."):
            flashback_id, flashback_warnings = await self._flashback(ctx, name, args)

        intent = {
            "call_id": call_id,
            "tool": name,
            "args_digest": digest(args),
            "args": {k: redact(str(v))[:500] for k, v in args.items()},
            "side_effects": spec.side_effects,
        }
        if flashback_id:
            intent["flashback"] = flashback_id
        if flashback_warnings:
            intent["flashback_warnings"] = flashback_warnings[:10]
        self.log.append(session, "step.tool.intent", intent, fence)

        self.usage.tool_calls += 1
        try:
            outcome = await asyncio.wait_for(
                handler(args, ctx), timeout=spec.max_runtime_s
            )
        except asyncio.TimeoutError:
            outcome = ToolOutcome.failure(f"tool timed out after {spec.max_runtime_s:.0f}s")
        except Exception as exc:  # noqa: BLE001 - a tool must never kill the turn
            outcome = ToolOutcome.failure(f"{type(exc).__name__}: {exc}")

        if outcome.artifact:
            shared["artifacts"].append(outcome.artifact)
        if outcome.ok and outcome.data.get("path"):
            shared.setdefault("written", []).append(outcome.data["path"])

        extra = {"ok": outcome.ok, "artifact": outcome.artifact, "duration_ms": 0}
        if flashback_id:
            extra["flashback"] = flashback_id
        record(outcome.status, outcome.summary, extra)
        return outcome

    @staticmethod
    async def _flashback(ctx: ToolContext, name: str, args: dict) -> tuple[str, list[str]]:
        """Snapshot what a write is about to touch. Never fails a turn."""
        try:
            from ultra.tools_flashback import auto_capture_detail

            return await asyncio.to_thread(auto_capture_detail, ctx, name, args)
        except Exception as exc:  # noqa: BLE001 - recovery is best effort
            return "", [f"{type(exc).__name__}: {exc}"]

    # -- composition ------------------------------------------------------- #

    def _profile(self) -> str:
        return str(self.config.get("guardrails") or "balanced")

    def _system_prompt(self, pack: DomainPack, specs: list, skill_hint: str = "") -> str:
        tool_lines = "\n".join(f"- {s.name}: {s.description}" for s in specs)
        learned = ""
        if skill_hint:
            learned = (
                "\nLearned skills that may fit (skill.show to inspect, skill.run to replay):\n"
                f"{skill_hint}\n"
            )
        hint = ""
        if any(s.name == "decision.decide" for s in specs):
            hint = (
                "- For a classification, a rating or a yes/no, use decision.decide instead of "
                "guessing; act on an answer only when its route is auto.\n"
            )
        return (
            f"{pack.system}\n\n"
            f"You are working in this workspace: {self.workspace}\n"
            f"Domain: {pack.id} ({pack.reasoning}).\n"
            f"Available tools:\n{tool_lines}\n"
            f"{learned}"
            "\nRules:\n"
            "- Act with tools; do not claim work you did not do.\n"
            "- Paths are relative to the workspace.\n"
            "- Read before editing; verify after writing.\n"
            f"{hint}"
            "- When the task is complete, call `finish` with a summary of what exists."
        )

    def _messages(self, session: str) -> list[dict]:
        events = self.log.read(session)
        messages: list[dict] = []
        for event in events[-80:]:
            if event.kind == "session.prompt":
                messages.append({"role": "user", "content": event.payload.get("text", "")})
            elif event.kind == "step.llm.finished":
                content = event.payload.get("content", "")
                if content:
                    messages.append({"role": "assistant", "content": content})
            elif event.kind == "step.tool.outcome":
                messages.append(
                    {
                        "role": "user",
                        "content": f"[{event.payload.get('tool')}] "
                        f"{event.payload.get('status')}: {event.payload.get('summary')}",
                    }
                )
            elif event.kind == "repair.requested":
                messages.append(
                    {
                        "role": "user",
                        "content": "Verification failed: "
                        f"{event.payload.get('feedback')}\nFix it, then finish again.",
                    }
                )
        return messages

    @staticmethod
    def _paths(args: dict) -> tuple[str, ...]:
        paths = []
        for key in ("path", "cwd", "file", "target"):
            value = args.get(key)
            if isinstance(value, str) and value:
                paths.append(value)
        return tuple(paths)

    @staticmethod
    def _hosts(args: dict) -> tuple[str, ...]:
        import urllib.parse

        url = args.get("url")
        if isinstance(url, str) and url.startswith(("http://", "https://")):
            host = urllib.parse.urlparse(url).hostname
            return (host,) if host else ()
        return ()

    # -- verification ------------------------------------------------------ #

    def verify(self, shared: dict, pack: DomainPack) -> dict:
        checks: list[dict] = []
        feedback: list[str] = []

        for name in pack.verify:
            if name == "finish_summary":
                ok = bool((shared.get("summary") or "").strip())
                checks.append({"check": name, "ok": ok})
                if not ok:
                    feedback.append("call `finish` with a summary of what you produced")

            elif name == "wrote_something":
                ok = bool(shared.get("written")) or bool(shared.get("artifacts"))
                checks.append({"check": name, "ok": ok})
                if not ok:
                    feedback.append("the task required producing a file, but nothing was written")

            elif name == "python_syntax":
                bad: list[str] = []
                for rel in shared.get("written", []):
                    if not rel.endswith(".py"):
                        continue
                    path = self.workspace / rel
                    if not path.exists():
                        continue
                    try:
                        compile(path.read_text(encoding="utf-8"), str(path), "exec")
                    except SyntaxError as exc:
                        bad.append(f"{rel}:{exc.lineno}: {exc.msg}")
                checks.append({"check": name, "ok": not bad, "detail": bad})
                if bad:
                    feedback.append("fix the syntax errors: " + "; ".join(bad[:3]))

            elif name == "no_denials":
                denied = [
                    e
                    for e in self.log.read(shared["session"])
                    if e.kind == "step.tool.outcome" and e.payload.get("status") == "denied"
                ]
                checks.append({"check": name, "ok": not denied})
                if denied:
                    feedback.append("some actions were denied; use an allowed approach")

            else:
                checks.append({"check": name, "ok": True, "detail": "unknown check ignored"})

        ok = all(c["ok"] for c in checks)
        return {"ok": ok, "checks": checks, "feedback": "; ".join(feedback)}
