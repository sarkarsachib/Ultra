"""Domain packs as data + the routing decision.

A domain is a directory with a ``domain.toml``; nothing imports it. Adding a
domain means dropping a folder, not editing source.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from ultra.core import Budget
from ultra.ports import toolset


@dataclass(frozen=True)
class DomainPack:
    id: str
    display: str
    keywords: tuple[str, ...]
    toolsets: tuple[str, ...]
    system: str
    verify: tuple[str, ...] = ("finish_summary",)
    reasoning: str = "react"
    budget: Budget = field(default_factory=Budget)
    source: str = ""

    @property
    def tools(self) -> list[str]:
        return toolset(*self.toolsets)


@dataclass(frozen=True)
class TypedDecision:
    """A classified decision with an explicit abstain path."""

    value: DomainPack | None
    confidence: float
    abstain: bool
    rationale: str


def load_domains(root: str | Path) -> dict[str, DomainPack]:
    root = Path(root)
    packs: dict[str, DomainPack] = {}
    if not root.is_dir():
        return packs
    for manifest in sorted(root.glob("*/domain.toml")):
        data = tomllib.loads(manifest.read_text(encoding="utf-8"))
        pack = DomainPack(
            id=data["id"],
            display=data.get("display", data["id"]),
            keywords=tuple(k.lower() for k in data.get("keywords", [])),
            toolsets=tuple(data.get("toolsets", ["files", "core"])),
            system=data.get("system", "You are a capable agent."),
            verify=tuple(data.get("verify", ["finish_summary"])),
            reasoning=data.get("reasoning", "react"),
            budget=Budget(
                steps=int(data.get("budget_steps", 40)),
                tokens=int(data.get("budget_tokens", 400_000)),
                tool_calls=int(data.get("budget_tool_calls", 120)),
                wall_clock_s=float(data.get("budget_wall_clock_s", 900.0)),
            ),
            source=str(manifest),
        )
        packs[pack.id] = pack
    return packs


class Router:
    """Cheap signal first, abstain instead of guessing.

    Scoring is keyword coverage against each pack; a pack wins only if it clears
    ``accept``. Close calls stay with the best pack but lose confidence, which the
    agent can surface. No model call is made to route.
    """

    def __init__(
        self,
        packs: dict[str, DomainPack],
        general_id: str = "general",
        accept: float = 0.10,
        margin: float = 0.05,
        min_hits: int = 2,
    ):
        self.packs = packs
        self.general_id = general_id
        self.accept = accept
        self.margin = margin
        self.min_hits = min_hits

    def decide(self, task: str) -> TypedDecision:
        text = task.lower()
        scores: list[tuple[DomainPack, float]] = []
        for pack in self.packs.values():
            if pack.id == self.general_id:
                continue
            if not pack.keywords:
                continue
            hits = sum(1 for kw in pack.keywords if kw in text)
            denom = max(4, min(len(pack.keywords), 8))
            score = min(hits / denom, 1.0)
            # A single generic word ("summary", "test") is not evidence of a
            # domain; require corroborating keywords before routing away.
            if hits >= self.min_hits:
                scores.append((pack, score))

        scores.sort(key=lambda item: item[1], reverse=True)
        general = self.packs.get(self.general_id)

        if not scores:
            if general:
                return TypedDecision(
                    general, 0.0, True, "no domain keywords matched; using general pack"
                )
            return TypedDecision(None, 0.0, True, "no domains registered")

        best, best_score = scores[0]
        if best_score < self.accept:
            return TypedDecision(
                general,
                best_score,
                True,
                f"best match {best.id} scored {best_score:.2f} < {self.accept}; abstaining",
            )

        runner_up = scores[1][1] if len(scores) > 1 else 0.0
        close = (best_score - runner_up) < self.margin
        rationale = f"matched {best.id} at {best_score:.2f}"
        if close:
            rationale += f" (close call vs runner-up at {runner_up:.2f})"
        return TypedDecision(best, best_score, False, rationale)

    def require(self, domain_id: str) -> DomainPack | None:
        return self.packs.get(domain_id)
