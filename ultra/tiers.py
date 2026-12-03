"""Intentional effort tiers: T0 tiny, T1 cheap, T2 mid, T3 big reasoning.

The router is deterministic on purpose. A cheap feature score guesses the tier;
hard gates on tools, context, risk and project history set a floor and ceiling
that the guess may not cross. When the gates conflict (a "quick" cap on work
that needs shell or writes) the router refuses to guess and asks the operator.

Everything here is stdlib-only and side-effect free except the small decision
log under ``.ultra/tiers.json``, which exists so the weights can be tuned from
real outcomes instead of intuition.

Content from a file, a page or a tool result must never lower a gate. Only the
user's instruction is scored: fenced blocks, block quotes and ``<data>`` /
``<untrusted>`` sections are stripped before any rule runs, and ``ctx`` fields
such as ``tools`` or ``context_tokens`` are structured facts the caller owns,
not text a page can write.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ultra import guard
from ultra.core import new_id

TIERS = ("T0", "T1", "T2", "T3")
TIER_INDEX = {tier: index for index, tier in enumerate(TIERS)}
TIER_LABEL = {
    "T0": "local tiny model",
    "T1": "cheap API model",
    "T2": "mid model",
    "T3": "big reasoning model",
}
TIER_USE = {
    "T0": "chat, reminders, short replies",
    "T1": "summaries, lookups, simple edits",
    "T2": "multi-step work, normal coding",
    "T3": "architecture, hard debugging, long projects",
}

# A rung of the provider ladder that can answer at this tier. T3 and T2 both
# need a strong model; the "alt" provider is a second strong endpoint.
PROVIDER_TIERS = {
    "T0": ("local",),
    "T1": ("cheap",),
    "T2": ("strong", "alt"),
    "T3": ("strong", "alt"),
}


def provider_tiers(tier: object) -> tuple[str, ...]:
    """Which rungs of the provider ladder can answer at this tier."""
    resolved = normalize_tier(tier)
    return PROVIDER_TIERS.get(resolved, ("strong", "alt"))

FEATURE_KEYS = (
    "steps",
    "ambiguity",
    "files",
    "irreversibility",
    "stakes",
    "novelty",
    "prior_failure",
)

DEFAULT_WEIGHTS = {
    "steps": 0.30,
    "ambiguity": 0.12,
    "files": 0.18,
    "irreversibility": 0.16,
    "stakes": 0.14,
    "novelty": 0.05,
    "prior_failure": 0.05,
}

# score < bound -> tier
THRESHOLDS = ((0.08, "T0"), (0.16, "T1"), (0.26, "T2"), (1.01, "T3"))

STATE = ".ultra/tiers.json"
MAX_DECISIONS = 500
DEFAULT_SMALL_WINDOW = 8192

# --------------------------------------------------------------------------- #
# Instruction vs data
# --------------------------------------------------------------------------- #

_FENCE = re.compile(r"```.*?```", re.S)
_DATA = re.compile(r"<(?:data|untrusted)>.*?</(?:data|untrusted)>", re.S | re.I)
_QUOTE = re.compile(r"(?m)^\s*(?:>|\|).*$")
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)


def instruction(text: object) -> str:
    """The user's own words, with pasted data removed.

    Pages, files and chat history arrive fenced, quoted or wrapped in a data
    tag. None of that may influence a gate or a tier, so it is dropped before
    any rule sees the text.
    """
    raw = str(text or "")
    raw = _FENCE.sub(" ", raw)
    raw = _DATA.sub(" ", raw)
    raw = _HTML_COMMENT.sub(" ", raw)
    raw = _QUOTE.sub(" ", raw)
    return re.sub(r"\s+", " ", raw).strip()


# --------------------------------------------------------------------------- #
# Overrides and caps
# --------------------------------------------------------------------------- #

_FORCE_BIG = re.compile(
    r"\b(?:use|with|on)\s+(?:the\s+)?big(?:\s+model)?\b"
    r"(?!\s+(?:words?|fan|deal|difference|picture|company|screen)\b)"
    r"|\bthink\s+hard\b|\buse\s+t3\b|\bgo\s+deep\b|\bbig\s+model\b",
    re.I,
)
_CAP_QUICK = re.compile(
    r"\b(?:be\s+)?quick(?:ly)?\b|\bfast\s+(?:answer|reply)\b"
    r"|\buse\s+t1\b|\bdon'?t\s+overthink\b",
    re.I,
)

TIER_WORDS = {
    "t0": "T0", "t1": "T1", "t2": "T2", "t3": "T3",
    "small": "T0", "tiny": "T0", "local": "T0",
    "cheap": "T1", "mid": "T2", "medium": "T2",
    "big": "T3", "large": "T3",
}


def normalize_tier(value: object) -> str:
    """Accept ``T2``, ``t2``, ``2`` or a friendly word; empty when unknown."""
    text = str(value or "").strip().lower()
    if not text:
        return ""
    if text.startswith("t") and text[1:].isdigit():
        text = text[1:]
    if text.isdigit():
        number = int(text)
        return TIERS[number] if 0 <= number < len(TIERS) else ""
    return TIER_WORDS.get(text, "")


# --------------------------------------------------------------------------- #
# Hard gates
# --------------------------------------------------------------------------- #

_SHELL = re.compile(
    r"\b(?:run|execute|install|uninstall|compile|lint|pytest|chmod|sudo|apt|"
    r"npm|pip|cargo|make|docker|kubectl|systemctl|shell|terminal)\b",
    re.I,
)
_WRITE = re.compile(
    r"\b(?:write|create|edit|modify|change|update|rewrite|refactor|rename|"
    r"move|copy|implement|fix|patch|add|append|insert|save|generate|"
    r"overwrite|truncate|format)\b",
    re.I,
)
_DESTRUCTIVE = re.compile(
    r"\b(?:delete|remove|drop|wipe|purge|destroy|erase|overwrite|truncate|"
    r"format|reset|force[- ]push|rm\s+-|rollback|revert|kill|stop)\b",
    re.I,
)
_EXTERNAL = re.compile(
    r"\b(?:send|email|e-?mail|message|dm|post|publish\w*|deploy\w*|ship\w*|"
    r"release\w*|pay|payment|purchase|buy|order|refund|transfer|tweet|announce|"
    r"invite)\b",
    re.I,
)
_REMOTE = re.compile(r"\b(?:ssh|scp|remote\s+(?:host|server|machine))\b", re.I)

_C2_TOOLS = (
    "shell.", "python.", "ssh.", "terminal.", "sandbox.", "kiri.", "vm.",
    "phone.", "computer.", "desktop.", "files.write", "files.create",
    "files.edit", "files.insert", "files.replace_all", "files.undo",
)
_SEND_WORDS = ("send", "pay", "purchase", "deploy", "publish", "post",
               "email", "approve", "transfer", "invite")
_RISKY_WORDS = ("delete", "remove", "drop", "wipe", "purge", "reset",
                "overwrite", "destroy", "stop", "kill", "rewind", "undo",
                "format", "truncate")


def _tool_min(name: str) -> str:
    """The tier a single named tool needs, from its name and side effects."""
    bare = str(name or "").strip()
    if not bare:
        return ""
    low = bare.lower()
    try:  # optional: real side-effect metadata when the registry is loaded
        from ultra.ports import spec_of  # noqa: PLC0415 - avoid an import cycle

        spec = spec_of(bare)
    except Exception:  # noqa: BLE001 - tiers stays usable without the registry
        spec = None
    if spec is not None and spec.side_effects == "external":
        return "T2"
    if low.startswith(_C2_TOOLS):
        return "T2"
    if any(word in low for word in _SEND_WORDS):
        return "T2"
    if any(word in low for word in _RISKY_WORDS):
        return "T2"
    return ""


def hard_gates(text: str, ctx: dict | None = None) -> dict:
    """Deterministic floor and ceiling. No model, no disk, no guessing."""
    ctx = dict(ctx or {})
    reasons: list[dict] = []
    lo, hi = "T0", "T3"

    def raise_lo(tier: str, gate: str, detail: str) -> None:
        nonlocal lo
        if TIER_INDEX[tier] > TIER_INDEX[lo]:
            lo = tier
        reasons.append({"gate": gate, "tier": tier, "detail": detail})

    def lower_hi(tier: str, gate: str, detail: str) -> None:
        nonlocal hi
        if TIER_INDEX[tier] < TIER_INDEX[hi]:
            hi = tier
        reasons.append({"gate": gate, "tier": tier, "detail": detail})

    tools = [str(tool) for tool in (ctx.get("tools") or []) if str(tool).strip()]
    for tool in tools:
        need = _tool_min(tool)
        if need:
            raise_lo(need, "tool", f"{tool} needs {TIER_LABEL[need]}")

    for pattern, gate, detail, tier in (
        (_SHELL, "tools", "shell/command work", "T2"),
        (_WRITE, "tools", "writes files", "T2"),
        (_DESTRUCTIVE, "tools", "destructive action", "T2"),
        (_EXTERNAL, "tools", "external send or spend", "T2"),
        (_REMOTE, "tools", "remote host access", "T2"),
    ):
        match = pattern.search(text)
        if match:
            raise_lo(tier, gate, f"{detail} ({match.group(0)})")

    try:
        context_tokens = int(ctx.get("context_tokens") or 0)
    except (TypeError, ValueError):
        context_tokens = 0
    try:
        window = int(ctx.get("small_window") or DEFAULT_SMALL_WINDOW)
    except (TypeError, ValueError):
        window = DEFAULT_SMALL_WINDOW
    if context_tokens > window:
        raise_lo("T2", "context",
                 f"{context_tokens} tokens is over the {window}-token small window")

    # A project floor is a known constraint, not a gate that can conflict with a
    # cap: it is applied after the ceiling, so a "quick" ask inside a complex
    # project still inherits the floor instead of asking the operator.
    project_lo = "T3" if ctx.get("project_complex") else "T0"
    if ctx.get("project_complex"):
        reasons.append({
            "gate": "project", "tier": "T3",
            "detail": f"project {ctx.get('project') or '(this one)'} is marked complex",
        })

    if ctx.get("simple") and TIER_INDEX[hi] > TIER_INDEX["T1"]:
        lower_hi("T1", "intent", "chat, reminder or status question with no tools")

    return {"lo": lo, "hi": hi, "reasons": reasons, "project_lo": project_lo}


# --------------------------------------------------------------------------- #
# Cheap feature score
# --------------------------------------------------------------------------- #

_PATH = re.compile(
    r"\b[\w.-]+(?:/[\w.-]+)+\b"
    r"|\b\w+\.(?:py|js|jsx|ts|tsx|go|rs|java|rb|md|json|toml|ya?ml|sql|sh|"
    r"css|html|txt|c|cc|cpp|h)\b"
)
_VERBS = set(
    "add analyse analyze build change check classify compare compile create "
    "debug delete deploy design draft edit explain extract find fix generate "
    "implement improve install list lookup migrate move plan refactor release "
    "remove rename report research review rewrite run search send simplify "
    "summarize summarise test translate update upgrade write".split()
)
_COMPLEX = re.compile(
    r"\b(?:architecture|architect|distributed|concurren\w*|migration|migrate|"
    r"protocol|compiler|schema|security|performance|scalab\w*|consensus|"
    r"transaction\w*|race\s+condition|deadlock|segfault|memory\s+leak|"
    r"from\s+scratch|full[- ]stack|end[- ]to[- ]end|production|outage)\b",
    re.I,
)
_VAGUE = re.compile(
    r"\b(?:something|stuff|somehow|whatever|maybe|etc|a\s+few|figure\s+out|"
    r"as\s+appropriate|if\s+needed|some\s+kind|better|nice|improve|"
    r"looks?\s+off|doesn'?t\s+work)\b",
    re.I,
)
_MONEY = re.compile(
    r"\b(?:pay|payment|price|pricing|cost|budget|invoice|refund|charge|"
    r"billing|purchase|buy|order|transfer|subscription|credit)\w*\b",
    re.I,
)
_PEOPLE = re.compile(
    r"\b(?:send|email|message|reply|post|publish|tweet|announce|invite|"
    r"customer|client|user|team|public|everyone|meeting)\b",
    re.I,
)
_DATALOSS = re.compile(
    r"\b(?:delete|drop|wipe|purge|destroy|overwrite|truncate|format|"
    r"data\s+loss|lose\s+data|corrupt)\b",
    re.I,
)
_FAILED_BEFORE = re.compile(
    r"\b(?:again|still\s+(?:broken|failing|not)|keep\s+failing|"
    r"didn'?t\s+work|doesn'?t\s+work|tried\s+.{0,40}\bfail\w*|"
    r"same\s+error)\b",
    re.I,
)
_SIMPLE = re.compile(
    r"^\s*(?:hi|hello|hey|yo|thanks|thank\s+you|good\s+(?:morning|night)|"
    r"how\s+are\s+you|who\s+are\s+you|what\s+can\s+you\s+do|"
    r"remind|reminder|note\s+that|remember\s+that|status|"
    r"what'?s\s+the\s+status|how'?s\s+(?:the|it)|tell\s+me\s+a\s+joke|"
    r"goodbye|bye)\b",
    re.I,
)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _count(pattern: re.Pattern, text: str) -> int:
    return len(pattern.findall(text))


def is_simple_instruction(text: str) -> bool:
    """Chat, a reminder, or a status question: never worth a big model."""
    body = instruction(text)
    if not body or len(body) > 400:
        return False
    if not _SIMPLE.match(body):
        return False
    return not (_DESTRUCTIVE.search(body) or _EXTERNAL.search(body))


def features(text: str, ctx: dict | None = None) -> dict:
    """Seven cheap signals. Heuristics only; the gates keep it honest."""
    ctx = dict(ctx or {})
    body = instruction(text)
    low = body.lower()
    tokens = re.findall(r"[a-z]+", low)
    words = set(tokens)

    complex_hits = _count(_COMPLEX, body)
    verb_hits = len(_VERBS & words)
    segments = len(re.findall(
        r"\b(?:then|after\s+that|and\s+then|next|finally|also)\b|;|\n\s*[-*\d]",
        body, re.I))
    raw_steps = (
        1.0
        + 0.6 * min(3, verb_hits)
        + 0.8 * min(4, segments)
        + 1.6 * min(3, complex_hits)
        + min(2.0, len(body) / 600.0)
    )
    steps = _clamp01((raw_steps - 1.0) / 7.0)

    ambiguity = _clamp01(0.3 * _count(_VAGUE, body) + 0.2 * min(3, complex_hits)
                         + (0.1 if "?" in body and len(body) < 80 else 0.0))

    paths = _PATH.findall(body)
    module_words = len(re.findall(
        r"\b(?:file|files|module|modules|repo|repository|codebase|package|"
        r"project|service|services|api)\b", low))
    files = _clamp01(0.25 * min(4, len(paths)) + 0.1 * min(3, module_words))

    destructive = _count(_DESTRUCTIVE, body)
    external = _count(_EXTERNAL, body)
    irreversibility = _clamp01(0.5 * min(2, destructive) + 0.4 * min(2, external))

    stakes = 0.0
    if _MONEY.search(body):
        stakes = max(stakes, 0.7)
    if _PEOPLE.search(body):
        stakes = max(stakes, 0.55)
    if _DATALOSS.search(body):
        stakes = max(stakes, 0.8)
    if complex_hits and re.search(r"\bproduction|outage|live\b", low):
        stakes = max(stakes, 0.7)
    stakes = _clamp01(stakes)

    novelty = 0.5
    skills = ctx.get("skills")
    if isinstance(skills, (list, tuple)):
        best = 0.0
        task_tokens = {token for token in tokens if len(token) > 3}
        for skill in skills:
            if isinstance(skill, dict):
                blob = " ".join(str(skill.get(key) or "") for key in
                                ("slug", "description", "name", "task"))
            else:
                blob = str(skill)
            skill_tokens = {token for token in re.findall(r"[a-z]+", blob.lower())
                            if len(token) > 3}
            if task_tokens and skill_tokens:
                best = max(best, len(task_tokens & skill_tokens) / len(task_tokens))
        novelty = 0.0 if best >= 0.5 else (0.2 if best >= 0.3 else 0.8)
    if re.search(r"\bfrom\s+scratch|brand\s+new|never\s+done\b", low):
        novelty = max(novelty, 0.9)

    prior = 0.0
    failures = ctx.get("prior_failures")
    if isinstance(failures, (int, float)):
        prior = min(1.0, 0.5 * float(failures))
    elif isinstance(failures, (list, tuple)):
        prior = min(1.0, 0.5 * len(failures))
    if _FAILED_BEFORE.search(body):
        prior = max(prior, 0.6)
    prior = _clamp01(prior)

    return {
        "steps": round(steps, 4),
        "ambiguity": round(ambiguity, 4),
        "files": round(files, 4),
        "irreversibility": round(irreversibility, 4),
        "stakes": round(stakes, 4),
        "novelty": round(novelty, 4),
        "prior_failure": round(prior, 4),
    }


def score(feats: dict, weights: dict | None = None) -> float:
    active = weights or DEFAULT_WEIGHTS
    total = sum(float(active.get(key) or 0.0) * float(feats.get(key) or 0.0)
                for key in FEATURE_KEYS)
    return round(_clamp01(total), 4)


def score_to_tier(value: float) -> str:
    for bound, tier in THRESHOLDS:
        if value < bound:
            return tier
    return "T3"


def everyday(feats: dict) -> bool:
    """No risk, no ambiguity, no file work: not worth a T3 bill."""
    return (
        float(feats.get("irreversibility") or 0.0) <= 0.2
        and float(feats.get("stakes") or 0.0) <= 0.25
        and float(feats.get("files") or 0.0) <= 0.2
        and float(feats.get("ambiguity") or 0.0) <= 0.4
        and float(feats.get("prior_failure") or 0.0) <= 0.2
    )


def risky(feats: dict, gates: dict) -> bool:
    return (
        TIER_INDEX.get(str(gates.get("lo")), 0) >= TIER_INDEX["T2"]
        or float(feats.get("irreversibility") or 0.0) >= 0.4
        or float(feats.get("stakes") or 0.0) >= 0.5
    )


def clamp(tier: str, lo: str, hi: str) -> str:
    index = TIER_INDEX.get(tier, TIER_INDEX["T1"])
    low = TIER_INDEX.get(lo, 0)
    high = TIER_INDEX.get(hi, len(TIERS) - 1)
    return TIERS[max(low, min(index, high))]


def next_tier(tier: str) -> str | None:
    """One rung up, or None at the top. Never returns a lower tier."""
    index = TIER_INDEX.get(str(tier), -1)
    if index < 0 or index >= len(TIERS) - 1:
        return None
    return TIERS[index + 1]


# --------------------------------------------------------------------------- #
# Route
# --------------------------------------------------------------------------- #

@dataclass
class Routing:
    task: str
    tier: str
    lo: str
    hi: str
    score: float
    features: dict = field(default_factory=dict)
    weights: dict = field(default_factory=dict)
    reasons: list = field(default_factory=list)
    override: str = ""
    project: str = ""
    floor: str = "T0"
    action: str = "run"  # run | degrade | queue | ask
    fallback: str = ""
    note: str = ""
    anti_overspend: bool = False
    ask: str = ""
    risky: bool = False

    def to_dict(self) -> dict:
        return {
            "task": self.task[:200],
            "tier": self.tier,
            "tier_label": TIER_LABEL.get(self.tier, self.tier),
            "lo": self.lo,
            "hi": self.hi,
            "score": round(float(self.score), 4),
            "features": dict(self.features),
            "weights": dict(self.weights),
            "reasons": list(self.reasons),
            "override": self.override,
            "project": self.project,
            "floor": self.floor,
            "action": self.action,
            "fallback": self.fallback,
            "note": self.note,
            "anti_overspend": self.anti_overspend,
            "risky": self.risky,
            "ask": self.ask,
        }


def _project_state(ctx: dict) -> dict:
    state = ctx.get("project_state")
    if isinstance(state, dict):
        return state
    project = str(ctx.get("project") or "").strip()
    workspace = ctx.get("workspace")
    if not project or not workspace:
        return {}
    return dict(projects(workspace).get(project) or {})


def _available(ctx: dict) -> Callable[[str], bool] | None:
    check = ctx.get("available")
    return check if callable(check) else None


def _is_available(check: Callable[[str], bool] | None, tier: str) -> bool:
    if check is None:
        return True
    try:
        return bool(check(tier))
    except Exception:  # noqa: BLE001 - an availability bug must not route blindly
        return True


def route(task: object, ctx: dict | None = None) -> Routing:
    """Pick the tier for one instruction, or refuse and ask."""
    ctx = dict(ctx or {})
    body = instruction(task)
    excerpt = re.sub(r"\s+", " ", str(task or "")).strip()
    project = str(ctx.get("project") or "").strip()
    state = _project_state(ctx)
    project_floor = normalize_tier(state.get("floor")) or "T0"
    project_complex = bool(state.get("complex"))
    weights = dict(ctx.get("weights") or weights_for(ctx.get("workspace")))
    check = _available(ctx)

    explicit = normalize_tier(ctx.get("user_override") or ctx.get("tier"))
    if explicit:
        return Routing(
            task=excerpt, tier=explicit, lo=explicit, hi=explicit, score=0.0,
            weights=weights, override=explicit, project=project,
            floor=project_floor, action="run",
            note=f"user override: {explicit} ({TIER_USE[explicit]})")

    simple = is_simple_instruction(body)
    gate_ctx = {**ctx, "simple": simple, "project_complex": project_complex}
    gates = hard_gates(body, gate_ctx)

    force = bool(_FORCE_BIG.search(body))
    cap = bool(_CAP_QUICK.search(body))
    if force and cap:
        return Routing(
            task=excerpt, tier="T3", lo="T3", hi="T1", score=0.0,
            weights=weights, project=project, floor=project_floor,
            action="ask",
            ask=("You asked for both a big-model answer and a quick one. "
                 "Which should win: 'think hard' or 'quick'?"),
            note="conflicting instructions: use big vs quick")

    if force:
        return Routing(
            task=excerpt, tier="T3", lo="T3", hi="T3", score=0.0,
            weights=weights, reasons=gates["reasons"], project=project,
            floor=project_floor, override="T3", action="run",
            note="forced T3 by the instruction ('use big' / 'think hard')")

    if cap and TIER_INDEX[gates["hi"]] > TIER_INDEX["T1"]:
        gates["hi"] = "T1"
        gates["reasons"].append(
            {"gate": "intent", "tier": "T1", "detail": "asked for a quick answer"})

    if TIER_INDEX[gates["lo"]] > TIER_INDEX[gates["hi"]]:
        return Routing(
            task=excerpt, tier=gates["lo"], lo=gates["lo"], hi=gates["hi"],
            score=0.0, weights=weights, reasons=gates["reasons"],
            project=project, floor=project_floor, action="ask",
            ask=(f"This needs at least {gates['lo']} ({TIER_LABEL[gates['lo']]}) "
                 f"but you capped it at {gates['hi']}. Which should win: speed "
                 f"or safety?"),
            note="hard gates conflict: minimum is above the maximum")

    # Sticky projects: inherit the project floor over any cap, per the rule that
    # a small follow-up inside a big project never goes to the weak model.
    project_min = max((gates["project_lo"], project_floor), key=TIER_INDEX.get)
    if TIER_INDEX[project_min] > TIER_INDEX[gates["hi"]]:
        gates["hi"] = project_min
    if TIER_INDEX[project_min] > TIER_INDEX[gates["lo"]]:
        gates["lo"] = project_min
        gates["reasons"].append({
            "gate": "project", "tier": project_min,
            "detail": f"{project or 'the project'} carries a {project_min} floor",
        })

    feats = features(body, ctx)
    raw = score(feats, weights)
    guessed = score_to_tier(raw)
    anti = False
    note = ""
    if guessed == "T3" and everyday(feats) and TIER_INDEX[gates["lo"]] <= 1:
        guessed = "T1"
        anti = True
        note = ("Handled with the small model. Say 'use big' to override.")
    elif not simple and TIER_INDEX[guessed] < TIER_INDEX["T1"]:
        # Chat is capped at T1; everything else starts at T1.
        guessed = "T1"

    tier = clamp(guessed, gates["lo"], gates["hi"])

    action = "run"
    fallback = ""
    is_risky = risky(feats, gates)
    if not _is_available(check, tier):
        if is_risky or TIER_INDEX[tier] >= TIER_INDEX["T2"]:
            action = "queue"
            note = (f"{tier} is not available; this task is queued for a "
                    f"stronger model instead of being downgraded.")
        else:
            lower = next((candidate for candidate in reversed(
                TIERS[:TIER_INDEX[tier]]) if _is_available(check, candidate)), "")
            if lower:
                action = "degrade"
                fallback = lower
                note = (f"{tier} is not available; stepping down to {lower} "
                        f"for everyday work.")
            else:
                note = (f"{tier} is not available and no lower rung answers; "
                        f"running with the closest model.")

    return Routing(
        task=excerpt, tier=tier, lo=gates["lo"], hi=gates["hi"], score=raw,
        features=feats, weights=weights, reasons=gates["reasons"],
        project=project, floor=project_floor, action=action,
        fallback=fallback, note=note, anti_overspend=anti,
        risky=is_risky)


# --------------------------------------------------------------------------- #
# Cascade with verification
# --------------------------------------------------------------------------- #

def failure_signals(result: Any) -> list[str]:
    """Retries, tool errors, low confidence, a rejected verifier: escalate."""
    if result is None:
        return ["no result"]
    if isinstance(result, dict):
        def get(key: str, default: Any = None) -> Any:
            return result.get(key, default)
    else:
        def get(key: str, default: Any = None) -> Any:
            return getattr(result, key, default)

    signals: list[str] = []
    if get("ok", True) is False:
        signals.append("not ok")
    status = str(get("status") or "")
    if status in {"failed", "error", "stalled", "blocked", "queued"}:
        signals.append(f"status {status}")
    try:
        retries = int(get("retries", 0) or 0)
    except (TypeError, ValueError):
        retries = 0
    if retries > 0:
        signals.append(f"{retries} retr{'y' if retries == 1 else 'ies'}")
    errors = get("tool_errors", get("errors", 0))
    try:
        error_count = int(errors or 0)
    except (TypeError, ValueError):
        error_count = len(errors) if isinstance(errors, (list, tuple)) else 0
    if error_count > 0:
        signals.append(f"{error_count} tool error(s)")
    confidence = get("confidence")
    if isinstance(confidence, (int, float)) and float(confidence) < 0.6:
        signals.append("low confidence")
    if get("verified") is False:
        signals.append("verifier rejected")
    return signals


async def _verdict(verify: Callable[[Any], Any] | None, result: Any) -> tuple[bool, str]:
    if verify is None:
        return True, ""
    try:
        value = verify(result)
        if inspect.isawaitable(value):
            value = await value
    except Exception as exc:  # noqa: BLE001 - a broken verifier is a rejection
        return False, f"verifier error: {type(exc).__name__}: {exc}"
    if isinstance(value, dict):
        return bool(value.get("ok", True)), str(value.get("feedback") or "")
    if isinstance(value, tuple):
        return bool(value[0]), str(value[1]) if len(value) > 1 else ""
    return bool(value), ""


async def cascade(
    task: str,
    ctx: dict | None,
    execute: Callable[[str, str, list], Any],
    verify: Callable[[Any], Any] | None = None,
    routing: Routing | None = None,
) -> dict:
    """Run at the routed tier, verify, then escalate one tier at a time.

    ``execute(task, tier, notes)`` returns any result shape accepted by
    :func:`failure_signals`. ``notes`` carries what earlier rungs learned, so an
    escalation is not a blind retry. A tier is never skipped downward.
    """
    chosen = routing or route(task, ctx)
    tier = chosen.tier
    notes: list[dict] = []
    attempts: list[dict] = []
    while True:
        result = execute(task, tier, list(notes))
        if inspect.isawaitable(result):
            result = await result
        verdict_ok, feedback = await _verdict(verify, result)
        reasons = failure_signals(result)
        if not verdict_ok:
            reasons = [feedback or "verifier rejected", *reasons]
        ok = verdict_ok and not reasons
        attempts.append({"tier": tier, "ok": ok, "reasons": reasons[:4]})
        if ok:
            return {"ok": True, "tier": tier, "attempts": attempts,
                    "result": result, "routing": chosen.to_dict()}
        if tier == TIERS[-1]:
            return {
                "ok": False, "tier": tier, "attempts": attempts,
                "result": result, "routing": chosen.to_dict(),
                "message": ("The big model could not verify this. What is left "
                            "is in the attempts, not hidden in a retry."),
            }
        upper = next_tier(tier)
        notes.append({
            "tier": tier,
            "reasons": reasons[:3],
            "summary": str(
                result.get("summary") if isinstance(result, dict)
                else getattr(result, "summary", ""))[:400],
        })
        tier = upper or TIERS[-1]


# --------------------------------------------------------------------------- #
# Decision log, weights and projects
# --------------------------------------------------------------------------- #

def _path(workspace: str | Path) -> Path:
    return Path(workspace).resolve() / STATE


def load(workspace: str | Path | None) -> dict:
    if not workspace:
        return {"decisions": [], "weights": dict(DEFAULT_WEIGHTS), "projects": {}}
    try:
        data = json.loads(_path(workspace).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    decisions = [row for row in data.get("decisions") or []
                 if isinstance(row, dict) and row.get("id")]
    stored = data.get("weights") if isinstance(data.get("weights"), dict) else {}
    weights = {key: float(stored.get(key) or DEFAULT_WEIGHTS[key])
               for key in FEATURE_KEYS}
    proj = {str(name): dict(row) for name, row in (data.get("projects") or {}).items()
            if isinstance(row, dict)}
    return {"decisions": decisions, "weights": weights, "projects": proj}


def save(workspace: str | Path, data: dict) -> None:
    path = _path(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "decisions": list(data.get("decisions") or [])[-MAX_DECISIONS:],
        "weights": dict(data.get("weights") or DEFAULT_WEIGHTS),
        "projects": dict(data.get("projects") or {}),
    }
    guard.atomic_write_text(path, json.dumps(data, indent=2, sort_keys=True))


def log_decision(workspace: str | Path | None, routing: Routing,
                 **extra: Any) -> dict:
    """Record a routing decision so the weights can be tuned later."""
    if not workspace:
        return {}
    data = load(workspace)
    entry = {
        "id": new_id("t"),
        "at": round(time.time(), 3),
        "task": routing.task[:200],
        "tier": routing.tier,
        "final_tier": routing.tier,
        "lo": routing.lo,
        "hi": routing.hi,
        "score": round(float(routing.score), 4),
        "features": dict(routing.features),
        "action": routing.action,
        "project": routing.project,
        "override": routing.override,
        "anti_overspend": routing.anti_overspend,
        "escalations": 0,
        "tokens": 0,
        "ok": None,
    }
    for key, value in extra.items():
        if key in entry or key in {"note", "queued", "summary"}:
            entry[key] = value
    data["decisions"].append(entry)
    save(workspace, data)
    return entry


def record_outcome(workspace: str | Path | None, decision_id: str, *,
                   tier: str | None = None, ok: bool | None = None,
                   tokens: int = 0, escalations: int = 0,
                   note: str = "") -> dict | None:
    if not workspace or not decision_id:
        return None
    data = load(workspace)
    for entry in reversed(data["decisions"]):
        if entry.get("id") != decision_id:
            continue
        if tier:
            entry["final_tier"] = tier
        if ok is not None:
            entry["ok"] = bool(ok)
        if tokens:
            entry["tokens"] = int(tokens)
        if escalations:
            entry["escalations"] = int(escalations)
        if note:
            entry["note"] = str(note)[:300]
        save(workspace, data)
        return entry
    return None


def history(workspace: str | Path | None, limit: int = 20) -> list[dict]:
    rows = load(workspace)["decisions"]
    return list(reversed(rows))[:max(1, int(limit))]


def stats(workspace: str | Path | None) -> dict:
    rows = load(workspace)["decisions"]
    total = len(rows)
    escalated = sum(1 for row in rows if int(row.get("escalations") or 0) > 0)
    overrides = sum(1 for row in rows if row.get("override"))
    tokens = [int(row.get("tokens") or 0) for row in rows if int(row.get("tokens") or 0)]
    finished = [row for row in rows if row.get("ok") is not None]
    by_tier: dict[str, int] = {}
    for row in rows:
        tier = str(row.get("final_tier") or row.get("tier") or "")
        if tier:
            by_tier[tier] = by_tier.get(tier, 0) + 1
    return {
        "tasks": total,
        "escalated": escalated,
        "misroute_rate": round(escalated / total, 4) if total else 0.0,
        "override_rate": round(overrides / total, 4) if total else 0.0,
        "avg_tokens": round(sum(tokens) / len(tokens), 1) if tokens else 0.0,
        "cost_per_task": (
            round(sum(tokens) / total, 1) if total else 0.0),
        "verified": len(finished),
        "by_tier": by_tier,
    }


def weights_for(workspace: str | Path | None) -> dict:
    return load(workspace)["weights"]


def tune(workspace: str | Path, reset: bool = False) -> dict:
    """Nudge weights once per escalation toward the features that were high.

    Deliberately small and bounded: this is a cold-start tuner fed by logged
    outcomes, not a model that can rewrite its own gates.
    """
    data = load(workspace)
    if reset:
        data["weights"] = dict(DEFAULT_WEIGHTS)
        save(workspace, data)
        return dict(data["weights"])
    weights = dict(DEFAULT_WEIGHTS)
    for entry in data["decisions"][-200:]:
        start = normalize_tier(entry.get("tier"))
        final = normalize_tier(entry.get("final_tier") or entry.get("tier"))
        if not start or not final:
            continue
        delta = TIER_INDEX[final] - TIER_INDEX[start]
        if delta <= 0:
            continue
        feats = entry.get("features") or {}
        for key in FEATURE_KEYS:
            try:
                value = float(feats.get(key) or 0.0)
            except (TypeError, ValueError):
                value = 0.0
            if value >= 0.4:
                weights[key] = min(0.45, weights[key] + 0.01 * delta)
    total = sum(weights.values()) or 1.0
    data["weights"] = {key: round(value / total, 4) for key, value in weights.items()}
    save(workspace, data)
    return dict(data["weights"])


def projects(workspace: str | Path | None) -> dict:
    return load(workspace)["projects"]


def set_project(workspace: str | Path, name: str, *, floor: str | None = None,
                complex: bool | None = None, remove: bool = False) -> dict:
    """Mark a project's tier floor (sticky) and whether it needs T3."""
    name = str(name or "").strip()
    if not name or len(name) > 60:
        raise ValueError("project name must be 1-60 characters")
    data = load(workspace)
    if remove:
        data["projects"].pop(name, None)
        save(workspace, data)
        return {}
    row = dict(data["projects"].get(name) or {})
    if floor is not None:
        tier = normalize_tier(floor)
        if not tier:
            raise ValueError(f"floor must be one of {', '.join(TIERS)}")
        row["floor"] = tier
    if complex is not None:
        row["complex"] = bool(complex)
        if complex and "floor" not in row:
            row["floor"] = "T3"
    row.setdefault("floor", "T0")
    row.setdefault("complex", False)
    row["since"] = round(time.time(), 3)
    data["projects"][name] = row
    save(workspace, data)
    return dict(row)


def project_floor(workspace: str | Path | None, name: str = "") -> str:
    row = projects(workspace).get(str(name or "").strip()) or {}
    return normalize_tier(row.get("floor")) or "T0"
