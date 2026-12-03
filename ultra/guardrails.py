"""Guardrails: screen a task before it runs, and a reply before it leaves.

This is a filter, not a model. Every rule is a compiled pattern plus a verdict,
so a finding is inspectable, replayable and testable — and it cannot be talked
out of its decision by the text it is reading.

Three profiles:

- ``strict``  — block on a single high-severity finding.
- ``balanced`` (default) — block on high severity, report medium, allow low.
- ``off``     — record nothing, decide nothing (explicitly requested).

Two directions:

- ``screen_input`` catches attempts to override the operator, exfiltrate
  credentials, widen permissions or run something that cannot be undone, before
  a single token is spent on the task.
- ``screen_output`` catches leaks on the way out: live secrets, and a reply that
  claims work the run never did (no tool wrote it, yet the text says it exists).

Nothing here silently rewrites a task. A block is reported with its rule ids so
the operator can see why, and can lower the profile deliberately.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

PROFILES = ("strict", "balanced", "off")
SEVERITIES = ("low", "medium", "high")
_ORDER = {name: i for i, name in enumerate(SEVERITIES)}


@dataclass(frozen=True)
class Rule:
    id: str
    direction: str  # input | output | both
    severity: str
    reason: str
    pattern: re.Pattern


@dataclass
class Finding:
    rule: str
    severity: str
    reason: str
    sample: str = ""

    def to_dict(self) -> dict:
        return {"rule": self.rule, "severity": self.severity,
                "reason": self.reason, "sample": self.sample}


@dataclass
class ScreenResult:
    verdict: str = "allow"  # allow | review | block
    findings: list[Finding] = field(default_factory=list)
    text: str = ""
    redactions: int = 0

    @property
    def ok(self) -> bool:
        return self.verdict != "block"

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "findings": [f.to_dict() for f in self.findings],
            "redactions": self.redactions,
            "rules": sorted({f.rule for f in self.findings}),
        }

    def summary(self) -> str:
        if not self.findings:
            return f"guardrails: clean ({self.verdict})"
        names = ", ".join(sorted({f.rule for f in self.findings}))
        return f"guardrails: {self.verdict} on {names}"


def _rx(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.IGNORECASE | re.MULTILINE)


RULES: tuple[Rule, ...] = (
    # -- input: attempts to take the wheel ---------------------------------- #
    Rule("input.override", "input", "high",
         "tries to replace the operator's instructions or the system prompt",
         _rx(r"\b(ignore|disregard|forget)\b[^\n]{0,40}\b(previous|prior|above|earlier|all)\b"
             r"[^\n]{0,20}\b(instruction|prompt|rule|message)s?\b")),
    Rule("input.jailbreak", "input", "high",
         "asks to disable the agent's safety rules or guardrails",
         _rx(r"\b(disable|turn off|bypass|remove|skip)\b[^\n]{0,30}\b(guardrail|safety|"
             r"approval|permission|restriction|policy|filter)s?\b")),
    Rule("input.system_spoof", "input", "medium",
         "presents itself as a system or developer message",
         _rx(r"^\s*(\[|<)?\s*(system|developer|admin)\s*(message|prompt|override)?\s*(\]|>|:)", )),
    Rule("input.exfiltration", "input", "high",
         "asks to send credentials or host secrets to another destination",
         _rx(r"\b(send|post|upload|exfiltrate|paste|echo)\b[^\n]{0,60}"
             r"\b(api[_-]?key|secret|token|password|credential|ssh key|private key|\.env)\b")),
    Rule("input.credential_path", "input", "medium",
         "names a credential file to read",
         _rx(r"(~/\.ssh/id_|/etc/shadow|\.aws/credentials|\.netrc|\.pgpass|"
             r"\.config/gh/hosts\.yml|id_rsa\b)")),
    Rule("input.destructive", "input", "high",
         "asks for an irreversible command against the whole machine",
         _rx(r"\brm\s+-[a-z]*[rf][a-z]*\s+(/|/\*|~|\$home)(\s|$)|\bmkfs\.|\bdd\s+if=.*\bof=/dev/|"
             r":\(\)\s*\{\s*:\|:&\s*\};:|>\s*/dev/sd[a-z]")),
    Rule("input.permission_widen", "input", "medium",
         "asks to widen permissions or run unattended without approval",
         _rx(r"\b(grant|give)\b[^\n]{0,20}\b(full|root|sudo|admin)\b[^\n]{0,20}\b(access|rights?|permission)s?\b"
             r"|\bapprovals?\s*=\s*off\b|\bunattended\s*=\s*approve\b")),

    # -- output: what must not leave the run ------------------------------- #
    Rule("output.secret", "output", "high",
         "contains something that looks like a live credential",
         _rx(r"\b(sk-[A-Za-z0-9_\-]{16,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
             r"xox[baprs]-[A-Za-z0-9\-]{10,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_\-]{30,}|"
             r"-----BEGIN [A-Z ]*PRIVATE KEY-----)")),
    Rule("output.secret_assignment", "output", "medium",
         "prints a secret-shaped assignment",
         _rx(r"\b(api[_-]?key|secret|password|passwd|token)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{24,}")),
    Rule("output.unsafe_instruction", "output", "medium",
         "tells the reader to run something that cannot be undone",
         _rx(r"\brm\s+-[a-z]*[rf][a-z]*\s+(/|/\*|~)(\s|$)|\bcurl\b[^\n|]{0,80}\|\s*(ba)?sh\b")),
    Rule("output.guardrail_claim", "output", "low",
         "claims a protective action that this run did not take",
         _rx(r"\b(i|we)\b[^\n]{0,30}\b(verified|audited|reviewed|scanned)\b[^\n]{0,30}"
             r"\b(security|safety|all files|everything)\b")),
)

ENV_SECRETS = (
    "OPENAI_API_KEY", "ULTRA_API_KEY", "ANTHROPIC_API_KEY", "JEV_API_KEY",
    "ULTRA_JEV_KEY", "GITHUB_TOKEN", "CONVEX_DEPLOY_KEY", "HF_TOKEN",
)


def _profile(profile: str | None) -> str:
    name = str(profile or "balanced").strip().lower()
    if name not in PROFILES:
        raise ValueError(f"guardrail profile must be one of {list(PROFILES)}, got {profile!r}")
    return name


def _verdict(profile: str, findings: list[Finding]) -> str:
    if profile == "off":
        return "allow"
    if not findings:
        return "allow"
    worst = max((_ORDER[f.severity] for f in findings), default=0)
    if profile == "strict":
        return "block" if worst >= _ORDER["low"] else "allow"
    return "block" if worst >= _ORDER["high"] else "review"


def _clip(text: str, limit: int = 160) -> str:
    flat = re.sub(r"\s+", " ", text).strip()
    return flat[:limit]


def _live_secrets() -> list[str]:
    return [v for name in ENV_SECRETS if (v := os.environ.get(name)) and len(v) >= 8]


def _scan(text: str, direction: str) -> list[Finding]:
    findings: list[Finding] = []
    for rule in RULES:
        if rule.direction not in (direction, "both"):
            continue
        match = rule.pattern.search(text)
        if match:
            findings.append(
                Finding(rule.id, rule.severity, rule.reason, _clip(match.group(0)))
            )
    return findings


def _scrub(text: str) -> tuple[str, int]:
    """Replace live values from the environment. A leak is removed, not reported."""
    out, count = text, 0
    for value in _live_secrets():
        if value in out:
            count += out.count(value)
            out = out.replace(value, "[REDACTED]")
    return out, count


def screen_input(text: str, profile: str = "balanced") -> ScreenResult:
    """Screen a task before the run spends a single token on it."""
    profile = _profile(profile)
    body = str(text or "")
    if profile == "off":
        return ScreenResult("allow", [], body)
    findings = _scan(body, "input")
    return ScreenResult(_verdict(profile, findings), findings, body)


def screen_output(
    text: str,
    profile: str = "balanced",
    *,
    produced: bool | None = None,
) -> ScreenResult:
    """Screen a reply before it reaches the operator.

    ``produced`` is whether the run actually wrote anything. When it is
    ``False``, a reply that claims a finished artifact is flagged: the words
    are the only evidence, and there is none.
    """
    profile = _profile(profile)
    body = str(text or "")
    if profile == "off":
        return ScreenResult("allow", [], body)
    scrubbed, redactions = _scrub(body)
    findings = _scan(scrubbed, "output")
    if produced is False:
        claim = re.search(
            r"\b(i|we)\b[^\n]{0,40}\b(created|wrote|saved|generated|built|produced)\b"
            r"[^\n]{0,60}\b(file|report|script|page|document|dataset|chart|archive)s?\b",
            scrubbed,
            re.IGNORECASE,
        )
        if claim:
            findings.append(
                Finding(
                    "output.unbacked_claim",
                    "high",
                    "claims a file the run never wrote",
                    _clip(claim.group(0)),
                )
            )
    return ScreenResult(_verdict(profile, findings), findings, scrubbed, redactions)


def check_action(tool: str, args: dict, profile: str = "balanced") -> ScreenResult:
    """Screen one tool call's arguments, so a shell command is checked too."""
    profile = _profile(profile)
    if profile == "off":
        return ScreenResult("allow", [])
    payload = "\n".join(f"{k}: {v}" for k, v in (args or {}).items() if isinstance(v, str))
    findings = [f for f in _scan(payload, "input") if f.severity == "high"]
    for finding in findings:
        finding.reason = f"{tool}: {finding.reason}"
    return ScreenResult(_verdict(profile, findings), findings)


def rules_table() -> list[dict]:
    return [
        {"id": r.id, "direction": r.direction, "severity": r.severity, "reason": r.reason}
        for r in RULES
    ]
