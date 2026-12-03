"""Provider watchdog: classify model failures and remember when each may return.

Every model call that can fail goes through :func:`call`. A failure is turned
into a small state machine per provider:

``ok``           usable now
``rate_limited`` short backoff, or the provider's own Retry-After
``exhausted``    quota/credit is gone; wait for the renewal time, then probe
``due``          renewal passed, a one-token probe decides whether it is back
``auth``         the key is wrong or unset; only an operator can fix it
``down``         network or server failure; exponential backoff with jitter

The state lives in ``.ultra/providers.json`` next to the provider rows, so it
is inspectable and survives restarts. No credential value is ever stored: a
row names an environment variable.
"""

from __future__ import annotations

import email.utils
import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

from ultra import guard

STATE = ".ultra/providers.json"
TIERS = ("strong", "cheap", "alt", "local")
STATES = ("ok", "rate_limited", "exhausted", "due", "auth", "down")
BACKOFF_BASE = 15.0
BACKOFF_CAP = 3600.0
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,39}$")
ENV_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
SECRET_RE = re.compile(r"(sk-[A-Za-z0-9_-]{10,}|Bearer\s+[A-Za-z0-9._-]{10,})", re.I)


class ProviderUnavailable(RuntimeError):
    """The provider cannot be called now; the row says why and until when."""

    def __init__(self, provider: str, row: dict, cause: BaseException | None = None):
        self.provider = provider
        self.state = str(row.get("state") or "down")
        self.row = row
        detail = str(row.get("last_error") or "").strip()
        text = f"{provider} is {self.state}"
        if row.get("retry_in_s"):
            text += f" (retry in {row['retry_in_s']}s)"
        if detail:
            text += f": {detail}"
        super().__init__(text)
        if cause is not None:
            self.__cause__ = cause


@dataclass
class Failure:
    kind: str
    status: int = 0
    retry_after_s: float = 0.0
    renews_at: float = 0.0
    detail: str = ""


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #

def _scrub(text: str) -> str:
    return SECRET_RE.sub("***", str(text))[:300]


def _header(headers, name: str) -> str:
    if not headers:
        return ""
    try:
        for key in headers:
            if str(key).lower() == name:
                return str(headers[key] or "")
    except Exception:  # noqa: BLE001 - malformed headers are simply absent
        return ""
    return ""


def _seconds(value: str, now: float) -> float:
    value = str(value or "").strip()
    if not value:
        return 0.0
    try:
        number = float(value)
    except ValueError:
        try:
            when = email.utils.parsedate_to_datetime(value).timestamp()
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, when - now)
    if number > 1_000_000_000:  # an epoch, not a duration
        return max(0.0, number - now)
    return max(0.0, min(number, 86_400.0))


def _renewal(body: str, headers, now: float) -> float:
    for key in ("x-ratelimit-reset-requests", "x-ratelimit-reset-tokens",
                "x-ratelimit-reset", "retry-after"):
        left = _seconds(_header(headers, key), now)
        if left:
            return now + left
    match = re.search(
        r"(?:renew|reset|available|try again)[^.\n]{0,24}?(?:in|after)\s+"
        r"(\d+(?:\.\d+)?)\s*(second|sec|s|minute|min|m|hour|h|day|d|month)s?",
        body, re.I)
    if match:
        amount = float(match.group(1))
        unit = match.group(2).lower()
        factor = {"s": 1, "m": 60, "h": 3600, "d": 86400}.get(unit[:1], 1)
        if unit.startswith("month"):
            return now + 30 * 86400
        return now + amount * factor
    if re.search(r"\b(monthly|per month|this month)\b", body, re.I):
        return now + 30 * 86400
    # A daily quota without a stated renewal: try again in a day, not in a
    # minute. Probing sooner would just burn the next allowance.
    return now + 86400


def classify(exc: BaseException, now: float | None = None) -> Failure:
    """Turn an exception (or its message) into a retry decision."""
    now = time.time() if now is None else float(now)
    status = 0
    for attr in ("status", "code", "status_code"):
        raw = getattr(exc, attr, None)
        if isinstance(raw, int) and 100 <= raw <= 599:
            status = raw
            break
    text = _scrub(str(exc) or type(exc).__name__)
    if not status:
        match = re.search(r"\bHTTP (\d{3})\b", text)
        if match:
            status = int(match.group(1))
    headers = getattr(exc, "headers", None)
    body = f"{text} {getattr(exc, 'body', '')}".strip().lower()
    retry_after = _seconds(_header(headers, "retry-after"), now)

    if status in {401, 403} or any(word in body for word in (
            "invalid api key", "incorrect api key", "unauthorized",
            "authentication", "permission denied", "invalid_api_key")):
        return Failure("auth", status, detail=text)

    if status == 402 or any(word in body for word in (
            "insufficient_quota", "exceeded your current quota", "quota_exceeded",
            "quota exceeded", "credit", "billing", "payment required",
            "out of credits", "insufficient funds")):
        return Failure("exhausted", status, renews_at=_renewal(body, headers, now),
                       detail=text)

    if any(word in body for word in ("overloaded", "temporarily unavailable", "capacity")):
        return Failure("overloaded", status or 503,
                       retry_after_s=retry_after, detail=text)

    if status == 429 or any(word in body for word in (
            "rate limit", "rate_limit", "too many requests", "requests per")):
        return Failure("rate_limited", status or 429,
                       retry_after_s=retry_after, detail=text)

    name = type(exc).__name__.lower()
    if status >= 500 or "timeout" in name or "timeout" in body or any(
            word in body for word in ("connection refused", "connection reset",
                                      "network", "unreachable", "getaddrinfo",
                                      "ssl", "certificate")):
        return Failure("down", status, retry_after_s=retry_after, detail=text)

    return Failure("down", status, retry_after_s=retry_after, detail=text)


def backoff(failures: int, *, base: float = BACKOFF_BASE,
            cap: float = BACKOFF_CAP, rng: random.Random | None = None) -> float:
    """Exponential backoff with jitter: the cap applies before jitter."""
    rng = rng or random
    raw = min(cap, base * (2 ** max(0, int(failures) - 1)))
    return round(raw * (0.5 + 0.5 * rng.random()), 3)


# --------------------------------------------------------------------------- #
# Store
# --------------------------------------------------------------------------- #

def _path(workspace: str | Path) -> Path:
    return Path(workspace).resolve() / STATE


def _blank_state() -> dict:
    return {"state": "ok", "since": 0.0, "failures": 0, "until": 0.0,
            "renews_at": 0.0, "last_error": "", "last_kind": "", "last_ok": 0.0}


def load(workspace: str | Path) -> dict:
    """Read the store; a corrupt file is treated as empty, never fatal."""
    path = _path(workspace)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    providers = [row for row in data.get("providers") or []
                 if isinstance(row, dict) and row.get("name")]
    states = {str(k): v for k, v in (data.get("states") or {}).items()
              if isinstance(v, dict)}
    mode = data.get("mode") if isinstance(data.get("mode"), dict) else {
        "tier": "strong", "since": 0.0, "reason": ""}
    return {"providers": providers, "states": states, "mode": mode}


def save(workspace: str | Path, data: dict) -> None:
    path = _path(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    guard.atomic_write_text(path, json.dumps(data, indent=2, sort_keys=True))


def schedule_renewal(workspace: str | Path, name: str, renews_at: float) -> None:
    """Add (or replace) a one-shot job that probes this provider at renewal.

    The scheduler has no daemon by design, so this only records the wake-up;
    ``schedule.tick`` (or cron) is what runs it.
    """
    path = Path(workspace).resolve() / ".ultra" / "schedule.json"
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        rows = []
    if not isinstance(rows, list):
        rows = []
    rows = [row for row in rows if isinstance(row, dict)]
    ident = f"watchdog-{name}"
    rows = [row for row in rows if row.get("id") != ident]
    if len(rows) >= 64:
        return
    rows.append({"id": ident, "tool": "watchdog.tick", "args": {},
                 "every_s": None, "at": None,
                 "next_run": float(renews_at), "last_run": None, "runs": 0})
    guard.atomic_write_text(path, json.dumps(rows, indent=2))


def register(workspace: str | Path, *, name: str, tier: str = "strong",
             model: str = "", base_url: str = "", key_env: str = "",
             note: str = "") -> dict:
    """Add or update a provider row. Literal credentials are not accepted."""
    name = str(name or "").strip()
    if not NAME_RE.match(name):
        raise ValueError("name must match [A-Za-z0-9][A-Za-z0-9._-]{0,39}")
    tier = str(tier or "strong").strip().lower()
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {', '.join(TIERS)}")
    key_env = str(key_env or "").strip()
    if key_env and not ENV_RE.match(key_env):
        raise ValueError("key_env must be an environment variable name")
    base_url = str(base_url or "").strip().rstrip("/")
    if base_url and not base_url.startswith(("http://", "https://")):
        raise ValueError("base_url must start with http:// or https://")
    data = load(workspace)
    row = {"name": name, "tier": tier, "model": str(model or "").strip(),
           "base_url": base_url, "key_env": key_env, "note": str(note or "")[:200]}
    data["providers"] = [item for item in data["providers"] if item.get("name") != name]
    data["providers"].append(row)
    save(workspace, data)
    return row


def remove(workspace: str | Path, name: str) -> bool:
    data = load(workspace)
    before = len(data["providers"])
    data["providers"] = [row for row in data["providers"] if row.get("name") != name]
    data["states"].pop(name, None)
    save(workspace, data)
    return len(data["providers"]) != before


def rows(workspace: str | Path) -> list[dict]:
    return load(workspace)["providers"]


def _effective(raw: dict, now: float) -> str:
    state = str(raw.get("state") or "ok")
    if state in {"rate_limited", "down"} and float(raw.get("until") or 0) <= now:
        return "ok"
    if state == "exhausted" and float(raw.get("renews_at") or 0) <= now:
        return "due"
    return state


def state(workspace: str | Path, name: str, now: float | None = None) -> dict:
    """The current state, with elapsed timers applied (no write)."""
    now = time.time() if now is None else float(now)
    raw = load(workspace)["states"].get(str(name)) or _blank_state()
    current = _effective(raw, now)
    row = dict(raw)
    row["state"] = current
    row["available"] = current == "ok"
    row["probe_due"] = current == "due"
    row["retry_in_s"] = 0
    if current in {"rate_limited", "down"}:
        row["retry_in_s"] = round(max(0.0, float(raw.get("until") or 0) - now), 1)
    if current == "due":
        row["retry_in_s"] = 0
    if current == "exhausted":
        row["retry_in_s"] = round(max(0.0, float(raw.get("renews_at") or 0) - now), 1)
    return row


def statuses(workspace: str | Path, now: float | None = None) -> list[dict]:
    now = time.time() if now is None else float(now)
    data = load(workspace)
    seen: set[str] = set()
    out: list[dict] = []
    for provider in data["providers"]:
        name = str(provider["name"])
        seen.add(name)
        item = dict(provider)
        item.update(state(workspace, name, now))
        out.append(item)
    for name in sorted(data["states"]):
        if name in seen:
            continue
        item = {"name": name, "tier": "strong", "model": "", "base_url": "",
                "key_env": "", "note": "observed by the watchdog"}
        item.update(state(workspace, name, now))
        out.append(item)
    return out


def note_success(workspace: str | Path, name: str, now: float | None = None) -> dict:
    now = time.time() if now is None else float(now)
    data = load(workspace)
    data["states"][str(name)] = {
        **_blank_state(), "state": "ok", "since": now, "last_ok": now}
    save(workspace, data)
    return state(workspace, name, now)


def note_failure(workspace: str | Path, name: str, exc: BaseException,
                 now: float | None = None, rng: random.Random | None = None) -> dict:
    now = time.time() if now is None else float(now)
    data = load(workspace)
    previous = data["states"].get(str(name)) or _blank_state()
    failures = int(previous.get("failures") or 0) + 1
    failure = classify(exc, now)
    row = {**_blank_state(), "since": now, "failures": failures,
           "last_kind": failure.kind, "last_error": _scrub(failure.detail)}
    if failure.kind == "exhausted":
        row["state"] = "exhausted"
        row["renews_at"] = failure.renews_at or (now + 86400)
    elif failure.kind == "rate_limited":
        row["state"] = "rate_limited"
        row["until"] = now + (failure.retry_after_s or backoff(failures, rng=rng))
    elif failure.kind == "auth":
        row["state"] = "auth"
    else:
        row["state"] = "down"
        row["until"] = now + (failure.retry_after_s or backoff(failures, rng=rng))
    data["states"][str(name)] = row
    save(workspace, data)
    if row["state"] == "exhausted":
        schedule_renewal(workspace, str(name), row["renews_at"])
    return state(workspace, name, now)


async def call(workspace: str | Path, name: str, invoke, *, now: float | None = None):
    """Run one model call under the watchdog.

    A provider that is not ``ok`` is not called at all. On failure the state is
    recorded and :class:`ProviderUnavailable` is raised, so the caller can move
    to the next rung of the ladder.
    """
    before = state(workspace, name, now)
    if before["state"] != "ok":
        raise ProviderUnavailable(name, before)
    try:
        result = await invoke()
    except ProviderUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 - every failure is a state transition
        after = note_failure(workspace, name, exc, now)
        raise ProviderUnavailable(name, after, exc) from exc
    if before["state"] != "ok" or int(before.get("failures") or 0):
        note_success(workspace, name, now)
    return result
