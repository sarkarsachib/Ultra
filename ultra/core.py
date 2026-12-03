"""Ultra kernel primitives: events, durable log, sessions, budgets, retries.

Zero third-party dependencies. Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def now() -> float:
    return time.time()


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(obj: Any) -> str:
    return hashlib.sha256(_canon(obj).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Session identity
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SessionKey:
    """Uniform identity across every surface: cli, api, mcp, cron, subagent."""

    agent: str = "main"
    surface: str = "cli"
    channel: str = "local"
    scope: str = "dm"

    def __str__(self) -> str:
        return f"{self.agent}:{self.surface}:{self.channel}:{self.scope}"

    @classmethod
    def parse(cls, value: str) -> "SessionKey":
        parts = value.split(":")
        while len(parts) < 4:
            parts.append("dm" if len(parts) == 3 else "local")
        return cls(*parts[:4])


# --------------------------------------------------------------------------- #
# Events
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Event:
    session: str
    seq: int
    kind: str
    payload: dict
    prev_hash: str
    hash: str
    ts: float

    @staticmethod
    def make(
        session: str, seq: int, kind: str, payload: dict, prev_hash: str, ts: float | None = None
    ) -> "Event":
        ts = now() if ts is None else ts
        body = {
            "session": session,
            "seq": seq,
            "kind": kind,
            "payload": payload,
            "prev_hash": prev_hash,
            "ts": round(ts, 6),
        }
        return Event(
            session=session,
            seq=seq,
            kind=kind,
            payload=payload,
            prev_hash=prev_hash,
            hash=digest(body),
            ts=ts,
        )

    def to_dict(self) -> dict:
        return {
            "session": self.session,
            "seq": self.seq,
            "kind": self.kind,
            "payload": self.payload,
            "prev_hash": self.prev_hash,
            "hash": self.hash,
            "ts": self.ts,
        }


class StaleFence(RuntimeError):
    """Raised when a write carries a fence older than the session's current epoch."""


class StaleApproval(RuntimeError):
    """Raised when an approval no longer matches the revision it authorized."""


SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    session   TEXT NOT NULL,
    seq       INTEGER NOT NULL,
    kind      TEXT NOT NULL,
    payload   TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    hash      TEXT NOT NULL,
    ts        REAL NOT NULL,
    PRIMARY KEY (session, seq)
);
CREATE TABLE IF NOT EXISTS turns (
    session TEXT PRIMARY KEY,
    epoch   INTEGER NOT NULL DEFAULT 0,
    fence   INTEGER NOT NULL DEFAULT 0,
    status  TEXT NOT NULL DEFAULT 'idle',
    updated REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS approvals (
    id         TEXT PRIMARY KEY,
    session    TEXT NOT NULL,
    action     TEXT NOT NULL,
    args       TEXT NOT NULL,
    status     TEXT NOT NULL,
    revision   TEXT NOT NULL DEFAULT '',
    created    REAL NOT NULL,
    resolved   REAL,
    resolved_by TEXT
);
CREATE TABLE IF NOT EXISTS artifacts (
    hash       TEXT PRIMARY KEY,
    media_type TEXT NOT NULL,
    data       BLOB NOT NULL,
    prev_hash  TEXT NOT NULL DEFAULT '',
    created    REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS memories (
    id      TEXT PRIMARY KEY,
    scope   TEXT NOT NULL,
    key     TEXT NOT NULL,
    value   TEXT NOT NULL,
    updated REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_kind ON events(session, kind);
CREATE INDEX IF NOT EXISTS idx_memories_scope ON memories(scope, key);
"""


class EventLog:
    """Append-only, hash-chained event store with turn fencing.

    One writer by construction (a process-wide lock + SQLite WAL). Readers may
    open the same file concurrently.
    """

    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)
        self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # -- turns ------------------------------------------------------------- #

    def acquire_turn(self, session: str) -> int:
        """Start (or resume) a turn, returning the fence token to write with."""
        with self._lock:
            row = self._db.execute(
                "SELECT epoch, fence FROM turns WHERE session = ?", (session,)
            ).fetchone()
            epoch = (row["epoch"] if row else 0) + 1
            fence = (row["fence"] if row else 0) + 1
            self._db.execute(
                """INSERT INTO turns(session, epoch, fence, status, updated)
                   VALUES(?,?,?,'running',?)
                   ON CONFLICT(session) DO UPDATE SET
                     epoch=excluded.epoch, fence=excluded.fence,
                     status='running', updated=excluded.updated""",
                (session, epoch, fence, now()),
            )
            self._db.commit()
            return fence

    def finish_turn(self, session: str, status: str) -> None:
        with self._lock:
            self._db.execute(
                "UPDATE turns SET status = ?, updated = ? WHERE session = ?",
                (status, now(), session),
            )
            self._db.commit()

    def turn_status(self, session: str) -> str:
        with self._lock:
            row = self._db.execute(
                "SELECT status FROM turns WHERE session = ?", (session,)
            ).fetchone()
        return row["status"] if row else "unknown"

    def current_fence(self, session: str) -> int:
        with self._lock:
            row = self._db.execute(
                "SELECT fence FROM turns WHERE session = ?", (session,)
            ).fetchone()
        return row["fence"] if row else 0

    # -- events ------------------------------------------------------------ #

    def append(
        self,
        session: str,
        kind: str,
        payload: dict | None = None,
        fence: int = 0,
    ) -> Event:
        payload = payload or {}
        with self._lock:
            row = self._db.execute(
                "SELECT seq, hash FROM events WHERE session = ? ORDER BY seq DESC LIMIT 1",
                (session,),
            ).fetchone()
            last_seq = row["seq"] if row else 0
            prev_hash = row["hash"] if row else ""

            fence_row = self._db.execute(
                "SELECT fence FROM turns WHERE session = ?", (session,)
            ).fetchone()
            current = fence_row["fence"] if fence_row else 0
            if fence < current:
                raise StaleFence(
                    f"stale fence {fence} < {current} for session {session}"
                )

            event = Event.make(session, last_seq + 1, kind, payload, prev_hash)
            self._db.execute(
                "INSERT INTO events(session, seq, kind, payload, prev_hash, hash, ts)"
                " VALUES(?,?,?,?,?,?,?)",
                (
                    event.session,
                    event.seq,
                    event.kind,
                    _canon(event.payload),
                    event.prev_hash,
                    event.hash,
                    event.ts,
                ),
            )
            self._db.commit()
            return event

    def read(self, session: str, after: int = 0, limit: int | None = None) -> list[Event]:
        sql = (
            "SELECT session, seq, kind, payload, prev_hash, hash, ts FROM events"
            " WHERE session = ? AND seq > ? ORDER BY seq ASC"
        )
        params: list[Any] = [session, after]
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        with self._lock:
            rows = self._db.execute(sql, params).fetchall()
        return [
            Event(
                session=r["session"],
                seq=r["seq"],
                kind=r["kind"],
                payload=json.loads(r["payload"]),
                prev_hash=r["prev_hash"],
                hash=r["hash"],
                ts=r["ts"],
            )
            for r in rows
        ]

    def sessions(self) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT session, MAX(seq) AS seq, MAX(ts) AS ts FROM events"
                " GROUP BY session ORDER BY ts DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def verify_chain(self, session: str) -> bool:
        prev = ""
        for ev in self.read(session):
            if ev.prev_hash != prev:
                return False
            body = {
                "session": ev.session,
                "seq": ev.seq,
                "kind": ev.kind,
                "payload": ev.payload,
                "prev_hash": ev.prev_hash,
                "ts": round(ev.ts, 6),
            }
            if digest(body) != ev.hash:
                return False
            prev = ev.hash
        return True

    # -- artifacts --------------------------------------------------------- #

    def put_artifact(self, data: bytes, media_type: str = "text/plain", prev_hash: str = "") -> str:
        ref = hashlib.sha256(data).hexdigest()
        with self._lock:
            self._db.execute(
                "INSERT OR IGNORE INTO artifacts(hash, media_type, data, prev_hash, created)"
                " VALUES(?,?,?,?,?)",
                (ref, media_type, data, prev_hash, now()),
            )
            self._db.commit()
        return ref

    def get_artifact(self, ref: str) -> tuple[bytes, str]:
        with self._lock:
            row = self._db.execute(
                "SELECT data, media_type FROM artifacts WHERE hash = ?", (ref,)
            ).fetchone()
        if not row:
            raise KeyError(f"unknown artifact {ref}")
        return bytes(row["data"]), row["media_type"]

    def artifact_count(self) -> int:
        with self._lock:
            row = self._db.execute("SELECT COUNT(*) AS n FROM artifacts").fetchone()
        return int(row["n"])

    # -- approvals --------------------------------------------------------- #

    def request_approval(
        self, session: str, action: str, args: dict, revision: str = ""
    ) -> str:
        approval_id = new_id("ap")
        with self._lock:
            self._db.execute(
                "INSERT INTO approvals(id, session, action, args, status, revision, created)"
                " VALUES(?,?,?,?,?,?,?)",
                (approval_id, session, action, _canon(args), "pending", revision, now()),
            )
            self._db.commit()
        return approval_id

    def resolve_approval(self, approval_id: str, approved: bool, by: str = "user") -> None:
        with self._lock:
            self._db.execute(
                "UPDATE approvals SET status=?, resolved=?, resolved_by=? WHERE id=?",
                ("approved" if approved else "denied", now(), by, approval_id),
            )
            self._db.commit()

    def pending_approvals(self, session: str) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT id, action, args, revision, created FROM approvals"
                " WHERE session=? AND status='pending' ORDER BY created",
                (session,),
            ).fetchall()
        return [dict(r) for r in rows]

    # -- memory ------------------------------------------------------------ #

    def remember(self, scope: str, key: str, value: str) -> str:
        existing = None
        with self._lock:
            row = self._db.execute(
                "SELECT id FROM memories WHERE scope=? AND key=?", (scope, key)
            ).fetchone()
            existing = row["id"] if row else None
            if existing:
                self._db.execute(
                    "UPDATE memories SET value=?, updated=? WHERE id=?",
                    (value, now(), existing),
                )
            else:
                existing = new_id("mem")
                self._db.execute(
                    "INSERT INTO memories(id, scope, key, value, updated) VALUES(?,?,?,?,?)",
                    (existing, scope, key, value, now()),
                )
            self._db.commit()
        return existing

    # -- forks and whole-task checkpoints ---------------------------------- #

    def last_seq(self, session: str) -> int:
        with self._lock:
            row = self._db.execute(
                "SELECT MAX(seq) AS seq FROM events WHERE session = ?", (session,)
            ).fetchone()
        return int(row["seq"] or 0) if row else 0

    def fork_session(self, source: str, target: str, upto: int = 0) -> int:
        """Copy ``source``'s events up to ``upto`` into ``target``, re-chained.

        A hash includes the session name, so the copy is re-hashed for the new
        session: a fork starts a valid chain rather than a fragment that would
        fail verification. Returns how many events were copied.
        """
        if not target or target == source:
            raise ValueError("a fork needs a new, non-empty session id")
        events = self.read(source)
        if upto:
            events = [ev for ev in events if ev.seq <= upto]
        with self._lock:
            row = self._db.execute(
                "SELECT COUNT(*) AS n FROM events WHERE session = ?", (target,)
            ).fetchone()
            if row and int(row["n"]):
                raise ValueError(f"session {target!r} already has events")
            prev = ""
            for index, event_in in enumerate(events, 1):
                event = Event.make(target, index, event_in.kind, event_in.payload,
                                   prev, ts=event_in.ts)
                self._db.execute(
                    "INSERT INTO events(session, seq, kind, payload, prev_hash, hash, ts)"
                    " VALUES(?,?,?,?,?,?,?)",
                    (
                        event.session,
                        event.seq,
                        event.kind,
                        _canon(event.payload),
                        event.prev_hash,
                        event.hash,
                        event.ts,
                    ),
                )
                prev = event.hash
            self._db.commit()
        return len(events)

    # -- memory dumps ------------------------------------------------------- #

    def snapshot_memories(self) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT scope, key, value FROM memories ORDER BY scope, key"
            ).fetchall()
        return [dict(row) for row in rows]

    def restore_memories(self, rows: Iterable[dict]) -> int:
        """Put remembered facts back; existing keys are overwritten."""
        restored = 0
        with self._lock:
            for row in rows or []:
                scope = str(row.get("scope") or "").strip()
                key = str(row.get("key") or "").strip()
                if not scope or not key:
                    continue
                value = str(row.get("value") or "")
                found = self._db.execute(
                    "SELECT id FROM memories WHERE scope=? AND key=?", (scope, key)
                ).fetchone()
                if found:
                    self._db.execute(
                        "UPDATE memories SET value=?, updated=? WHERE id=?",
                        (value, now(), found["id"]),
                    )
                else:
                    self._db.execute(
                        "INSERT INTO memories(id, scope, key, value, updated)"
                        " VALUES(?,?,?,?,?)",
                        (new_id("mem"), scope, key, value, now()),
                    )
                restored += 1
            self._db.commit()
        return restored

    def recall(self, scope: str, query: str = "", limit: int = 10) -> list[dict]:
        like = f"%{query}%"
        with self._lock:
            rows = self._db.execute(
                "SELECT key, value, updated FROM memories"
                " WHERE scope=? AND (key LIKE ? OR value LIKE ?)"
                " ORDER BY updated DESC LIMIT ?",
                (scope, like, like, limit),
            ).fetchall()
        return [dict(r) for r in rows]


# --------------------------------------------------------------------------- #
# Budgets
# --------------------------------------------------------------------------- #


@dataclass
class Budget:
    steps: int = 40
    tokens: int = 400_000
    tool_calls: int = 120
    wall_clock_s: float = 900.0
    no_progress_steps: int = 8

    def child(self, factor: float = 0.5) -> "Budget":
        return Budget(
            steps=max(2, int(self.steps * factor)),
            tokens=max(1000, int(self.tokens * factor)),
            tool_calls=max(2, int(self.tool_calls * factor)),
            wall_clock_s=max(10.0, self.wall_clock_s * factor),
            no_progress_steps=self.no_progress_steps,
        )


@dataclass
class Usage:
    steps: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    tool_calls: int = 0
    started: float = field(default_factory=time.monotonic)

    @property
    def tokens(self) -> int:
        return self.tokens_in + self.tokens_out

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def exceeded(self, budget: Budget) -> str | None:
        if self.steps >= budget.steps:
            return "steps"
        if self.tokens >= budget.tokens:
            return "tokens"
        if self.tool_calls >= budget.tool_calls:
            return "tool_calls"
        if self.elapsed >= budget.wall_clock_s:
            return "wall_clock"
        return None


class ProgressTracker:
    """Detects work that is not changing anything, not just repeated text."""

    def __init__(self, limit: int = 8):
        self.limit = limit
        self.repeats = 0
        self.last: str | None = None
        self.history: list[str] = []

    def record(self, signature: str) -> bool:
        if signature == self.last:
            self.repeats += 1
        else:
            self.repeats = 0
        self.last = signature
        self.history.append(signature)
        return self.repeats >= self.limit


# --------------------------------------------------------------------------- #
# Failure classification: the retry truth table
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class RetryPlan:
    action: str  # "retry" | "replan" | "fail"
    reason: str


def classify_error(
    *,
    kind: str = "transient",
    streamed: bool = False,
    side_effect: bool = False,
    approval_pending: bool = False,
) -> RetryPlan:
    """The only place retries are decided.

    Invariant: never auto-retry after a side effect, an approval, or a fatal error.
    """
    if approval_pending:
        return RetryPlan("fail", "approval pending; retry would bypass the gate")
    if side_effect:
        return RetryPlan("replan", "side effect may have landed; verify then replan")
    if kind == "fatal":
        return RetryPlan("fail", "fatal error")
    if streamed:
        return RetryPlan("retry", "transient after stream start; new step, new attempt")
    return RetryPlan("retry", "transient before side effects")


def redact(text: str, secrets: Iterable[str] = ()) -> str:
    import os
    import re

    out = text
    for name in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "ULTRA_API_KEY",
        "CONVEX_DEPLOY_KEY",
    ):
        value = os.environ.get(name)
        if value:
            out = out.replace(value, "[REDACTED]")
    for value in secrets:
        if value:
            out = out.replace(value, "[REDACTED]")
    out = re.sub(r"\bsk-[A-Za-z0-9_\-]{12,}\b", "[REDACTED]", out)
    return out
