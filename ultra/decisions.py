"""Typed decisions from a dedicated decision model, next to the LLM.

An LLM writes prose; a decision model answers a *typed* question — which
department, how urgent, yes/no — in one pass, with a calibrated probability,
an abstain flag and a routing verdict. This module is the port: the kernel and
the tools ask for a decision and never care which backend answered.

Two backends, deliberately:

- ``laya`` — local, offline, ``pip install laya`` (NandhaKishorM/laya,
  Apache-2.0). Runs on the machine, answers in one forward pass, and refuses
  (``abstain``) when it should not decide.
- ``jev`` — the hosted API behind the same shape (``/v1/systemone``), for hosts
  that cannot run the local model.

Both are optional. Without either one the port reports exactly what is missing
instead of pretending an answer exists.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

DECISION_TYPES = ("choice", "score", "noul")
BACKENDS = ("laya", "jev")
JEV_PATH = "/v1/systemone"
MAX_STATE = 40_000


@dataclass
class DecisionAnswer:
    """One typed answer, with the fields that make it safe to act on."""

    question: str
    kind: str
    value: Any = None
    probabilities: dict = field(default_factory=dict)
    confidence: float = 0.0
    abstain: bool = False
    prediction_set: list = field(default_factory=list)
    unbound: bool | None = None
    route: str = "review"
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "type": self.kind,
            "value": self.value,
            "probabilities": self.probabilities,
            "confidence": round(float(self.confidence or 0.0), 4),
            "abstain": self.abstain,
            "prediction_set": self.prediction_set,
            "unbound": self.unbound,
            "route": self.route,
            "reason": self.reason,
        }


@dataclass
class DecisionResult:
    ok: bool
    backend: str = ""
    answers: dict[str, DecisionAnswer] = field(default_factory=dict)
    summary: str = ""
    error: str | None = None

    def get(self, question: str) -> DecisionAnswer | None:
        return self.answers.get(question)

    def route(self, question: str) -> str:
        answer = self.answers.get(question)
        return answer.route if answer else "review"

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "backend": self.backend,
            "summary": self.summary,
            "answers": {k: v.to_dict() for k, v in self.answers.items()},
            "error": self.error,
        }


def validate_questions(questions: object) -> tuple[dict | None, str | None]:
    """Check the question shape before it reaches a backend.

    ``{"department": {"type": "choice", "instructions": "...",
                      "criteria": {"billing": "invoices"}}}``
    """
    if not isinstance(questions, dict) or not questions:
        return None, "questions must be a non-empty object of id -> question"
    cleaned: dict[str, dict] = {}
    for key, raw in questions.items():
        name = str(key).strip()
        if not name:
            return None, "question ids must not be empty"
        if not isinstance(raw, dict):
            return None, f"question {name!r} must be an object"
        kind = str(raw.get("type") or "").strip().lower()
        if kind not in DECISION_TYPES:
            return None, f"question {name!r} type must be one of {list(DECISION_TYPES)}"
        criteria = raw.get("criteria")
        if kind == "choice":
            if not isinstance(criteria, dict) or len(criteria) < 2:
                return None, f"choice question {name!r} needs criteria with 2+ options"
        elif kind == "score":
            if not isinstance(criteria, list) or len(criteria) < 2:
                return None, f"score question {name!r} needs criteria as 2+ levels"
        entry = {"type": kind, "instructions": str(raw.get("instructions") or "")}
        if criteria is not None:
            entry["criteria"] = criteria
        cleaned[name] = entry
    return cleaned, None


def _answer(question: str, kind: str, raw: dict) -> DecisionAnswer:
    """Normalise one backend answer into the fields callers may act on."""
    raw = raw if isinstance(raw, dict) else {}
    value: Any = None
    if kind == "choice":
        value = raw.get("choice")
    elif kind == "score":
        value = raw.get("score")
    else:
        value = raw.get("noul")
    probs = raw.get("probabilities") or {}
    confidence = raw.get("answer_confidence")
    if confidence is None and value in probs:
        confidence = probs.get(value)
    if confidence is None:
        confidence = max([p for p in probs.values() if isinstance(p, (int, float))] or [0.0])
    set_ = raw.get("prediction_set") or []
    abstain = bool(raw.get("abstain"))
    route = raw.get("route")
    if route not in {"auto", "review"}:
        route = "review" if (abstain or len(set_) > 1 or value is None) else "auto"
    return DecisionAnswer(
        question=question,
        kind=kind,
        value=value,
        probabilities={k: round(float(v), 6) for k, v in probs.items() if isinstance(v, (int, float))},
        confidence=float(confidence or 0.0),
        abstain=abstain,
        prediction_set=list(set_),
        unbound=raw.get("unbound"),
        route=route,
        reason=str(raw.get("route_reason") or raw.get("readout") or ""),
    )


class LayaBackend:
    """Local decision model: ``laya.Agent()`` in this process, no network."""

    name = "laya"

    def __init__(self, model: str | None = None):
        self.model = model or os.environ.get("ULTRA_LAYA_MODEL") or ""
        self._agent = None

    @staticmethod
    def available() -> bool:
        return importlib.util.find_spec("laya") is not None

    def _load(self):
        if self._agent is not None:
            return self._agent
        import laya  # noqa: PLC0415 - optional dependency, imported on demand

        self._agent = laya.Agent(self.model or None) if self.model else laya.Agent()
        return self._agent

    def _predict(self, state: str, questions: dict) -> dict:
        agent = self._load()
        method = getattr(agent, "predict_long", None) if len(state) > 8_000 else None
        out = (method or agent.predict)(state, questions)
        return out.get("answers") or {}

    async def decide(self, state: str, questions: dict) -> DecisionResult:
        try:
            answers = await asyncio.to_thread(self._predict, state, questions)
        except ImportError as exc:
            return DecisionResult(False, self.name, error=str(exc),
                                  summary="laya is not installed; pip install laya")
        except Exception as exc:  # noqa: BLE001 - a backend failure is data, not a crash
            return DecisionResult(False, self.name,
                                  error=f"{type(exc).__name__}: {exc}",
                                  summary=f"laya failed: {type(exc).__name__}: {exc}")
        parsed = {name: _answer(name, spec["type"], answers.get(name)) for name, spec in questions.items()}
        return DecisionResult(True, self.name, parsed, _summarise(parsed))


class JevBackend:
    """Hosted decision API (Jev-compatible ``/v1/systemone``).

    Key comes from ``JEV_API_KEY`` (or ``ULTRA_JEV_KEY``), never from config.
    """

    name = "jev"

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 60.0,
    ):
        self.base_url = (base_url or os.environ.get("JEV_BASE_URL") or "").strip().rstrip("/")
        self.api_key = api_key or os.environ.get("JEV_API_KEY") or os.environ.get("ULTRA_JEV_KEY")
        self.timeout = timeout

    @staticmethod
    def available() -> bool:
        return bool(
            (os.environ.get("JEV_BASE_URL") or "").strip()
            and (os.environ.get("JEV_API_KEY") or os.environ.get("ULTRA_JEV_KEY"))
        )

    def _post(self, payload: dict) -> dict:
        if not self.base_url:
            raise RuntimeError("no JEV_BASE_URL set for the jev decision backend")
        if not self.api_key:
            raise RuntimeError("no JEV_API_KEY (or ULTRA_JEV_KEY) for the jev decision backend")
        url = self.base_url + ("" if self.base_url.endswith(JEV_PATH) else JEV_PATH)
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    async def decide(self, state: str, questions: dict) -> DecisionResult:
        payload = {"state": state, "questions": questions}
        try:
            data = await asyncio.to_thread(self._post, payload)
        except urllib.error.HTTPError as exc:  # type: ignore[attr-defined]
            body = exc.read().decode("utf-8", "replace")[:300]
            return DecisionResult(False, self.name, error=f"HTTP {exc.code}: {body}",
                                  summary=f"jev HTTP {exc.code}: {body}")
        except Exception as exc:  # noqa: BLE001 - network errors are reported, not raised
            return DecisionResult(False, self.name,
                                  error=f"{type(exc).__name__}: {exc}",
                                  summary=f"jev failed: {type(exc).__name__}: {exc}")
        answers = data.get("answers") if isinstance(data, dict) else None
        if not isinstance(answers, dict):
            return DecisionResult(False, self.name, error="unexpected jev response shape",
                                  summary="jev returned no answers object")
        parsed = {name: _answer(name, spec["type"], answers.get(name)) for name, spec in questions.items()}
        return DecisionResult(True, self.name, parsed, _summarise(parsed))


def _summarise(answers: dict[str, DecisionAnswer]) -> str:
    parts = []
    for name, answer in answers.items():
        hold = " (abstained)" if answer.abstain else ""
        parts.append(f"{name}={answer.value}{hold} p={answer.confidence:.2f} route={answer.route}")
    return "; ".join(parts) or "no answers"


def _get_backend(name: str, model: str | None = None):
    key = str(name or "auto").strip().lower()
    if key in {"auto", ""}:
        if LayaBackend.available():
            return LayaBackend(model)
        if JevBackend.available():
            return JevBackend()
        return None
    if key == "laya":
        return LayaBackend(model)
    if key == "jev":
        return JevBackend()
    raise ValueError(f"unknown decision backend {name!r}; use laya, jev or auto")


def backends() -> dict:
    """What is installed and configured, for status tools and the CLI."""
    jev = JevBackend()
    return {
        "laya": {"installed": LayaBackend.available(), "model": os.environ.get("ULTRA_LAYA_MODEL") or "default"},
        "jev": {"configured": JevBackend.available(), "base_url": jev.base_url},
        "default": "laya" if LayaBackend.available() else ("jev" if JevBackend.available() else "none"),
    }


async def decide(
    state: str,
    questions: dict,
    *,
    backend: str = "auto",
    model: str | None = None,
) -> DecisionResult:
    """One decision call. Validates first so a bad question never hits a model."""
    text = str(state or "").strip()
    if not text:
        return DecisionResult(False, error="state is empty", summary="state is empty")
    if len(text) > MAX_STATE:
        text = text[:MAX_STATE]
    cleaned, error = validate_questions(questions)
    if error:
        return DecisionResult(False, error=error, summary=error)
    chosen = _get_backend(backend, model)
    if chosen is None:
        return DecisionResult(
            False,
            error="no decision backend available",
            summary=("no decision backend: pip install laya for the local model, "
                     "or set JEV_BASE_URL and JEV_API_KEY for the api"),
        )
    return await chosen.decide(text, cleaned)
