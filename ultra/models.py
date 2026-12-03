"""Model port plus two adapters: scripted (deterministic) and OpenAI-compatible."""

from __future__ import annotations

import asyncio
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence


@dataclass
class ModelReply:
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    usage_in: int = 0
    usage_out: int = 0
    finish_reason: str = "stop"

    @property
    def text(self) -> str:
        return self.content or ""


class ModelHTTPError(RuntimeError):
    """An HTTP failure with the status and headers the watchdog needs."""

    def __init__(self, status: int, body: str, headers: dict | None = None):
        self.status = int(status)
        self.body = body
        self.headers = dict(headers or {})
        super().__init__(f"model HTTP {self.status}: {body}")


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class ModelClient:
    name = "model"

    async def complete(
        self,
        messages: Sequence[dict],
        tools: Sequence[dict] = (),
        system: str = "",
    ) -> ModelReply:
        raise NotImplementedError


class ScriptedModel(ModelClient):
    """Deterministic model for tests and offline demos.

    Each reply is a dict ``{"content": str, "tool_calls": [{"name","arguments"}]}``,
    a plain string (treated as content), or a callable ``(messages, index) -> dict``.
    """

    name = "scripted"

    def __init__(self, replies: Sequence[Any], label: str = "scripted"):
        self.replies = list(replies)
        self.index = 0
        self.name = label

    async def complete(self, messages, tools=(), system="") -> ModelReply:
        if self.index >= len(self.replies):
            return ModelReply(content="Script exhausted.", finish_reason="stop")
        item = self.replies[self.index]
        self.index += 1
        if callable(item):
            item = item(messages, self.index - 1)
        if isinstance(item, str):
            item = {"content": item}
        if not isinstance(item, dict):
            raise TypeError(f"scripted reply must be dict/str/callable, got {type(item)!r}")

        calls: list[dict] = []
        for i, raw in enumerate(item.get("tool_calls", [])):
            name = raw.get("name") or raw.get("function", {}).get("name")
            args = raw.get("arguments", raw.get("function", {}).get("arguments", {}))
            if isinstance(args, str):
                args = json.loads(args or "{}")
            calls.append(
                {
                    "id": raw.get("id") or f"call_{self.index}_{i}",
                    "name": name,
                    "arguments": args or {},
                }
            )

        content = item.get("content", "")
        return ModelReply(
            content=content,
            tool_calls=calls,
            usage_in=_estimate_tokens(system + json.dumps(messages)[:4000]),
            usage_out=_estimate_tokens(content) + 8 * len(calls),
            finish_reason=item.get("finish_reason", "tool_calls" if calls else "stop"),
        )


class OpenAICompatModel(ModelClient):
    """Any /v1/chat/completions endpoint. No SDK, no dependency."""

    name = "openai"

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None = None,
        timeout: float = 120.0,
        temperature: float = 0.0,
    ):
        self.model = model
        # base_url is required on purpose: Settings owns provider resolution,
        # and a second env fallback here could silently target another provider.
        url = (base_url or "").strip().rstrip("/")
        if not url:
            raise ValueError("OpenAICompatModel requires an explicit base_url")
        self.base_url = url
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get(
            "ULTRA_API_KEY"
        )
        self.timeout = timeout
        self.temperature = temperature
        self.name = f"openai:{model}"

    def _payload(self, messages, tools, system) -> dict:
        chat: list[dict] = []
        if system:
            chat.append({"role": "system", "content": system})
        chat.extend(messages)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": chat,
            "temperature": self.temperature,
        }
        if tools:
            payload["tools"] = list(tools)
            payload["tool_choice"] = "auto"
        return payload

    def _post(self, payload: dict) -> dict:
        if not self.api_key:
            raise RuntimeError(
                "no API key: set OPENAI_API_KEY (or ULTRA_API_KEY) for the openai adapter"
            )
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    async def complete(self, messages, tools=(), system="") -> ModelReply:
        payload = self._payload(messages, tools, system)
        try:
            data = await asyncio.to_thread(self._post, payload)
        except urllib.error.HTTPError as exc:  # type: ignore[attr-defined]
            body = exc.read().decode("utf-8", "replace")[:400]
            # Keep status and headers: Retry-After and the rate-limit reset
            # headers are what the watchdog schedules the next probe from.
            raise ModelHTTPError(exc.code, body, dict(exc.headers or {})) from exc

        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        outgoing = []
        for call in message.get("tool_calls") or []:
            fn = call.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                args = {"_raw": raw_args}
            outgoing.append(
                {
                    "id": call.get("id") or f"call_{len(outgoing)}",
                    "name": fn.get("name") or "",
                    "arguments": args or {},
                }
            )

        usage = data.get("usage") or {}
        content = message.get("content") or ""
        return ModelReply(
            content=content if isinstance(content, str) else str(content),
            tool_calls=outgoing,
            usage_in=int(usage.get("prompt_tokens") or 0),
            usage_out=int(usage.get("completion_tokens") or 0),
            finish_reason=choice.get("finish_reason") or "stop",
        )


def _last_user_text(messages) -> str:
    for message in reversed(list(messages or [])):
        if message.get("role") == "user" and isinstance(message.get("content"), str):
            return message["content"]
    return ""


def demo_script() -> list[Callable[..., dict] | dict]:
    """A tiny scripted plan so the whole loop is runnable with no API key.

    This is a *scripted* model, not intelligence: it exercises the real kernel
    (gate -> intent -> tool -> outcome -> verify) deterministically.
    """

    def write(messages, index):
        task = _last_user_text(messages)[:500]
        return {
            "content": "I will record the task, then verify it exists.",
            "tool_calls": [
                {
                    "name": "files.write",
                    "arguments": {
                        "path": "ULTRA_DEMO.md",
                        "content": f"# Ultra demo run\n\nTask: {task}\n",
                    },
                }
            ],
        }

    def read(messages, index):
        return {
            "content": "Written. Reading it back to confirm.",
            "tool_calls": [
                {"name": "files.read", "arguments": {"path": "ULTRA_DEMO.md"}}
            ],
        }

    def finish(messages, index):
        return {
            "content": "",
            "tool_calls": [
                {
                    "name": "finish",
                    "arguments": {
                        "summary": "Created ULTRA_DEMO.md with the task text and read it back."
                    },
                }
            ],
        }

    return [write, read, finish]
