"""Our own OpenAI-compatible client for the probe: standard library only.

It does what the app's provider does on the wire (``hugin/provider/transport.py``): one
HTTP/1.1 POST to ``/v1/chat/completions`` over the model router's unix socket, the key as a
bearer token when there is one, ``response_format`` with a JSON schema, ``<think>`` blocks
stripped. It is a twin and not the app's provider itself, so that every candidate's venv
holds the library and psycopg and nothing of the app (no httpx, no pydantic-settings): the
venvs then differ only by the library under test.

``ScriptedClient`` answers without a model, for a dry run of the plumbing.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any, Final

from scenario import SCRIPTED_MISSING, SCRIPTED_QUESTIONS, context

_THINK: Final = re.compile(r"<think>.*?</think>", re.DOTALL)
_MAX_RESPONSE: Final = 4 * 1024 * 1024
_STATUS_OK: Final = 200


class ModelCallError(Exception):
    """The model router refused the call or answered something that is not JSON."""


class RouterClient:
    """Chat completions over a unix socket, one connection per call."""

    def __init__(
        self, socket_path: str, served_name: str, key: str | None, *, timeout_s: float = 900.0
    ) -> None:
        self.socket_path = socket_path
        self.served_name = served_name
        self._key = key
        self.timeout_s = timeout_s

    async def complete_json(
        self, messages: list[dict[str, str]], schema: dict[str, Any], name: str
    ) -> dict[str, Any]:
        body = {
            "model": self.served_name,
            "messages": messages,
            "temperature": 0,
            "max_tokens": 512,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": name, "schema": schema, "strict": True},
            },
        }
        started = time.monotonic()
        trace = context().trace
        trace.event("model_call", name=name, client="probe_client")
        try:
            status, payload = await asyncio.wait_for(self._post(body), self.timeout_s)
        except Exception as exc:
            trace.event("model_error", name=name, error=type(exc).__name__)
            raise
        seconds = round(time.monotonic() - started, 3)
        if status != _STATUS_OK:
            trace.event("model_error", name=name, status=status, seconds=seconds)
            raise ModelCallError(f"the router answered HTTP {status}")
        try:
            content = json.loads(payload)["choices"][0]["message"]["content"] or ""
            parsed = json.loads(_THINK.sub("", content).strip())
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            trace.event("model_error", name=name, error="unparsable", seconds=seconds)
            raise ModelCallError("the router's answer is not the JSON asked for") from exc
        trace.event("model_reply", name=name, seconds=seconds, bytes=len(payload))
        if not isinstance(parsed, dict):
            raise ModelCallError("the router's answer is not a JSON object")
        return parsed

    async def _post(self, body: dict[str, Any]) -> tuple[int, bytes]:
        data = json.dumps(body).encode("utf-8")
        # Authorization last: strace prints the first 48 bytes of a send, never this line.
        head = (
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Content-Type: application/json\r\n"
            f"Content-Length: {len(data)}\r\n"
            "Connection: close\r\n"
        )
        if self._key:
            head += f"Authorization: Bearer {self._key}\r\n"
        reader, writer = await asyncio.open_unix_connection(self.socket_path)
        try:
            writer.write(head.encode("ascii") + b"\r\n" + data)
            await writer.drain()
            raw = await reader.read(_MAX_RESPONSE)
            while chunk := await reader.read(_MAX_RESPONSE):
                raw += chunk
                if len(raw) > _MAX_RESPONSE:
                    raise ModelCallError("the router's answer is too long")
        finally:
            writer.close()
        return _parse_response(raw)


def _parse_response(raw: bytes) -> tuple[int, bytes]:
    head, sep, body = raw.partition(b"\r\n\r\n")
    if not sep:
        raise ModelCallError("the router's answer has no header end")
    lines = head.decode("latin-1").split("\r\n")
    try:
        status = int(lines[0].split()[1])
    except (IndexError, ValueError) as exc:
        raise ModelCallError("the router's status line is unreadable") from exc
    headers = {k.strip().lower(): v.strip() for k, _, v in (h.partition(":") for h in lines[1:])}
    if headers.get("transfer-encoding", "").lower() == "chunked":
        body = _dechunk(body)
    return status, body


def _dechunk(body: bytes) -> bytes:
    out = bytearray()
    while body:
        size_line, sep, rest = body.partition(b"\r\n")
        if not sep:
            break
        size = int(size_line.split(b";")[0].strip() or b"0", 16)
        if size == 0:
            break
        out += rest[:size]
        body = rest[size + 2 :]
    return bytes(out)


class ScriptedClient:
    """No model: the scripted question and verdict, after an optional delay."""

    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s

    async def complete_json(
        self, messages: list[dict[str, str]], schema: dict[str, Any], name: str
    ) -> dict[str, Any]:
        trace = context().trace
        trace.event("model_call", name=name, client="scripted")
        await asyncio.sleep(self.delay_s)
        answers = sum(
            1 for m in messages for line in m["content"].splitlines() if line[:3] == "A: "
        )
        if name == "next":
            reply: dict[str, Any] = {"text": SCRIPTED_QUESTIONS[min(answers, 1)]}
        else:
            reply = {"missing": list(SCRIPTED_MISSING.get(answers, ()))}
        trace.event("model_reply", name=name, seconds=self.delay_s, bytes=0)
        return reply
