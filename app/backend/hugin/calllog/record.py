"""What the call log stores about a model call, and the protocol every store implements.

A call is written ahead (user decision 2026-10-20): a ``RequestEntry`` with what is about to
go out, stored before it is sent, then an ``OutcomeEntry`` with how the call ended. If the
request entry cannot be stored, nothing is sent. A request entry without an outcome is a call
whose end was never recorded: the process stopped, or the outcome could not be stored.
"""

import base64
import hashlib
from collections.abc import Iterable
from datetime import datetime, timedelta
from typing import Literal, Protocol, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

# What a call asks the model server for: an answer (/v1/chat/completions) or a token count
# (/tokenize, ingest-v1 §6).
type Operation = Literal["chat", "tokenize"]

# One HTTP request to a model. ``schema_invalid``: the answer came back but did not validate,
# so the provider asked again (the exchange-level ``invalid_output`` is not a call status).
# ``egress_blocked``: refused before anything left. ``error``: an exception we did not expect.
type CallStatus = Literal[
    "ok",
    "schema_invalid",
    "truncated",
    "http_status",
    "bad_response",
    "unreachable",
    "timeout",
    "egress_blocked",
    "cancelled",
    "error",
]


class CallLogError(Exception):
    """An entry could not be stored, or a stored log does not read back as calls.

    Raised for a request entry, nothing was sent. Raised for an outcome, the call counts as
    failed and its answer is not returned.
    """


class Body(BaseModel):
    """Bytes exactly as they went out or came back, with their SHA-256.

    ``text`` is the bytes decoded as UTF-8, or base64 when they are not UTF-8, so the hash
    always recomputes from what is stored. An entry read back with a hash that does not
    match fails validation.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    encoding: Literal["utf-8", "base64"] = "utf-8"
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @classmethod
    def of(cls, data: bytes) -> Self:
        try:
            return cls(text=data.decode("utf-8"), sha256=hashlib.sha256(data).hexdigest())
        except UnicodeDecodeError:
            return cls(
                text=base64.b64encode(data).decode("ascii"),
                encoding="base64",
                sha256=hashlib.sha256(data).hexdigest(),
            )

    def raw(self) -> bytes:
        match self.encoding:
            case "utf-8":
                return self.text.encode("utf-8")
            case "base64":
                return base64.b64decode(self.text, validate=True)

    @model_validator(mode="after")
    def _hash_matches(self) -> Self:
        if hashlib.sha256(self.raw()).hexdigest() != self.sha256:
            raise ValueError("sha256 does not match the stored text")
        return self


class _Entry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    entry: str
    call_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    # The call's start, on both entries: it names the day file, so the two stay together.
    started_at: AwareDatetime

    @field_validator("started_at")
    @classmethod
    def _utc(cls, value: datetime) -> datetime:
        # One clock for every entry, so a day file holds one UTC day.
        if value.utcoffset() != timedelta(0):
            raise ValueError("started_at must be in UTC")
        return value


class RequestEntry(_Entry):
    """Stored before the request is sent: which configuration is asked, where, and what.

    ``operation`` names the request: ``chat`` or ``tokenize``. It was added on 2026-10-27; an
    entry written before then has no such field and reads as ``chat``, which every call was.
    ``endpoint`` is the entry's configured address, the same for both operations.
    ``body`` is the HTTP body as it goes out (messages, the schema forced, the limits; for a
    count, the text), never a header, so the key is not in it.
    """

    entry: Literal["request"] = "request"
    model_id: str = Field(min_length=1)
    config_version: str = Field(pattern=r"^[0-9a-f]{64}$")
    adapter: str = Field(min_length=1)
    operation: Operation = "chat"
    endpoint: str = Field(min_length=1)
    body: Body


class OutcomeEntry(_Entry):
    """Stored when the call has ended, however it ended.

    ``body`` is the response as received, thinking and server fields included; None when no
    answer arrived.
    """

    entry: Literal["outcome"] = "outcome"
    status: CallStatus
    error: str | None = None
    http_status: int | None = None
    body: Body | None
    finish_reason: str | None = None
    latency_ms: int = Field(ge=0)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    @model_validator(mode="after")
    def _error_unless_ok(self) -> Self:
        if (self.status == "ok") != (self.error is None):
            raise ValueError("an error is given exactly when the status is not ok")
        return self


class CallRecord(BaseModel):
    """One call as read back: its request and, when it was recorded, its outcome."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    request: RequestEntry
    outcome: OutcomeEntry | None

    @property
    def call_id(self) -> str:
        return self.request.call_id


def pair_entries(entries: Iterable[RequestEntry | OutcomeEntry]) -> list[CallRecord]:
    """The calls, in the order their requests were stored.

    An outcome before or without its request, or a second request or outcome for one call
    id, is a damaged log: ``CallLogError``.
    """
    requests: dict[str, RequestEntry] = {}
    outcomes: dict[str, OutcomeEntry] = {}
    for entry in entries:
        match entry:
            case RequestEntry(call_id=call_id) if call_id in requests:
                raise CallLogError(f"call {call_id}: a second request")
            case RequestEntry(call_id=call_id):
                requests[call_id] = entry
            case OutcomeEntry(call_id=call_id) if call_id not in requests:
                raise CallLogError(f"call {call_id}: an outcome without its request")
            case OutcomeEntry(call_id=call_id) if call_id in outcomes:
                raise CallLogError(f"call {call_id}: a second outcome")
            case OutcomeEntry(call_id=call_id, started_at=started_at):
                if started_at != requests[call_id].started_at:
                    raise CallLogError(f"call {call_id}: the outcome names another start")
                outcomes[call_id] = entry
    return [
        CallRecord(request=request, outcome=outcomes.get(call_id))
        for call_id, request in requests.items()
    ]


class CallLog(Protocol):
    """Where the provider writes every call. JSONL now; Postgres with the dashboard (phase 3),
    as two appended rows per call, not an update."""

    async def append(self, entry: RequestEntry | OutcomeEntry) -> None:
        """Store ``entry`` durably or raise ``CallLogError``; never drop it."""
        ...
