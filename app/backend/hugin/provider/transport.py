"""What every model adapter shares: the address allow-list, one ``httpx`` client per model
address, the in-process model lock, the write-ahead call and the token count.

``openai_compat.py`` (chat completions) and ``embeddings.py`` (embeddings) build on it, so an
embedding call is addressed, checked, locked and logged exactly as a chat call is. Every HTTP
request is one model call, written ahead to the call log: its request before it is sent, its
outcome however it ends.

Call ids are handled in one place, ``ModelTransport.call``: each call's id joins the list of
the caller's request as soon as its request entry is stored, and every ``ModelCallError``
that leaves a call carries that whole list. The adapters pass the list along and hand it out
with the result; nothing that reads or checks an answer needs a call id.
"""

import asyncio
import dataclasses
import ipaddress
import json
import logging
import socket
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, HttpUrl, NonNegativeInt, SecretStr, ValidationError

from hugin.calllog import Body, CallLog, CallStatus, Operation, OutcomeEntry, RequestEntry
from hugin.core.egress import AllowList, EgressBlocked
from hugin.provider.contract import LLMError, ModelCallError
from hugin.provider.embed_contract import EmbeddingError

logger = logging.getLogger(__name__)

# llama.cpp's tokenizer endpoint: on the server's root, not under /v1. The model goes in the
# JSON body; the router refuses it as a query string.
_TOKENIZE: Final = "/tokenize"
# The server's descriptions of itself, on its root: its build (llama.cpp's ``/props``; the
# router answers it without loading a model) and the models it serves (``/v1/models``; the
# router lists each preset with its arguments). Read by ``ModelTransport.describe``.
_PROPS: Final = "/props"
_MODELS: Final = "/v1/models"
# Over a unix socket the host is never resolved; it only fills the Host header.
SOCKET_BASE_URL: Final = "http://localhost/v1/"


class ModelLock:
    """At most one model call in flight in this process.

    The model router holds one model at a time: a call that names another model unloads the
    one in use (design note ``tech/retrieval-v1.md`` section 3.2; decision 2026-10-27, retrieval
    points 12 to 14). Every call of every provider takes this lock, chat, count and
    embedding alike, from before its request entry is stored until its outcome entry is, so
    the call log's order is the order of sending and a call's latency is not its wait.
    Nothing coordinates two processes: that is what ``--allow-evict`` asks a human to accept.

    One object for the process (``MODEL_LOCK``), whatever the event loop or thread: the
    retrieval token counter runs its calls on an event loop of its own. An ``asyncio.Lock``
    belongs to one loop, so this is a ``threading.Lock`` taken without blocking the loop: a
    waiter tries again after a sleep that doubles from ``first_poll_s`` to ``max_poll_s``.
    Not reentrant, not fair.
    """

    def __init__(self, *, first_poll_s: float = 0.001, max_poll_s: float = 0.05) -> None:
        if not 0 < first_poll_s <= max_poll_s:
            raise ValueError("need 0 < first_poll_s <= max_poll_s")
        self._lock = threading.Lock()
        self._first_poll_s = first_poll_s
        self._max_poll_s = max_poll_s

    def locked(self) -> bool:
        return self._lock.locked()

    async def __aenter__(self) -> None:
        poll = self._first_poll_s
        while not self._lock.acquire(blocking=False):
            await asyncio.sleep(poll)
            poll = min(poll * 2, self._max_poll_s)

    async def __aexit__(self, *_exc: object) -> None:
        self._lock.release()


MODEL_LOCK: Final = ModelLock()


class Addressed(Protocol):
    """Where a model server listens, as a registry gives it: an endpoint or the path of a
    unix socket (exactly one), and the timeouts to use there."""

    @property
    def endpoint(self) -> HttpUrl | None: ...

    @property
    def socket(self) -> Path | None: ...

    @property
    def connect_timeout_s(self) -> float: ...

    @property
    def read_timeout_s(self) -> float: ...


def check_address(target: Addressed, allow: AllowList, *, name: str) -> None:
    """Raise ``EgressBlocked`` unless ``target``'s endpoint or socket is on the allow-list.
    ``name`` says whose address it is in the warning: a model id, or an embedder id with its
    placement."""
    family, address, spelled = _address(target, name)
    if not allow.permits(family, address):
        logger.warning("egress refused: model %s at %s is not on the allow-list", name, spelled)
        raise EgressBlocked("provider.address", spelled)


def _address(target: Addressed, name: str) -> tuple[int, object, str]:
    """Socket family, address and allow-list spelling of ``target``."""
    match target.socket, target.endpoint:
        case Path() as path, None:
            return socket.AF_UNIX, str(path), f"unix:{path}"
        case None, HttpUrl() as url:
            host = (url.host or "").strip("[]")
        case _:
            raise ValueError(f"model {name}: give exactly one of endpoint and socket")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        # A name would need a DNS lookup, which is egress itself.
        return socket.AF_UNSPEC, None, f"name:{host}"
    if isinstance(ip, ipaddress.IPv6Address):
        return socket.AF_INET6, (str(ip), url.port), f"[{ip}]:{url.port}"
    return socket.AF_INET, (str(ip), url.port), f"{ip}:{url.port}"


@dataclasses.dataclass(frozen=True, slots=True)
class Recorded:
    """What an outcome entry records of an answer that came back, besides its body.
    ``schema_problems`` is set when the answer did not validate (status ``schema_invalid``)."""

    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    schema_problems: str | None = None


class _Tokens(BaseModel):
    """A ``/tokenize`` answer without pieces: the token ids, as JSON integers that are not
    negative. Strict: a string, a float or a boolean is not a token id."""

    model_config = ConfigDict(strict=True)

    tokens: list[NonNegativeInt]


class ModelTransport:
    """One model server address, for one adapter: the ``httpx`` client and the write-ahead call.

    The address is checked against the allow-list before the client exists: the audit hook
    would refuse it too, but on the async path its refusal arrives wrapped in an
    ``ExceptionGroup``, and here the refusal can name the model.

    Every request entry names ``model_id``, ``config_version``, ``adapter`` and the
    configured address (``endpoint``: ``unix:<path>`` or the base URL). ``calllog`` gets
    every call. When it cannot store the request, nothing is sent; when it cannot store the
    outcome, the answer is not returned. Both raise ``CallLogError``.

    ``error`` is the adapter's error class (``LLMError`` or ``EmbeddingError``): a transport
    failure, an error status or an answer that is not what was asked for is raised as one.
    """

    def __init__(
        self,
        target: Addressed,
        *,
        model_id: str,
        config_version: str,
        adapter: str,
        allow: AllowList,
        calllog: CallLog,
        error: type[ModelCallError],
        api_key: SecretStr | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        name: str | None = None,
        lock: ModelLock = MODEL_LOCK,
    ) -> None:
        check_address(target, allow, name=name or model_id)
        self.model_id = model_id
        self.config_version = config_version
        self.adapter = adapter
        self.calllog = calllog
        socket_path = target.socket
        self.endpoint = f"unix:{socket_path}" if socket_path is not None else str(target.endpoint)
        self._error = error
        self._lock = lock
        headers = {"Content-Type": "application/json"}
        if api_key is not None:
            headers["Authorization"] = f"Bearer {api_key.get_secret_value()}"
        if transport is None:
            uds = str(target.socket) if target.socket is not None else None
            # trust_env=False: no CA bundle from SSL_CERT_FILE or SSL_CERT_DIR.
            transport = httpx.AsyncHTTPTransport(uds=uds, trust_env=False)
        self.client = httpx.AsyncClient(
            base_url=str(target.endpoint) if target.endpoint is not None else SOCKET_BASE_URL,
            # Our own transport also keeps HTTP_PROXY and ALL_PROXY out: httpx mounts proxies
            # from the environment only on a transport it builds itself. trust_env=False
            # keeps them out should that ever change.
            transport=transport,
            headers=headers,
            timeout=httpx.Timeout(target.read_timeout_s, connect=target.connect_timeout_s),
            trust_env=False,
            follow_redirects=False,
        )
        # The server's root is the base URL without its /v1 (a registry entry that counts
        # must end its endpoint in /v1); same scheme, host and port, so the same allowed
        # address.
        base = self.client.base_url
        root = base.path.rstrip("/").removesuffix("/v1")
        self.tokenize_url = base.copy_with(path=root + _TOKENIZE)
        self.props_url = base.copy_with(path=root + _PROPS)
        self.models_url = base.copy_with(path=root + _MODELS)

    async def aclose(self) -> None:
        await self.client.aclose()

    async def count(self, served_name: str, text: str, *, calls: list[str]) -> int:
        """Tokens of ``text`` from the server's ``/tokenize``, no special tokens added, for the
        model the server knows as ``served_name``. One call, operation ``tokenize``."""
        body = {"model": served_name, "content": text, "add_special": False}

        def positive(tokens: int) -> int:
            # A non-empty text has at least one token; a zero would be taken for a word.
            if text and tokens < 1:
                raise self._error("bad_response", "/tokenize counted no tokens in a text")
            return tokens

        return await self.call(
            "tokenize", self.tokenize_url, body, self._read_count, positive, calls=calls
        )

    async def call[T](
        self,
        operation: Operation,
        url: httpx.URL | str,
        body: dict[str, Any],
        read: Callable[[httpx.Response], T],
        check: Callable[[T], T] | None = None,
        *,
        calls: list[str],
        record: Callable[[T], Recorded] | None = None,
    ) -> T:
        """One HTTP request: one model call with its own call id, written ahead to the call log.

        The request entry is stored before anything is sent; if it cannot be, nothing is. The
        outcome entry is written in ``finally``, so a failure, a refusal or a cancellation
        leaves one too; if it cannot be stored, that error replaces the answer. ``read``
        turns the response into the result, ``check`` then judges it; ``record`` says what
        the outcome entry keeps of the result, which is what ``read`` gave even when
        ``check`` raises. The model lock is held from before the request entry until the
        outcome entry is stored.

        ``calls`` holds the ids of the calls already made for the caller's request (earlier
        attempts, earlier batches); this call's id joins it once its request entry is
        stored. A ``ModelCallError`` raised inside the call leaves it with ``call_ids`` set
        to the whole list, and the outcome entry records it so, as the caller gets it. A
        ``bad_request`` raised before the call carries the earlier calls only.
        """
        # Serialised here, not by httpx, so the bytes sent, and logged, are known exactly.
        try:
            payload = json.dumps(body, ensure_ascii=False).encode()
        except UnicodeEncodeError as exc:
            # A lone surrogate: there are no bytes to send, nor to log verbatim, so there is
            # no call and no request entry. The error names no text.
            raise self._error(
                "bad_request", "the request's text is not valid Unicode", call_ids=calls
            ) from exc
        async with self._lock:
            call_id = uuid.uuid4().hex
            started_at = datetime.now(UTC)
            await self.calllog.append(
                RequestEntry(
                    call_id=call_id,
                    started_at=started_at,
                    model_id=self.model_id,
                    config_version=self.config_version,
                    adapter=self.adapter,
                    operation=operation,
                    endpoint=self.endpoint,
                    body=Body.of(payload),
                )
            )
            calls.append(call_id)
            started = time.perf_counter()
            response: httpx.Response | None = None
            result: T | None = None
            failure: BaseException | None = None
            try:
                response = await self._post(url, payload)
                result = read(response)
                if check is not None:
                    result = check(result)
                return result
            except ModelCallError as exc:
                # Raised by _post, read or check, none of which knows the ids.
                exc.call_ids = tuple(calls)
                failure = exc
                raise
            except BaseException as exc:
                failure = exc
                raise
            finally:
                recorded = None if record is None or result is None else record(result)
                outcome = _outcome(call_id, started_at, started, response, recorded, failure)
                await self.calllog.append(outcome)
                # The application log names the call; the content stays in the call log.
                logger.info(
                    "model call %s: %s %s, %s, %d ms",
                    call_id,
                    self.model_id,
                    operation,
                    outcome.status,
                    outcome.latency_ms,
                )

    def refuse_error_status(self, response: httpx.Response) -> None:
        """Raise ``http_status`` for an error answer, with the server's error type and no
        more: its message may quote the request."""
        if response.is_error:
            raise self._error(
                "http_status",
                f"HTTP {response.status_code}{error_type(response)}",
                status=response.status_code,
            )

    async def describe(self, url: httpx.URL) -> object:
        """The JSON answer of a ``GET`` of one of the server's descriptions of itself
        (``props_url``, ``models_url``), for the record of what served a call.

        Not a model call: it sends no text, makes the router load no model and is not written
        to the call log, nor does it take the model lock. Raises the adapter's error as a
        call does (``unreachable``, ``timeout``, ``http_status``, ``bad_response``)."""
        response = await self._send("GET", url)
        self.refuse_error_status(response)
        try:
            return response.json()
        except ValueError as exc:
            raise self._error("bad_response", "the server's description is not JSON") from exc

    async def _post(self, url: httpx.URL | str, payload: bytes) -> httpx.Response:
        return await self._send("POST", url, payload)

    async def _send(
        self, method: str, url: httpx.URL | str, payload: bytes | None = None
    ) -> httpx.Response:
        try:
            response = await self.client.request(method, url, content=payload)
        except httpx.TimeoutException as exc:
            raise self._error("timeout", type(exc).__name__) from exc
        except httpx.HTTPError as exc:
            raise self._error("unreachable", type(exc).__name__) from exc
        except ExceptionGroup as group:
            blocked = _egress_refusal(group)
            if blocked is not None:
                raise blocked from group
            raise
        return response

    def _read_count(self, response: httpx.Response) -> int:
        """The number of tokens in a ``/tokenize`` answer."""
        self.refuse_error_status(response)
        try:
            return len(_Tokens.model_validate_json(response.content).tokens)
        except ValidationError as exc:
            raise self._error("bad_response", "not a /tokenize answer") from exc


def error_type(response: httpx.Response) -> str:
    """The server's error type in brackets, e.g. `` (exceed_context_size_error)``, or ``""``.
    Its message may quote the request, so it stays out of the exception and the application
    log."""
    try:
        error = response.json().get("error")
    except (ValueError, AttributeError):
        return ""
    kind = error.get("type") if isinstance(error, dict) else None
    return f" ({kind})" if isinstance(kind, str) and kind.isidentifier() else ""


def ms_since(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def _outcome(
    call_id: str,
    started_at: datetime,
    started: float,
    response: httpx.Response | None,
    recorded: Recorded | None,
    failure: BaseException | None,
) -> OutcomeEntry:
    status, error = _status(recorded, failure)
    return OutcomeEntry(
        call_id=call_id,
        started_at=started_at,
        status=status,
        error=error,
        http_status=None if response is None else response.status_code,
        body=None if response is None else Body.of(response.content),
        finish_reason=None if recorded is None else recorded.finish_reason,
        latency_ms=ms_since(started),
        prompt_tokens=None if recorded is None else recorded.prompt_tokens,
        completion_tokens=None if recorded is None else recorded.completion_tokens,
    )


# The call-log status of an ``EmbeddingError`` raised inside a call. The statuses are fixed
# (no schema change for embeddings, decision 2026-10-27 point 11): a text the server refuses
# as too long is its error status, a vector the adapter refuses is a bad response; the error
# text names the embedding kind.
_EMBEDDING_STATUS: Final[Mapping[str, CallStatus]] = MappingProxyType(
    {
        "unreachable": "unreachable",
        "timeout": "timeout",
        "http_status": "http_status",
        "bad_response": "bad_response",
        "input_too_long": "http_status",
        "wrong_count": "bad_response",
        "wrong_dimensions": "bad_response",
        "not_finite": "bad_response",
        "not_normalised": "bad_response",
    }
)


def _status(
    recorded: Recorded | None, failure: BaseException | None
) -> tuple[CallStatus, str | None]:
    """Status and error of one call, for its outcome entry."""
    match failure:
        case None if recorded is not None and recorded.schema_problems is not None:
            return "schema_invalid", recorded.schema_problems
        case None:
            return "ok", None
        case ModelCallError() if (status := _call_status(failure)) is not None:
            return status, str(failure)
        case EgressBlocked():
            return "egress_blocked", str(failure)
        case asyncio.CancelledError() | KeyboardInterrupt():
            return "cancelled", type(failure).__name__
        case _:
            return "error", f"{type(failure).__name__}: {failure}"


def _call_status(error: ModelCallError) -> CallStatus | None:
    """The call-log status of an adapter's error raised inside a call; None for a kind that
    is never raised there."""
    match error:
        case LLMError(
            kind="unreachable" | "timeout" | "http_status" | "bad_response" | "truncated" as kind
        ):
            return kind
        case EmbeddingError():
            return _EMBEDDING_STATUS.get(error.kind)
        case _:
            return None


def _egress_refusal(group: BaseExceptionGroup[BaseException]) -> EgressBlocked | None:
    """The first ``EgressBlocked`` anywhere in the group, nested groups included."""
    for exc in group.exceptions:
        match exc:
            case EgressBlocked():
                return exc
            case BaseExceptionGroup():
                found = _egress_refusal(exc)
                if found is not None:
                    return found
    return None
