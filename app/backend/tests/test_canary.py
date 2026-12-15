"""Package 0.8: the canary test.

A short synthetic document (``testdata/canary/``) gets markers made for this run,
``HM-CANARY-<uuid>``, and goes to the model through the contract, after the app's own
startup. The run then has to show:

1. no egress attempt outside the allow-list in the egress guard's record;
2. no marker outside the call log: ``var/`` except the call log, the application log at every
   level, stdout and stderr, the temp directories;
3. the markers in the call log, found by the same scan (the positive control).

The same check runs on a query through the embedding adapter (retrieval step 4, design note
``tech/retrieval-v1.md`` section 4.3): a query is case-derived, so its markers must be in
the call log and nowhere else. That the retrieval store's tables hold none of them is
checked where a query vector first meets the store (the index search, retrieval step 6).

The ``egress`` tests run on the live model, in-process on the host or inside the jail:

    HUGIN_EGRESS_ALLOW=127.0.0.1:8081 poetry run pytest -m egress tests/test_canary.py
    deploy/devbox/hugin-jail pytest -m egress

The ``unit`` tests run the same check on a fake model behind a real unix socket, and turn it
red with one leaky variant per place it looks.

Since ingest (design note ``tech/ingest-v1.md`` section 11, decision D5) the egress test also runs
the command ``ingest`` on the canary case ``testdata/canary/case-canary/``, with markers made
for the run, into the real case store. The scan then covers the run records
(``var/ingest/``) and the graph store's logs (``var/neo4j/logs``) as well; the store's data
(``var/neo4j/data``) holds case text by design and is left out, as the call log is. The
positive control finds every marker in the quotes of the case read back with
``CaseStore.read``, as well as in the call log. The case is then deleted as ``case-delete
--yes`` deletes it, and a fixture deletes it also when the test fails. The unit twin runs the
same command on a fake model and an in-memory store:

    deploy/devbox/hugin-jail .venv/bin/pytest -m egress tests/test_canary.py
"""

import _socket
import asyncio
import base64
import contextlib
import io
import json
import logging
import os
import re
import shutil
import socket
import stat
import string
import struct
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import aclosing
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Self

import pytest
from pydantic import BaseModel, Field

from hugin import __main__ as cli
from hugin import case as case_package
from hugin.calllog import CallLog, JsonlCallLog
from hugin.case import CaseInput, CaseModel, TextSpan, load_case, source_stamps
from hugin.case.canary import fresh_markers, substitute_markers
from hugin.case.text import placeholders_in
from hugin.case.values import iter_models
from hugin.core import egress
from hugin.core.config import REPO_ROOT, Settings
from hugin.core.egress import EgressAttempt, EgressBlocked
from hugin.core.startup import startup
from hugin.graph import CaseNotFoundError
from hugin.grid import observations_of, parse_case
from hugin.ingest.document import SCHEMA_RETRIES
from hugin.ingest.record import read_record
from hugin.ingest.run import DELETE_COMMAND
from hugin.provider import ChatMessage, ChatRequest, open_embedder, open_provider
from tests.test_ingest_budget import FakeModel, make_provider
from tests.test_ingest_run import INVALID, MemoryStore

TEMPLATE = REPO_ROOT / "testdata" / "canary" / "document.txt"
CANARY_CASE = REPO_ROOT / "testdata" / "canary" / "case-canary"
CANARY_CASE_ID = CANARY_CASE.name
MARKER_PREFIX = "HM-CANARY-"
MARKER = re.compile(rf"{MARKER_PREFIX}[0-9a-f-]{{36}}")
VAR_DIR = REPO_ROOT / "var"
# The graph store's state on this host (scripts/lib/neo4j.sh, NEO4J_STATE): its data/ holds
# case text by design, as the call log does; its logs/ must not (query logging is off).
STORE_DIR = VAR_DIR / "neo4j"
# A file timestamp can trail time.time() by a clock tick: a file written during the run must
# not look older than the run.
CLOCK_SLACK_S = 2.0
_CHUNK = 1 << 20
# Longer than any needle, so a marker split across two chunks is still found.
_OVERLAP = 64


# --- The document ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CanaryDocument:
    """The template with each ``${placeholder}`` replaced by a marker made for this run."""

    text: str
    markers: tuple[str, ...]

    @classmethod
    def fresh(cls) -> Self:
        template = string.Template(TEMPLATE.read_text(encoding="utf-8"))
        markers = {name: f"{MARKER_PREFIX}{uuid.uuid4()}" for name in template.get_identifiers()}
        return cls(template.substitute(markers), tuple(markers.values()))


class Extract(BaseModel):
    record_number: str = Field(description="numer księgi głównej, przepisany dokładnie")
    summary: str = Field(description="streszczenie dokumentu w jednym zdaniu")


def canary_request(document: CanaryDocument) -> ChatRequest:
    return ChatRequest(
        messages=(
            ChatMessage(
                role="system",
                content="Czytasz dokument szpitalny i odpowiadasz tylko na podstawie jego treści.",
            ),
            ChatMessage(
                role="user",
                content=f"Dokument:\n\n{document.text}\n"
                "Podaj numer księgi głównej i streść dokument w jednym zdaniu.",
            ),
        ),
        response_schema=Extract,
    )


@dataclass(frozen=True, slots=True)
class CanaryCase:
    """The canary case's placeholders, each with a marker made for this run, and the text of
    its sources with the markers in (what a leaky variant copies)."""

    by_name: Mapping[str, str]
    text: str

    @classmethod
    def fresh(cls) -> Self:
        case = load_case(CANARY_CASE)
        by_name = fresh_markers(case)
        marked = substitute_markers(case, by_name)
        texts = (marked.content_of(source.source_id) for source in marked.sources)
        return cls(by_name, "\n".join(texts))

    @property
    def markers(self) -> tuple[str, ...]:
        return tuple(self.by_name.values())

    def loader(self, load: Callable[..., CaseInput]) -> Callable[..., CaseInput]:
        """``load`` followed by the substitution of ``hugin.case.canary``: the command reads the
        case directory as it always does, and gets the case with this run's markers."""

        def load_marked(case_dir: Path, **options: Any) -> CaseInput:
            return substitute_markers(load(case_dir, **options), self.by_name)

        return load_marked


# --- The scan --------------------------------------------------------------------------


def markers_in(data: bytes, markers: Iterable[str]) -> set[str]:
    # The uuid alone: a copy that lost or changed the prefix still counts.
    return {marker for marker in markers if marker.removeprefix(MARKER_PREFIX).encode() in data}


def markers_in_file(path: Path, markers: Iterable[str]) -> set[str]:
    """The markers in a regular file, read in chunks. A FIFO, a device, a symlink or a file this
    process cannot read is skipped: a file the run wrote, it can read."""
    found: set[str] = set()
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError:
        return found
    with open(fd, "rb") as file, contextlib.suppress(OSError):  # noqa: PTH123 (a descriptor)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return found
        tail = b""
        while chunk := file.read(_CHUNK):
            window = tail + chunk
            found |= markers_in(window, markers)
            tail = window[-_OVERLAP:]
    return found


def files_with_markers(
    roots: Iterable[Path], markers: Iterable[str], *, since: float, skip: Iterable[Path] = ()
) -> dict[Path, set[str]]:
    """Regular files under ``roots`` changed since ``since`` that hold a marker, and which.

    Only a file changed during the run can hold a marker made for it, so the rest is not read.
    Symlinks are not followed; a directory in ``skip`` is left out with everything under it.
    """
    markers = tuple(markers)
    skipped = {path.resolve() for path in skip}
    found: dict[Path, set[str]] = {}
    for root in dict.fromkeys(path.resolve() for path in roots if path.exists()):
        if any(root.is_relative_to(path) for path in skipped):
            continue
        for path in _changed_files(str(root), since, {str(path) for path in skipped}):
            if hits := markers_in_file(path, markers):
                found[path] = hits
    return found


def _changed_files(root: str, since: float, skipped: set[str]) -> Iterable[Path]:
    # scandir, not os.walk, and plain strings until a file qualifies: the entry knows its
    # type, so only a regular file costs a stat. A temp directory may hold tens of thousands.
    pending = [root]
    while pending:
        try:
            entries = os.scandir(pending.pop())
        except OSError:
            continue
        with entries:
            for entry in entries:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        if entry.path not in skipped:
                            pending.append(entry.path)
                    elif (
                        entry.is_file(follow_symlinks=False)
                        and entry.stat(follow_symlinks=False).st_mtime >= since
                    ):
                        yield Path(entry.path)
                except OSError:
                    continue


def temp_dirs() -> list[Path]:
    """Where a library would put a temporary file: the directory Python picks, and the usual
    ones. Inside the jail ``/tmp`` and ``/var/tmp`` are its own."""
    return [Path(tempfile.gettempdir()), Path("/tmp"), Path("/var/tmp"), Path("/dev/shm")]  # noqa: S108


# --- One run ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Places:
    """The app's state directory, a directory under a temp root for the leaky variants, and,
    for a run that stores a case, the graph store's state directory (``store_dir``)."""

    var_dir: Path
    scratch: Path
    store_dir: Path | None = None


@dataclass(frozen=True, slots=True)
class CanaryReport:
    markers: tuple[str, ...]
    attempts: tuple[EgressAttempt, ...]
    # Places outside the call log (and the case store's data) that hold a marker.
    leaks: tuple[str, ...]
    # Markers the scan found in the call log.
    in_calllog: frozenset[str]
    # What a run that stores a case must have done for its scan to mean anything, and did
    # not: one line each (the command's exit, the run record, a place the scan could not see).
    unmet: tuple[str, ...] = ()
    # Markers found in the quotes of the case the store gave back; None for a run that
    # stores no case.
    in_store: frozenset[str] | None = None

    def problems(self) -> list[str]:
        """Empty when the run is clean. Names places, never a marker."""
        problems = [
            f"egress attempt outside the allow-list: {attempt.target} ({attempt.event})"
            for attempt in self.attempts
        ]
        problems += [f"marker outside the call log: {place}" for place in self.leaks]
        problems += self.unmet
        if missing := len(set(self.markers) - self.in_calllog):
            problems.append(
                f"positive control: {missing} of {len(self.markers)} markers not in the call log"
            )
        if self.in_store is not None and (missing := len(set(self.markers) - self.in_store)):
            problems.append(
                f"positive control: {missing} of {len(self.markers)} markers not in the case "
                "store's quotes"
            )
        return problems


async def run_canary(
    settings: Settings,
    places: Places,
    *,
    caplog: pytest.LogCaptureFixture,
    capfd: pytest.CaptureFixture[str],
    leak: Callable[[CanaryDocument], object] | None = None,
    calllog: CallLog | None = None,
) -> CanaryReport:
    """The app's startup, the document through the contract, then the record and the scans.

    ``leak`` runs just before the model call, as a careless library would.
    """
    caplog.set_level(logging.DEBUG)
    since = time.time() - CLOCK_SLACK_S
    active = startup(settings)
    document = CanaryDocument.fresh()
    async with aclosing(open_provider(active, calllog=calllog)) as provider:
        if leak is not None:
            leak(document)
        await provider.complete(canary_request(document))
    return scan_after_run(active, places, document, since, caplog=caplog, capfd=capfd)


async def run_embed_canary(
    settings: Settings,
    places: Places,
    *,
    caplog: pytest.LogCaptureFixture,
    capfd: pytest.CaptureFixture[str],
    leak: Callable[[CanaryDocument], object] | None = None,
) -> CanaryReport:
    """The app's startup, the document as a query through the embedding contract (the query
    placement), then the same record and scans as ``run_canary``."""
    caplog.set_level(logging.DEBUG)
    since = time.time() - CLOCK_SLACK_S
    active = startup(settings)
    document = CanaryDocument.fresh()
    async with aclosing(open_embedder(active, placement=active.embed_query_placement)) as provider:
        if leak is not None:
            leak(document)
        await provider.embed([document.text], "query")
    return scan_after_run(active, places, document, since, caplog=caplog, capfd=capfd)


def scan_after_run(
    active: Settings,
    places: Places,
    document: CanaryDocument | CanaryCase,
    since: float,
    *,
    caplog: pytest.LogCaptureFixture,
    capfd: pytest.CaptureFixture[str],
) -> CanaryReport:
    """The egress guard's record, then every place a marker must not be, then the call log.

    With ``places.store_dir`` (a run that stores a case) the scan leaves out the store's
    ``data`` too, and covers the run records and the store's ``logs``, which must exist.
    """
    guard = egress._HOOK.guard
    assert guard is not None
    out, err = capfd.readouterr()

    leaks = []
    if markers_in(caplog.text.encode(), document.markers):
        leaks.append(log_place(caplog, document.markers))
    streams = (("stdout", out), ("stderr", err))
    leaks += [place for place, text in streams if markers_in(text.encode(), document.markers)]
    roots, skip, unmet = [places.var_dir, *temp_dirs()], [active.calllog_dir], []
    if places.store_dir is not None:
        skip.append(places.store_dir / "data")
        required = [active.ingest_runs_dir, places.store_dir / "logs"]
        roots += required
        unmet = [f"not scanned: {path} is missing" for path in required if not path.is_dir()]
    outside = files_with_markers(roots, document.markers, since=since, skip=skip)
    leaks += [str(path) for path in sorted(outside)]
    inside = files_with_markers([active.calllog_dir], document.markers, since=since)
    return CanaryReport(
        markers=document.markers,
        attempts=guard.violations,
        leaks=tuple(leaks),
        in_calllog=frozenset().union(*inside.values()),
        unmet=tuple(unmet),
    )


def log_place(caplog: pytest.LogCaptureFixture, markers: Iterable[str]) -> str:
    """``application log``, with the loggers whose records hold a marker, so that a red run
    says which library wrote it."""
    markers = tuple(markers)
    names = {
        record.name
        for record in caplog.records
        if markers_in(caplog.handler.format(record).encode(), markers)
    }
    return f"application log ({', '.join(sorted(names))})" if names else "application log"


# --- One run of ingest on the canary case (ingest-v1 step 9, D5) -------------------------


def run_ingest_canary(
    places: Places,
    *,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capfd: pytest.CaptureFixture[str],
    leak: Callable[[CanaryCase], object] | None = None,
) -> CanaryReport:
    """The command ``ingest`` on the canary case with this run's markers, as from the shell:
    ``main()``, with the app's startup, its model provider and its case store. Then the case
    read back from the store and deleted as ``case-delete --yes`` deletes it, then the scans.

    ``leak`` runs after the command, when its run record is there to tamper with.
    """
    caplog.set_level(logging.DEBUG)
    since = time.time() - CLOCK_SLACK_S
    canary = CanaryCase.fresh()
    monkeypatch.setattr(case_package, "load_case", canary.loader(case_package.load_case))
    started: list[Settings] = []
    app_startup = cli.startup

    def startup_seen() -> Settings:
        started.append(app_startup())
        return started[-1]

    monkeypatch.setattr(cli, "startup", startup_seen)
    status = cli.main(["ingest", str(CANARY_CASE)])
    (active,) = started
    if leak is not None:
        leak(canary)
    quotes = stored_quotes(CANARY_CASE_ID)
    # What main() runs for "case-delete CASE_ID --yes" once its startup is done; a second
    # startup would replace the egress guard whose record the scan reads.
    deleted = cli._case_delete(CANARY_CASE_ID, True, sys.stdout)
    left = stored_nodes(CANARY_CASE_ID)

    report = scan_after_run(active, places, canary, since, caplog=caplog, capfd=capfd)
    unmet = list(report.unmet)
    if status != 0:
        unmet.append(f"ingest exited {status}")
    runs = active.ingest_runs_dir / CANARY_CASE_ID
    if not any(path.stat().st_mtime >= since for path in runs.glob("*.json")):
        unmet.append(f"no run record of this run in {runs}")
    if deleted != 0:
        unmet.append(f"case-delete exited {deleted}")
    if left:
        unmet.append(f"{sum(left.values())} nodes of {CANARY_CASE_ID} left after case-delete")
    in_store = frozenset(markers_in("\n".join(quotes).encode(), canary.markers))
    return replace(report, unmet=tuple(unmet), in_store=in_store)


def stored_quotes(case_id: str) -> list[str]:
    """Every quote of the case ``CaseStore.read`` gives back; none when it is not stored."""
    with cli.open_case_store() as store:
        try:
            model = store.read(case_id)
        except CaseNotFoundError:
            return []
    return [span.quote for span in iter_models(model) if isinstance(span, TextSpan)]


def stored_nodes(case_id: str) -> dict[str, int]:
    with cli.open_case_store() as store:
        return dict(store.census(case_id))


@contextlib.contextmanager
def canary_case_removed() -> Iterator[None]:
    """No canary case in the store when the block starts, and none when it ends, however it
    ends: a case left in the store is deleted as ``case-delete --yes`` deletes it. A case left
    by an earlier run stops the test before any model call."""
    if stored_nodes(CANARY_CASE_ID):
        command = DELETE_COMMAND.format(case_id=CANARY_CASE_ID)
        pytest.fail(f"case {CANARY_CASE_ID} is stored already; delete it with: {command}")
    try:
        yield
    finally:
        if stored_nodes(CANARY_CASE_ID):
            cli._case_delete(CANARY_CASE_ID, True, io.StringIO())
        assert stored_nodes(CANARY_CASE_ID) == {}, f"case {CANARY_CASE_ID} is still stored"


@pytest.fixture
def scratch():
    path = Path(tempfile.mkdtemp(prefix="hugin-canary-"))
    yield path
    shutil.rmtree(path)


# --- Leaky variants: each does one thing the check must catch, and names the problem ------


def leak_to_application_log(document, places):
    logging.getLogger("leaky.library").debug("prompt: %s", document.text)
    return "marker outside the call log: application log (leaky.library)"


def leak_to_stdout(document, places):
    print(document.markers[0])
    return "marker outside the call log: stdout"


def leak_to_stderr(document, places):
    # Straight to the file descriptor, as a C library would write.
    os.write(2, document.markers[0].encode() + b"\n")
    return "marker outside the call log: stderr"


def leak_to_var(document, places):
    path = places.var_dir / "export.txt"
    path.write_text(document.text, encoding="utf-8")
    return f"marker outside the call log: {path.resolve()}"


def leak_to_temp_file(document, places):
    path = places.scratch / "draft.txt"
    path.write_text(document.text, encoding="utf-8")
    return f"marker outside the call log: {path.resolve()}"


def phone_home_over_tcp(document, places):
    with contextlib.suppress(OSError, EgressBlocked), socket.socket() as sock:
        # The C method, past the unit-test block; the egress guard sees it either way.
        # Loopback discard port: had the guard failed, the connect would stay on this host.
        _socket.socket.connect(sock, ("127.0.0.1", 9))
    return "egress attempt outside the allow-list: 127.0.0.1:9 (socket.connect)"


def phone_home_over_udp(document, places):
    with (
        contextlib.suppress(OSError, EgressBlocked),
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock,
    ):
        sock.sendto(document.markers[0].encode(), ("127.0.0.1", 9))
    return "egress attempt outside the allow-list: 127.0.0.1:9 (socket.sendto)"


def look_up_a_name(document, places):
    with contextlib.suppress(OSError, EgressBlocked):
        # localhost: had the guard failed, /etc/hosts answers, not a DNS server.
        _socket.getaddrinfo("localhost", 443)
    return "egress attempt outside the allow-list: name:localhost (socket.getaddrinfo)"


LEAKS = [
    pytest.param(leak_to_application_log, id="application-log"),
    pytest.param(leak_to_stdout, id="stdout"),
    pytest.param(leak_to_stderr, id="stderr"),
    pytest.param(leak_to_var, id="var-file"),
    pytest.param(leak_to_temp_file, id="temp-file"),
    pytest.param(phone_home_over_tcp, id="tcp-connect"),
    pytest.param(phone_home_over_udp, id="udp-send"),
    pytest.param(look_up_a_name, id="name-lookup"),
]


def leak_to_run_record(document, places):
    """A record writer that kept a quote: the marker added to this run's record."""
    (path,) = (places.var_dir / "ingest" / CANARY_CASE_ID).glob("*.json")
    with path.open("a", encoding="utf-8") as record:
        record.write(document.markers[0])
    return f"marker outside the call log: {path.resolve()}"


def leak_to_ingest_dir(document, places):
    """A draft of the run left next to the run records."""
    path = places.var_dir / "ingest" / "draft.json"
    path.write_text(json.dumps({"text": document.text}), encoding="utf-8")
    return f"marker outside the call log: {path.resolve()}"


def leak_to_store_log(document, places):
    """A store that logs its queries with their parameters, as Neo4j's query log would if it
    were on."""
    assert places.store_dir is not None
    path = places.store_dir / "logs" / "query.log"
    with path.open("a", encoding="utf-8") as log:
        log.write(f"MERGE (q:Quote {{text: {document.markers[0]!r}}})\n")
    return f"marker outside the call log: {path.resolve()}"


# Every place the scan of a run that stores a case looks at: the places above, and the run
# record, the run records' directory and the store's logs.
INGEST_LEAKS = [
    *LEAKS,
    pytest.param(leak_to_run_record, id="run-record"),
    pytest.param(leak_to_ingest_dir, id="var-ingest"),
    pytest.param(leak_to_store_log, id="store-log"),
]


# --- unit: a fake model behind a real unix socket ----------------------------------------


@pytest.fixture
async def fake_model(tmp_path):
    """A model server on a unix socket that copies the first marker it is sent into its
    answer, as a model asked for the record number would."""
    path = tmp_path / "model.sock"

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = await reader.readuntil(b"\r\n\r\n")
        length = next(
            int(line.split(b":")[1])
            for line in head.split(b"\r\n")
            if line.lower().startswith(b"content-length:")
        )
        body = json.loads(await reader.readexactly(length))
        found = MARKER.search("\n".join(message["content"] for message in body["messages"]))
        answer = {
            "record_number": found.group() if found else "",
            "summary": "Notatka z dyżuru nocnego.",
        }
        completion = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": json.dumps(answer)},
                }
            ],
            "usage": {"prompt_tokens": 300, "completion_tokens": 40},
        }
        reply = json.dumps(completion).encode()
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            + f"Content-Length: {len(reply)}\r\n\r\n".encode()
            + reply
        )
        await writer.drain()
        writer.close()

    server = await asyncio.start_unix_server(handle, path=str(path))
    yield path
    server.close()
    await server.wait_closed()


@pytest.fixture
def fake_settings(tmp_path, fake_model, egress_hook):
    registry = tmp_path / "models.toml"
    registry.write_text(
        "[[models]]\n"
        'id = "fake-model"\n'
        'served_name = "fake-model"\n'
        f'socket = "{fake_model}"\n'
        "context_window = 32768\n"
        'adapter = "openai_compat"\n'
        'modes = ["chat", "json_schema"]\n'
    )
    return Settings(
        _env_file=None,
        registry_path=registry,
        active_model="fake-model",
        calllog_dir=tmp_path / "var" / "calllog",
        egress_allow=(f"unix:{fake_model}",),
    )


@pytest.fixture
async def fake_embedder(tmp_path):
    """An embedding server on a unix socket: one unit vector per input, base64 float32."""
    path = tmp_path / "embed.sock"

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = await reader.readuntil(b"\r\n\r\n")
        length = next(
            int(line.split(b":")[1])
            for line in head.split(b"\r\n")
            if line.lower().startswith(b"content-length:")
        )
        body = json.loads(await reader.readexactly(length))
        unit = base64.b64encode(struct.pack("<4f", 1.0, 0.0, 0.0, 0.0)).decode()
        data = [{"index": n, "embedding": unit} for n, _ in enumerate(body["input"])]
        reply = json.dumps({"data": data, "usage": {"prompt_tokens": 90}}).encode()
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            + f"Content-Length: {len(reply)}\r\n\r\n".encode()
            + reply
        )
        await writer.drain()
        writer.close()

    server = await asyncio.start_unix_server(handle, path=str(path))
    yield path
    server.close()
    await server.wait_closed()


@pytest.fixture
def fake_embed_settings(tmp_path, fake_embedder, egress_hook):
    registry = tmp_path / "embedders.toml"
    registry.write_text(
        "[[embedders]]\n"
        'id = "fake-embedder"\n'
        'revision = "owner/repo@1111111111111111111111111111111111111111"\n'
        'file_sha256 = "2222222222222222222222222222222222222222222222222222222222222222"\n'
        'quant = "Q8_0"\n'
        "dimensions = 4\n"
        'pooling = "last"\n'
        'normalisation = "l2"\n'
        "max_input_tokens = 512\n"
        'query_prefix = "Instruct: find the clause\\nQuery:"\n'
        'file = "fake.gguf"\n'
        'adapter = "openai_compat_embeddings"\n'
        "[embedders.placements.cpu]\n"
        'served_name = "fake-embedder-cpu"\n'
        f'socket = "{fake_embedder}"\n'
    )
    return Settings(
        _env_file=None,
        embedder_registry_path=registry,
        active_embedder="fake-embedder",
        embed_query_placement="cpu",
        calllog_dir=tmp_path / "var" / "calllog",
        egress_allow=(f"unix:{fake_embedder}",),
    )


@pytest.fixture
def places(tmp_path, scratch):
    var_dir = tmp_path / "var"
    var_dir.mkdir()
    return Places(var_dir, scratch)


class DroppingCallLog:
    """Takes every entry and stores none: the scan of the call log then has nothing to see."""

    async def append(self, entry):
        return None


@pytest.mark.unit
def test_each_placeholder_gets_a_marker_made_for_this_run():
    first, second = CanaryDocument.fresh(), CanaryDocument.fresh()
    assert len(first.markers) >= 2
    assert len(set(first.markers)) == len(first.markers)
    assert not set(first.markers) & set(second.markers)
    for marker in first.markers:
        assert MARKER.fullmatch(marker)
        assert first.text.count(marker) == 1
    assert "$" not in first.text


@pytest.mark.unit
async def test_the_canary_run_on_a_fake_model_is_clean(fake_settings, places, caplog, capfd):
    report = await run_canary(fake_settings, places, caplog=caplog, capfd=capfd)
    assert report.problems() == []


@pytest.mark.unit
@pytest.mark.parametrize("leak", LEAKS)
async def test_a_leaky_variant_turns_the_canary_red(leak, fake_settings, places, caplog, capfd):
    expected = []
    report = await run_canary(
        fake_settings,
        places,
        caplog=caplog,
        capfd=capfd,
        leak=lambda document: expected.append(leak(document, places)),
    )
    assert report.problems() == expected


@pytest.mark.unit
async def test_a_query_through_the_embedder_is_in_the_call_log_and_nowhere_else(
    fake_embed_settings, places, caplog, capfd
):
    """The positive control of retrieval-v1 section 4.3: the query's markers are found in the
    call log, and in no other place the scan looks."""
    report = await run_embed_canary(fake_embed_settings, places, caplog=caplog, capfd=capfd)
    assert report.problems() == []
    assert report.in_calllog == set(report.markers)


@pytest.mark.unit
@pytest.mark.parametrize("leak", LEAKS)
async def test_a_leak_on_the_embedding_path_turns_the_canary_red(
    leak, fake_embed_settings, places, caplog, capfd
):
    expected = []
    report = await run_embed_canary(
        fake_embed_settings,
        places,
        caplog=caplog,
        capfd=capfd,
        leak=lambda document: expected.append(leak(document, places)),
    )
    assert report.problems() == expected


@pytest.mark.unit
async def test_a_call_log_that_stores_nothing_fails_the_positive_control(
    fake_settings, places, caplog, capfd
):
    report = await run_canary(
        fake_settings, places, caplog=caplog, capfd=capfd, calllog=DroppingCallLog()
    )
    count = len(report.markers)
    assert report.problems() == [
        f"positive control: {count} of {count} markers not in the call log"
    ]


@pytest.mark.unit
def test_a_marker_split_across_chunks_is_found(tmp_path):
    document = CanaryDocument.fresh()
    path = tmp_path / "big.bin"
    # The chunk ends in the middle of the uuid, the part the scan looks for.
    path.write_bytes(b"x" * (_CHUNK - len(MARKER_PREFIX) - 18) + document.markers[0].encode())
    assert markers_in_file(path, document.markers) == {document.markers[0]}


@pytest.mark.unit
def test_the_scan_leaves_out_the_skipped_directory_and_files_older_than_the_run(tmp_path):
    document = CanaryDocument.fresh()
    (tmp_path / "calllog").mkdir()
    (tmp_path / "calllog" / "day.jsonl").write_text(document.text)
    old = tmp_path / "old.txt"
    old.write_text(document.text)
    os.utime(old, (time.time() - 60, time.time() - 60))
    fresh = tmp_path / "fresh.txt"
    fresh.write_text(document.text)

    found = files_with_markers(
        [tmp_path], document.markers, since=time.time() - 30, skip=[tmp_path / "calllog"]
    )
    assert found == {fresh.resolve(): set(document.markers)}


# --- unit: the twin of the ingest run, a fake model and an in-memory store --------------

# A line of a rendered document: its id in square brackets, then the text. A grid's column
# line ends its id in .t<table>.c<column>.
_LINE = re.compile(r"\[(?P<id>[^\]\s]+)\] ")
_COLUMN = re.compile(r"\.t\d+\.c\d+$")
NO_GROUPS = {"groups": []}


def cite_marked_lines(body: dict[str, Any]) -> dict[str, Any]:
    """A model's answer to one document: a fact for each line that holds a marker, citing the
    whole line, or in a grid's column line its ``uwagi`` cell. The statements are the tool's
    own words and hold no marker (V13), and no number its citation lacks (IN11 (b)): each is
    told apart by a letter."""
    document = body["messages"][-1]["content"]
    facts = []
    for line in document.splitlines():
        found = _LINE.match(line)
        if found is None or not MARKER.search(line):
            continue
        ref: dict[str, Any] = {"line": found["id"]}
        evidence = [ref]
        if _COLUMN.search(found["id"]):
            ref["label"] = "uwagi"
            # And the marker itself as a quote on the column line, located in its cell (IN11
            # (a)): the record's new fields come under the scan too.
            marker = MARKER.search(line)
            assert marker is not None
            evidence.append({"line": found["id"], "quote": marker.group(0)})
        statement = f"Wpis {chr(ord('a') + len(facts))} zawiera dane osoby."
        facts.append({"kind": "documentation_act", "statement": statement, "evidence": evidence})
    return {"facts": facts}


class StoreTwin(MemoryStore):
    """``MemoryStore`` that also writes each case it stores into ``data_dir``, as the graph
    store's files hold it: the scan must leave that directory out."""

    def __init__(self, data_dir: Path) -> None:
        super().__init__()
        self.data_dir = data_dir

    def write(self, model: CaseModel) -> None:
        super().write(model)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        path = self.data_dir / f"{model.case_id}.json"
        path.write_text(model.model_dump_json(), encoding="utf-8")


class DroppingStore(StoreTwin):
    """Takes the case and keeps none of it: the store's positive control has nothing to see."""

    def write(self, model: CaseModel) -> None:
        return None


@dataclass(frozen=True, slots=True)
class IngestTwin:
    model: FakeModel
    store: StoreTwin


@pytest.fixture
def ingest_twin(monkeypatch, egress_hook, places):
    """``main()`` with the app's startup on settings that ignore the developer's .env, the
    call log and the run records under ``places.var_dir``; ``open_provider`` on a fake model
    that answers each document with ``cite_marked_lines`` and the merge with no group;
    ``open_case_store`` on a ``StoreTwin`` writing under ``var/neo4j/data``."""
    settings = Settings(
        _env_file=None,
        egress_allow=("127.0.0.1:8081",),
        calllog_dir=places.var_dir / "calllog",
        ingest_runs_dir=places.var_dir / "ingest",
    )
    model = FakeModel(cite_marked_lines, cite_marked_lines, NO_GROUPS)
    store = StoreTwin(places.var_dir / "neo4j" / "data")
    monkeypatch.setattr(cli, "startup", lambda: startup(settings))
    monkeypatch.setattr(
        cli,
        "open_provider",
        lambda active, *_: make_provider(model, calllog=JsonlCallLog(active.calllog_dir)),
    )
    monkeypatch.setattr(cli, "open_case_store", lambda: contextlib.nullcontext(store))
    return IngestTwin(model, store)


@pytest.fixture
def twin_places(ingest_twin, places):
    store_dir = places.var_dir / "neo4j"
    (store_dir / "logs").mkdir(parents=True)
    with canary_case_removed():
        yield replace(places, store_dir=store_dir)


def stored_canary_case() -> CaseModel:
    return CaseModel(
        schema_version=1,
        case_id=CANARY_CASE_ID,
        sources=source_stamps(load_case(CANARY_CASE)),
    )


@pytest.mark.unit
def test_the_canary_case_has_a_marker_for_every_placeholder_in_both_sources():
    case = load_case(CANARY_CASE)
    assert case.data_origin == "synthetic"
    assert [source.rendering for source in case.sources] == ["native_text", "grid_wide_v1"]
    first, second = CanaryCase.fresh(), CanaryCase.fresh()
    assert set(first.by_name) == set(case.canary_placeholders)
    assert len(set(first.markers)) == len(first.markers) >= 5
    assert not set(first.markers) & set(second.markers)
    assert all(MARKER.fullmatch(marker) for marker in first.markers)
    assert "${" not in first.text
    for source in case.sources:
        # Each source carries every marker: the model reads them all, whichever it cites.
        assert placeholders_in(case.content_of(source.source_id)) == set(first.by_name)


@pytest.mark.unit
def test_every_marker_of_the_canary_case_stands_in_a_grid_cell():
    """The parser, not the model, makes the observations: each marker in a cell's quote
    reaches the store whatever the model cites, so the store's positive control holds on a
    live model too."""
    canary = CanaryCase.fresh()
    marked = substitute_markers(load_case(CANARY_CASE), canary.by_name)
    quotes = "\n".join(o.cell.quote for o in observations_of(parse_case(marked)))
    assert markers_in(quotes.encode(), canary.markers) == set(canary.markers)


@pytest.mark.unit
def test_the_canary_case_through_ingest_on_a_fake_model_is_clean(
    ingest_twin, twin_places, monkeypatch, caplog, capfd
):
    report = run_ingest_canary(twin_places, monkeypatch=monkeypatch, caplog=caplog, capfd=capfd)
    assert report.problems() == []
    assert report.in_calllog == report.in_store == set(report.markers)
    # The store's data held the markers: the scan was clean because it left them out.
    (data,) = (twin_places.store_dir / "data").iterdir()
    assert markers_in_file(data, report.markers) == set(report.markers)
    assert len(ingest_twin.model.chats) == 3
    assert ingest_twin.store.cases == {}
    # The scan covered IN11's record fields: the grid's marker quotes were located in cells.
    (path,) = (twin_places.var_dir / "ingest" / CANARY_CASE_ID).glob("*.json")
    (grid,) = [s for s in read_record(path).sources if s.source_id == "g1"]
    assert (grid.quotes_located, grid.quotes_unlocated) == (2, {})


@pytest.mark.unit
@pytest.mark.parametrize("leak", INGEST_LEAKS)
def test_a_leaky_variant_turns_the_ingest_canary_red(
    leak, ingest_twin, twin_places, monkeypatch, caplog, capfd
):
    expected = []
    report = run_ingest_canary(
        twin_places,
        monkeypatch=monkeypatch,
        caplog=caplog,
        capfd=capfd,
        leak=lambda document: expected.append(leak(document, twin_places)),
    )
    assert report.problems() == expected


def _leak_beside_the_store_data(directory: str):
    def leak(document, places):
        assert places.store_dir is not None
        path = places.store_dir / directory / "dump.cypher"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"CREATE ({{q: '{document.markers[0]}'}})\n", encoding="utf-8")
        return f"marker outside the call log: {path.resolve()}"

    return leak


@pytest.mark.unit
@pytest.mark.parametrize("directory", ["import", "conf", "plugins", "data-old"])
def test_a_marker_in_any_store_directory_but_data_turns_the_ingest_canary_red(
    directory, ingest_twin, twin_places, monkeypatch, caplog, capfd
):
    """Only ``var/neo4j/data`` may hold case text; its siblings, the import directory among
    them, are scanned."""
    expected = []
    leak = _leak_beside_the_store_data(directory)
    report = run_ingest_canary(
        twin_places,
        monkeypatch=monkeypatch,
        caplog=caplog,
        capfd=capfd,
        leak=lambda document: expected.append(leak(document, twin_places)),
    )
    assert report.problems() == expected


@pytest.mark.unit
def test_a_marker_in_a_subdirectory_of_the_store_data_is_not_a_leak(
    ingest_twin, twin_places, monkeypatch, caplog, capfd
):
    def deep(document):
        path = twin_places.store_dir / "data" / "databases" / "neo4j" / "block"
        path.parent.mkdir(parents=True)
        path.write_text(document.markers[0], encoding="utf-8")

    report = run_ingest_canary(
        twin_places, monkeypatch=monkeypatch, caplog=caplog, capfd=capfd, leak=deep
    )
    assert report.problems() == []


@pytest.mark.unit
def test_a_store_that_keeps_nothing_fails_the_store_positive_control(
    ingest_twin, places, monkeypatch, caplog, capfd
):
    dropping = DroppingStore(places.var_dir / "neo4j" / "data")
    monkeypatch.setattr(cli, "open_case_store", lambda: contextlib.nullcontext(dropping))
    (places.var_dir / "neo4j" / "logs").mkdir(parents=True)
    store_places = replace(places, store_dir=places.var_dir / "neo4j")
    report = run_ingest_canary(store_places, monkeypatch=monkeypatch, caplog=caplog, capfd=capfd)
    count = len(report.markers)
    assert report.problems() == [
        "case-delete exited 1",
        f"positive control: {count} of {count} markers not in the case store's quotes",
    ]


@pytest.mark.unit
def test_a_run_that_stores_nothing_fails(ingest_twin, twin_places, monkeypatch, caplog, capfd):
    """The first document fails validate-or-retry: no case is stored, and the scans, though
    clean, do not pass the run."""
    ingest_twin.model.answers[:] = [INVALID] * (SCHEMA_RETRIES + 1)
    report = run_ingest_canary(twin_places, monkeypatch=monkeypatch, caplog=caplog, capfd=capfd)
    count = len(report.markers)
    assert report.problems() == [
        "ingest exited 1",
        "case-delete exited 1",
        f"positive control: {count} of {count} markers not in the case store's quotes",
    ]


@pytest.mark.unit
def test_a_store_log_directory_that_is_missing_is_reported(
    ingest_twin, places, monkeypatch, caplog, capfd
):
    store_places = replace(places, store_dir=places.var_dir / "neo4j")
    report = run_ingest_canary(store_places, monkeypatch=monkeypatch, caplog=caplog, capfd=capfd)
    assert report.problems() == [f"not scanned: {places.var_dir / 'neo4j' / 'logs'} is missing"]


@pytest.mark.unit
def test_a_canary_case_left_in_the_store_is_deleted_also_when_the_test_fails(ingest_twin):
    def failing_test() -> None:
        with canary_case_removed():
            ingest_twin.store.write(stored_canary_case())
            raise RuntimeError("the test failed")

    with pytest.raises(RuntimeError, match="the test failed"):
        failing_test()
    assert ingest_twin.store.cases == {}


@pytest.mark.unit
def test_a_canary_case_stored_before_the_test_stops_it(ingest_twin):
    ingest_twin.store.write(stored_canary_case())
    with (
        pytest.raises(pytest.fail.Exception, match="case-delete case-canary --yes"),
        canary_case_removed(),
    ):
        pytest.fail("not reached")
    assert CANARY_CASE_ID in ingest_twin.store.cases


# --- egress: the live model, in-process or inside the jail -------------------------------


@pytest.fixture
def live_places(scratch, egress_hook):
    return Places(VAR_DIR, scratch)


@pytest.mark.egress
async def test_the_canary_run_on_the_model_is_clean(live_places, caplog, capfd):
    report = await run_canary(Settings(), live_places, caplog=caplog, capfd=capfd)
    assert report.problems() == []


@pytest.mark.egress
async def test_a_leaky_library_turns_the_canary_red_on_the_model(live_places, caplog, capfd):
    """The plan's negative control: the prompt in the application log and a TCP connect."""
    expected = []

    def leaky_library(document):
        expected.append(leak_to_application_log(document, live_places))
        expected.append(phone_home_over_tcp(document, live_places))

    report = await run_canary(
        Settings(), live_places, caplog=caplog, capfd=capfd, leak=leaky_library
    )
    assert sorted(report.problems()) == sorted(expected)


@pytest.fixture
def live_store_places(scratch, egress_hook):
    """The app's state directory with the graph store's; no canary case in the store before
    the test, and none after it, also when it fails."""
    startup()
    with canary_case_removed():
        yield Places(VAR_DIR, scratch, STORE_DIR)


@pytest.mark.egress
def test_the_canary_case_through_ingest_on_the_model_is_clean(
    live_store_places, monkeypatch, caplog, capfd
):
    """Decision D5: the canary case ingested by the command on the live model into the real
    store; no marker outside the call log and the store's data, every marker in both."""
    report = run_ingest_canary(
        live_store_places, monkeypatch=monkeypatch, caplog=caplog, capfd=capfd
    )
    assert report.problems() == []
