"""Package 0.4: the call log — entries written ahead, their hashes and the JSONL store."""

import asyncio
import hashlib
import json
import os
import stat
from datetime import UTC, date, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from hugin.calllog import (
    Body,
    CallLogError,
    CallRecord,
    JsonlCallLog,
    OutcomeEntry,
    RequestEntry,
    pair_entries,
)

pytestmark = pytest.mark.unit

PANGRAM = "Zażółć gęślą jaźń. ZAŻÓŁĆ GĘŚLĄ JAŹŃ."
AT = datetime(2026, 10, 20, 12, 0, tzinfo=UTC)
CALL = "a" * 32


def make_request(**changes):
    fields = {
        "call_id": CALL,
        "started_at": AT,
        "model_id": "test-model",
        "config_version": "c" * 64,
        "adapter": "openai_compat",
        "endpoint": "http://127.0.0.1:8081/v1",
        "body": Body.of(json.dumps({"q": PANGRAM}, ensure_ascii=False).encode()),
    }
    fields.update(changes)
    return RequestEntry(**fields)


def make_outcome(**changes):
    fields = {
        "call_id": CALL,
        "started_at": AT,
        "status": "ok",
        "http_status": 200,
        "body": Body.of(b'{"choices": []}'),
        "latency_ms": 12,
    }
    fields.update(changes)
    return OutcomeEntry(**fields)


def mode(path):
    return stat.S_IMODE(path.stat().st_mode)


@pytest.fixture
def no_umask():
    """Umask 0 for the test, so any mode narrower than 0666/0777 comes from the code."""
    previous = os.umask(0)
    yield
    os.umask(previous)


# --- Body: verbatim bytes and their hash ---------------------------------------------


def test_utf8_body_is_stored_as_text_and_the_hash_recomputes():
    data = PANGRAM.encode()
    body = Body.of(data)
    assert body.text == PANGRAM
    assert body.encoding == "utf-8"
    assert body.sha256 == hashlib.sha256(data).hexdigest()
    assert body.raw() == data


def test_non_utf8_body_is_stored_as_base64_and_stays_exact():
    data = b"\xff\xfe" + "zażółć".encode("cp1250")
    body = Body.of(data)
    assert body.encoding == "base64"
    assert body.raw() == data
    assert body.sha256 == hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize(
    "fields",
    [
        {"text": PANGRAM + " ", "sha256": hashlib.sha256(PANGRAM.encode()).hexdigest()},
        {"text": "not base64!", "encoding": "base64", "sha256": "0" * 64},
        {"text": "x", "sha256": "short"},
    ],
)
def test_a_body_whose_hash_does_not_match_is_refused(fields):
    with pytest.raises(ValidationError):
        Body(**fields)


# --- Entries -------------------------------------------------------------------------


def test_entries_round_trip_through_json():
    for entry in (make_request(), make_outcome()):
        assert type(entry).model_validate_json(entry.model_dump_json()) == entry


def test_an_entry_says_what_it_is_first():
    assert make_request().model_dump_json().startswith('{"entry":"request","call_id":')
    assert make_outcome().model_dump_json().startswith('{"entry":"outcome","call_id":')


def test_started_at_must_be_utc():
    with pytest.raises(ValidationError, match="UTC"):
        make_request(started_at=datetime(2026, 10, 20, 14, 0, tzinfo=timezone(timedelta(hours=2))))
    with pytest.raises(ValidationError):
        make_outcome(started_at=datetime(2026, 10, 20, 12, 0))  # noqa: DTZ001


@pytest.mark.parametrize(
    ("make", "changes"),
    [
        (make_outcome, {"status": "ok", "error": "something"}),
        (make_outcome, {"status": "unreachable", "error": None}),
        (make_outcome, {"status": "invalid_output", "error": "x"}),
        (make_outcome, {"entry": "request"}),
        (make_request, {"call_id": "not-hex"}),
        (make_request, {"config_version": "short"}),
    ],
)
def test_inconsistent_entries_are_refused(make, changes):
    with pytest.raises(ValidationError):
        make(**changes)


def test_a_request_names_its_operation_and_is_a_chat_call_by_default():
    assert make_request().operation == "chat"
    assert make_request(operation="tokenize").operation == "tokenize"
    with pytest.raises(ValidationError):
        make_request(operation="embed")
    line = json.loads(make_request(operation="tokenize").model_dump_json())
    assert line["operation"] == "tokenize"


def test_a_request_written_before_the_operation_field_reads_as_chat(tmp_path):
    """Additive change (2026-10-27): a day file of phase 0 reads unchanged."""
    old = make_request().model_dump(mode="json")
    del old["operation"]
    outcome = make_outcome().model_dump(mode="json")
    path = JsonlCallLog(tmp_path).path_for(AT.date())
    path.write_text(json.dumps(old) + "\n" + json.dumps(outcome) + "\n", encoding="utf-8")
    path.chmod(0o600)
    (call,) = JsonlCallLog(tmp_path).read(AT.date())
    assert call.request.operation == "chat"
    assert call.request.body == make_request().body


# --- Pairing: a call is its request and, when recorded, its outcome --------------------


def test_a_request_and_its_outcome_pair_up():
    (call,) = pair_entries([make_request(), make_outcome()])
    assert call == CallRecord(request=make_request(), outcome=make_outcome())
    assert call.call_id == CALL


def test_a_request_without_an_outcome_is_a_call_whose_end_is_unknown():
    (call,) = pair_entries([make_request()])
    assert call.outcome is None


def test_calls_keep_the_order_of_their_requests():
    first, second = "1" * 32, "2" * 32
    calls = pair_entries(
        [
            make_request(call_id=first),
            make_request(call_id=second),
            make_outcome(call_id=second),
            make_outcome(call_id=first, status="timeout", error="timeout: ReadTimeout"),
        ]
    )
    assert [call.call_id for call in calls] == [first, second]
    assert [call.outcome.status for call in calls] == ["timeout", "ok"]


@pytest.mark.parametrize(
    ("entries", "reason"),
    [
        ([make_outcome()], "an outcome without its request"),
        ([make_outcome(), make_request()], "an outcome without its request"),
        ([make_request(), make_request()], "a second request"),
        ([make_request(), make_outcome(), make_outcome()], "a second outcome"),
        (
            [make_request(), make_outcome(started_at=AT + timedelta(seconds=1))],
            "the outcome names another start",
        ),
    ],
)
def test_entries_that_do_not_pair_are_a_damaged_log(entries, reason):
    with pytest.raises(CallLogError, match=reason):
        pair_entries(entries)


# --- JsonlCallLog --------------------------------------------------------------------


async def test_append_creates_an_owner_only_day_file(tmp_path, no_umask):
    log = JsonlCallLog(tmp_path / "var" / "calllog")
    await log.append(make_request())
    await log.append(make_outcome())

    path = tmp_path / "var" / "calllog" / "2026-10-20.jsonl"
    assert log.path_for(date(2026, 10, 20)) == path
    assert mode(path) == 0o600
    assert mode(path.parent) == 0o700
    assert log.read(date(2026, 10, 20)) == [
        CallRecord(request=make_request(), outcome=make_outcome())
    ]


async def test_entries_are_appended_one_per_line_in_order(tmp_path):
    log = JsonlCallLog(tmp_path)
    await log.append(make_request())
    await log.append(make_outcome())
    lines = (tmp_path / "2026-10-20.jsonl").read_bytes().splitlines()
    assert [json.loads(line)["entry"] for line in lines] == ["request", "outcome"]


async def test_the_day_is_the_utc_day_of_the_start(tmp_path):
    log = JsonlCallLog(tmp_path)
    late = datetime(2026, 10, 20, 23, 59, 59, tzinfo=UTC)
    early = datetime(2026, 10, 21, 0, 0, tzinfo=UTC)
    for call_id, started_at in (("1" * 32, late), ("2" * 32, early)):
        await log.append(make_request(call_id=call_id, started_at=started_at))
        await log.append(make_outcome(call_id=call_id, started_at=started_at))
    assert [call.call_id for call in log.read(date(2026, 10, 20))] == ["1" * 32]
    assert [call.call_id for call in log.read(date(2026, 10, 21))] == ["2" * 32]


async def test_file_holds_readable_utf8_and_the_hashes_recompute_from_it(tmp_path):
    """Read with plain json, not our models: the check does not depend on our own reader."""
    log = JsonlCallLog(tmp_path)
    await log.append(make_request())
    await log.append(make_outcome())
    raw = (tmp_path / "2026-10-20.jsonl").read_bytes()
    assert PANGRAM.encode() in raw

    for line in raw.splitlines():
        body = json.loads(line)["body"]
        assert hashlib.sha256(body["text"].encode()).hexdigest() == body["sha256"]


async def test_line_breaks_in_content_keep_one_entry_per_line(tmp_path):
    log = JsonlCallLog(tmp_path)
    content = "pierwsza\nlinia\r\ndruga\u2028trzecia\u2029czwarta\x85piąta"
    await log.append(make_request(body=Body.of(content.encode())))
    await log.append(make_outcome())
    assert (tmp_path / "2026-10-20.jsonl").read_bytes().count(b"\n") == 2
    assert log.read(AT.date())[0].request.body.text == content


async def test_concurrent_appends_do_not_interleave(tmp_path):
    log = JsonlCallLog(tmp_path)
    big = Body.of(("ż" * 50_000).encode())
    entries = [make_request(call_id=f"{n:032x}", body=big) for n in range(40)]
    await asyncio.gather(*(log.append(entry) for entry in entries))
    assert sorted(call.call_id for call in log.read(AT.date())) == sorted(
        entry.call_id for entry in entries
    )


async def test_an_existing_file_open_to_others_is_refused_and_left_alone(tmp_path):
    path = tmp_path / "2026-10-20.jsonl"
    path.write_bytes(b"")
    path.chmod(0o644)
    with pytest.raises(CallLogError, match="chmod 600"):
        await JsonlCallLog(tmp_path).append(make_request())
    assert path.read_bytes() == b""
    assert mode(path) == 0o644


async def test_a_symlink_in_place_of_the_day_file_is_refused(tmp_path):
    target = tmp_path / "elsewhere.txt"
    target.write_bytes(b"")
    # Owner-only, so the mode check would let it through: only O_NOFOLLOW stops it.
    target.chmod(0o600)
    (tmp_path / "2026-10-20.jsonl").symlink_to(target)
    with pytest.raises(CallLogError):
        await JsonlCallLog(tmp_path).append(make_request())
    assert target.read_bytes() == b""


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes anyway")
async def test_an_unwritable_directory_is_a_call_log_error(tmp_path):
    tmp_path.chmod(0o500)
    try:
        with pytest.raises(CallLogError, match="Permission denied"):
            await JsonlCallLog(tmp_path / "calllog").append(make_request())
    finally:
        tmp_path.chmod(0o700)


async def test_a_file_where_the_directory_should_be_is_a_call_log_error(tmp_path):
    (tmp_path / "calllog").write_text("")
    with pytest.raises(CallLogError):
        await JsonlCallLog(tmp_path / "calllog").append(make_request())


def test_a_day_without_calls_reads_as_empty(tmp_path):
    assert JsonlCallLog(tmp_path / "absent").read(AT.date()) == []


async def test_a_damaged_line_is_named_on_read(tmp_path):
    log = JsonlCallLog(tmp_path)
    await log.append(make_request())
    path = tmp_path / "2026-10-20.jsonl"
    path.write_bytes(path.read_bytes().replace(PANGRAM.encode(), b"edited"))
    with pytest.raises(CallLogError, match="line 1: not a valid entry"):
        log.read(AT.date())


async def test_entries_that_do_not_pair_are_named_on_read(tmp_path):
    log = JsonlCallLog(tmp_path)
    await log.append(make_outcome())
    with pytest.raises(CallLogError, match=r"2026-10-20\.jsonl: call a+: an outcome without"):
        log.read(AT.date())
