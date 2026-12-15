"""Package 1.0: the provenance value types (TimeStamp, RoleRef, TextSpan, the review block)."""

from datetime import UTC, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from hugin.case.values import (
    QUOTE_CHARS,
    ByHuman,
    ByTool,
    CitedTimeStamp,
    Derived,
    ReviewDecision,
    RoleRef,
    TextSpan,
    TimeStamp,
    check_order,
)

pytestmark = pytest.mark.unit

CET = timezone(timedelta(hours=1))
CEST = timezone(timedelta(hours=2))
AT = datetime(2026, 3, 16, 2, 0, tzinfo=CET)
REVIEWER = RoleRef(role_id="role.pelnomocnik_ds_jakosci", role_basis="operator_supplied")
OTHER_REVIEWER = RoleRef(role_id="role.ordynator", role_basis="operator_supplied")


def span(**changes):
    fields = {"source_id": "s01", "char_start": 10, "char_end": 14, "quote": "ok. "}
    fields.update(changes)
    return TextSpan(**fields)


def minute(moment, **changes):
    """An exact minute: from :00 to :59 (inclusive end)."""
    fields = {
        "as_written": moment.strftime("%H:%M"),
        "start": moment,
        "end": moment.replace(second=59),
        "precision": "minute",
        "basis": "stated_in_text",
    }
    return TimeStamp(**(fields | changes))


# --- TextSpan (V8) -------------------------------------------------------------------------


def test_span_valid_with_polish_quote():
    quote = "gorączka"
    s = span(char_start=3, char_end=11, quote=quote, prefix="ła ", section_hint="Dekursus")
    assert s.char_end - s.char_start == len(quote)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"char_start": -1, "char_end": 3, "quote": "abcd"}, "greater than or equal"),
        ({"char_start": 5, "char_end": 5, "quote": "a"}, "greater than char_start"),
        ({"char_start": 6, "char_end": 5, "quote": "a"}, "greater than char_start"),
        ({"quote": ""}, "at least 1"),
        ({"char_end": 20}, "length differs"),
        ({"prefix": "x" * 33}, "at most 32"),
        ({"suffix": ""}, "at least 1"),
        ({"content_sha256": "ABC"}, "pattern"),
        ({"source_id": "../s01"}, "pattern"),
        ({"char_start": 0, "char_end": 3, "quote": "a\u0301b"}, "not normalised"),  # NFD
        ({"char_start": 0, "char_end": 3, "quote": "a\r\nb"[:3]}, "not normalised"),
        ({"prefix": "e\u0328 "}, "not normalised"),
        ({"suffix": "\r"}, "not normalised"),
    ],
)
def test_span_rejected(changes, message):
    with pytest.raises(ValidationError, match=message):
        span(**changes)


def test_span_length_counts_code_points_not_bytes():
    quote = "żółć"  # 4 code points, 8 bytes in UTF-8
    assert span(char_start=0, char_end=4, quote=quote).quote == quote
    with pytest.raises(ValidationError, match="length differs"):
        span(char_start=0, char_end=len(quote.encode()), quote=quote)


def test_span_quote_length_is_bounded():
    quote = "a" * QUOTE_CHARS
    assert span(char_start=0, char_end=QUOTE_CHARS, quote=quote)
    with pytest.raises(ValidationError, match=f"at most {QUOTE_CHARS}"):
        span(char_start=0, char_end=QUOTE_CHARS + 1, quote=quote + "a")


def test_case_text_stays_out_of_repr():
    shown = repr(span(quote="tajne", char_end=15, prefix="ukryte", section_hint="naglowek"))
    assert "tajne" not in shown
    assert "ukryte" not in shown
    assert "naglowek" not in shown
    assert "char_start=10" in shown
    role = RoleRef(
        as_written="lek. Nazwisko", role_label="koordynator", role_basis="stated_in_text"
    )
    assert "Nazwisko" not in repr(role)
    assert "koordynator" not in repr(role)
    assert "05:12" not in repr(minute(AT.replace(hour=5, minute=12)))


def test_models_are_frozen():
    s = span()
    with pytest.raises(ValidationError, match="frozen"):
        s.quote = "inny"


# --- TimeStamp (V6) ------------------------------------------------------------------------


def test_timestamp_exact_minute_and_wider_readings():
    assert minute(AT).end == AT.replace(second=59)
    night = TimeStamp(
        as_written="w nocy",
        start=AT - timedelta(hours=4),
        end=AT + timedelta(hours=4),
        precision="part_of_day",
        basis="derived",
    )
    assert night.precision == "part_of_day"
    approx = TimeStamp(
        as_written="ok. 2:00",
        start=AT - timedelta(minutes=15),
        end=AT + timedelta(minutes=15),
        precision="minute",
        approximate=True,
        basis="stated_in_text",
    )
    assert approx.approximate  # an approximate time is not held to one unit
    before_three = TimeStamp(as_written="przed trzecią", end=AT, precision="hour", basis="derived")
    assert before_three.start is None


def test_timestamp_unknown_without_values():
    assert TimeStamp(precision="unknown", basis="unknown").start is None


@pytest.mark.parametrize(
    ("precision", "start", "end"),
    [
        ("second", datetime(2026, 3, 16, 21, 47, 13, tzinfo=CET), None),
        ("minute", AT, AT.replace(second=59)),
        ("hour", AT, AT.replace(minute=59, second=59)),
        ("day", AT.replace(hour=0), AT.replace(hour=23, minute=59, second=59)),
        ("month", AT.replace(day=1, hour=0), AT.replace(day=31, hour=23, minute=59, second=59)),
        # The day the clocks go forward in Europe/Warsaw: 23 hours, still one day.
        (
            "day",
            datetime(2026, 3, 29, 0, 0, tzinfo=CET),
            datetime(2026, 3, 29, 23, 59, 59, tzinfo=CEST),
        ),
    ],
)
def test_timestamp_one_unit_with_inclusive_end(precision, start, end):
    stamp = TimeStamp(start=start, end=end or start, precision=precision, basis="system_metadata")
    assert stamp.precision == precision


@pytest.mark.parametrize(
    ("precision", "start", "end"),
    [
        ("second", AT, AT + timedelta(seconds=1)),
        ("minute", AT, AT),  # the end of a minute is :59
        ("minute", AT.replace(second=30), AT.replace(second=59)),
        ("hour", AT, AT.replace(minute=59)),
        ("day", AT.replace(hour=0), AT.replace(day=17, hour=0)),  # next midnight is not in it
        ("month", AT.replace(day=1, hour=0), AT.replace(day=30, hour=23, minute=59, second=59)),
        ("minute", AT.replace(microsecond=1), AT.replace(second=59, microsecond=1)),
        ("hour", AT, AT.replace(minute=59, second=59).astimezone(CEST)),
        # Same wall clock, in order on the time line, but two offsets inside one hour.
        ("hour", AT.replace(tzinfo=CEST), AT.replace(minute=59, second=59)),
    ],
)
def test_timestamp_interval_not_one_unit_is_refused(precision, start, end):
    with pytest.raises(ValidationError, match=r"exactly one|one UTC offset"):
        TimeStamp(start=start, end=end, precision=precision, basis="system_metadata")


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"start": AT, "end": AT - timedelta(minutes=1)}, "start is after end"),
        ({"precision": "unknown", "start": AT}, "takes no start or end"),
        ({"basis": "stated_in_text", "as_written": None}, "as_written"),
        ({"basis": "derived", "as_written": None}, "as_written"),
        ({"start": datetime(2026, 3, 16, 2, 0)}, "timezone"),  # noqa: DTZ001 - naive on purpose
        ({"precision": "week"}, "Input should be"),
        ({"basis": "guessed"}, "Input should be"),
        ({"as_written": "x" * 257}, "at most 256"),
    ],
)
def test_timestamp_rejected(fields, message):
    base = {"as_written": "02:00", "precision": "part_of_day", "basis": "stated_in_text"}
    with pytest.raises(ValidationError, match=message):
        TimeStamp(**(base | fields))


def test_timestamp_order_is_checked_in_real_time_across_a_clock_change():
    # 2026-10-25 in Europe/Warsaw: 02:30 happens twice. With one ZoneInfo object Python
    # compares wall clocks, so fold=1 (the second 02:30, an hour later) is not "after".
    warsaw = ZoneInfo("Europe/Warsaw")
    later = datetime(2026, 10, 25, 2, 30, fold=1, tzinfo=warsaw)
    earlier = datetime(2026, 10, 25, 2, 30, fold=0, tzinfo=warsaw)
    with pytest.raises(ValidationError, match="start is after end"):
        TimeStamp(start=later, end=earlier, precision="part_of_day", basis="system_metadata")


def test_as_written_equals_the_quote_of_its_span():
    quoted = span(char_start=0, char_end=5, quote="02:00")
    assert minute(AT, span=quoted).span == quoted
    with pytest.raises(ValidationError, match="equal the quote"):
        minute(AT, as_written="2:00", span=quoted)
    with pytest.raises(ValidationError, match="equal the quote"):
        TimeStamp(start=AT, end=AT, precision="second", basis="system_metadata", span=quoted)


def test_timestamp_errors_do_not_echo_the_input():
    with pytest.raises(ValidationError, match="precision") as caught:
        TimeStamp(as_written="tajne 02:00", precision="week", basis="stated_in_text")
    assert "tajne" not in str(caught.value)


def test_cited_timestamp_needs_a_span_for_a_textual_basis():
    with pytest.raises(ValidationError, match="needs a span"):
        CitedTimeStamp(as_written="02:00", precision="part_of_day", basis="derived")
    quoted = span(char_start=0, char_end=5, quote="02:00")
    assert CitedTimeStamp(**(minute(AT).model_dump() | {"span": quoted})).span == quoted
    # A time the operator supplied, or one from system metadata, is not quoted from a text.
    CitedTimeStamp(start=AT, end=AT, precision="second", basis="operator_supplied")


def test_period_order_uses_the_widest_reading():
    before_three = TimeStamp(
        as_written="przed trzecią", end=AT + timedelta(hours=1), precision="hour", basis="derived"
    )
    at_two = TimeStamp(start=AT, end=AT, precision="second", basis="system_metadata")
    # The start has no lower bound, so it may lie before 02:00: not refused.
    check_order(before_three, at_two, "the period")
    later = TimeStamp(
        start=AT + timedelta(hours=2),
        end=AT + timedelta(hours=2),
        precision="second",
        basis="unknown",
    )
    with pytest.raises(ValueError, match="starts after it ends"):
        check_order(later, at_two, "the period")
    # Equal instants in two offsets are not "after".
    same = TimeStamp(
        start=AT.astimezone(UTC), end=AT.astimezone(UTC), precision="second", basis="unknown"
    )
    check_order(same, at_two, "the period")


# --- RoleRef (V7) --------------------------------------------------------------------------


def test_role_with_basis():
    role = RoleRef(as_written="lek.", role_id="role.lekarz_dyzurny", role_basis="assigned_by_tool")
    assert role.role_id == "role.lekarz_dyzurny"


def test_role_alias_is_stored_as_the_canonical_id():
    role = RoleRef(role_id="role.pielegniarka_dyzurna", role_basis="stated_in_text")
    assert role.role_id == "role.pielegniarka_opiekujaca_sie_pacjentem"


def test_role_outside_the_vocabulary_goes_to_role_label():
    role = RoleRef(
        as_written="koordynator transportu",
        role_label="koordynator transportu",
        role_basis="stated_in_text",
    )
    assert role.role_id is None


def test_role_as_written_only():
    assert RoleRef(as_written="piel. A.K.").role_basis is None


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"role_id": "role.lekarz_dyzurny"}, "role_basis"),
        ({"role_label": "koordynator"}, "role_basis"),
        ({"role_id": "role.nie_ma_takiej", "role_basis": "stated_in_text"}, "not a role id"),
        ({"role_id": "other", "role_basis": "stated_in_text"}, "not a role id"),
        (
            {"role_id": "role.lekarz_dyzurny", "role_label": "x", "role_basis": "stated_in_text"},
            "not beside role_id",
        ),
        ({"as_written": "lek.", "role_basis": "stated_in_text"}, "role_basis without"),
        ({}, "names nothing"),
        ({"person_ref": "${lekarz_1}"}, "pattern"),
        ({"person_ref": "HM-CANARY-1234"}, "canary marker"),
        ({"person_ref": "p-12345678901"}, "PESEL"),
        ({"role_label": "lek. ${lekarz_1}", "role_basis": "assigned_by_tool"}, "placeholder"),
        ({"role_label": "HM-CANARY-x", "role_basis": "assigned_by_tool"}, "canary marker"),
    ],
)
def test_role_rejected(fields, message):
    with pytest.raises(ValidationError, match=message):
        RoleRef(**fields)


def test_role_person_ref_is_a_pseudonym():
    assert RoleRef(as_written="lek.", person_ref="lekarz-1").person_ref == "lekarz-1"


# --- Produced by ---------------------------------------------------------------------------


def test_by_tool_component_carries_a_version():
    assert ByTool(component="grid-parser-v1").component == "grid-parser-v1"
    assert ByTool(model_id="test-model").component is None
    for bad in ("grid-parser", "Grid-v1", "grid parser v1"):
        with pytest.raises(ValidationError, match="pattern"):
            ByTool(component=bad)


def derived(**changes):
    fields = {"produced_by": ByTool(model_id="test-model", run_id="run-1")}
    fields.update(changes)
    return Derived(**fields)


def test_produced_by_human_needs_the_person():
    assert derived(produced_by=ByHuman(person=REVIEWER)).produced_by.kind == "human"
    with pytest.raises(ValidationError, match="person"):
        derived(produced_by={"kind": "human"})
    with pytest.raises(ValidationError, match="Extra inputs"):
        derived(produced_by={"kind": "tool", "person": REVIEWER.model_dump()})


# --- The provenance block (V12) ------------------------------------------------------------


def decision(state, days, by=REVIEWER):
    return ReviewDecision(state=state, reviewed_by=by, reviewed_at=AT + timedelta(days=days))


def test_new_item_is_a_proposal():
    item = derived()
    assert item.review_state == "proposal"
    assert item.reviewed_by is None


def test_accepted_with_a_human_reviewer_and_time():
    item = derived(review_state="accepted", reviewed_by=REVIEWER, reviewed_at=AT)
    assert item.review_state == "accepted"


@pytest.mark.parametrize(
    "changes",
    [
        {"review_state": "accepted"},
        {"review_state": "accepted", "reviewed_by": REVIEWER},
        {"review_state": "accepted", "reviewed_at": AT},
        {"review_state": "rejected", "reviewed_at": AT},
    ],
)
def test_accepted_or_rejected_without_human_or_time_is_refused(changes):
    with pytest.raises(ValidationError, match="human reviewer and a review time"):
        derived(**changes)


def test_a_bytool_record_is_not_a_reviewer():
    # The type stops the tool's own record. A RoleRef with any words would pass: nothing in
    # it proves a human (the review note's open point, until logins exist).
    with pytest.raises(ValidationError, match="reviewed_by"):
        derived(review_state="accepted", reviewed_by=ByTool(model_id="m"), reviewed_at=AT)


def test_new_proposal_carries_no_review():
    with pytest.raises(ValidationError, match="new proposal has no reviewer"):
        derived(reviewed_by=REVIEWER)
    with pytest.raises(ValidationError, match="new proposal has no reviewer"):
        derived(reviewed_at=AT)


def test_review_history_keeps_earlier_decisions_in_order():
    item = derived(
        review_state="rejected",
        reviewed_by=OTHER_REVIEWER,
        reviewed_at=AT + timedelta(days=1),
        review_history=(decision("accepted", 0),),
    )
    assert item.review_history[0].state == "accepted"


def test_a_person_may_withdraw_a_decision():
    withdrawn = derived(
        review_state="proposal",
        reviewed_by=OTHER_REVIEWER,
        reviewed_at=AT + timedelta(days=1),
        review_history=(decision("accepted", 0),),
    )
    assert withdrawn.review_state == "proposal"
    # Accepted again later: the withdrawal stays in the history.
    again = derived(
        review_state="accepted",
        reviewed_by=REVIEWER,
        reviewed_at=AT + timedelta(days=2),
        review_history=(decision("accepted", 0), decision("proposal", 1, OTHER_REVIEWER)),
    )
    assert [d.state for d in again.review_history] == ["accepted", "proposal"]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (
            {"review_state": "proposal", "review_history": (decision("accepted", 0),)},
            "human reviewer and a review time",
        ),
        (
            {
                "review_state": "accepted",
                "reviewed_by": REVIEWER,
                "reviewed_at": AT + timedelta(days=1),
                "review_history": (decision("proposal", 0),),
            },
            "first review decision cannot be a withdrawal",
        ),
        (
            {
                "review_state": "proposal",
                "reviewed_by": REVIEWER,
                "reviewed_at": AT + timedelta(days=2),
                "review_history": (decision("accepted", 0), decision("proposal", 1)),
            },
            "follows a decision",
        ),
        (
            {
                "review_state": "rejected",
                "reviewed_by": REVIEWER,
                "reviewed_at": AT + timedelta(days=1),
                "review_history": (decision("accepted", 2),),
            },
            "time order",
        ),
        (
            {
                "review_state": "rejected",
                "reviewed_by": REVIEWER,
                "reviewed_at": AT + timedelta(days=3),
                "review_history": (decision("accepted", 2), decision("rejected", 1)),
            },
            "time order",
        ),
    ],
)
def test_review_history_rules(changes, message):
    with pytest.raises(ValidationError, match=message):
        derived(**changes)


def test_review_times_are_compared_in_utc():
    # The second 02:30 of 2026-10-25 (fold=1) is an hour after the first; with one ZoneInfo
    # object Python would compare wall clocks and see them equal.
    warsaw = ZoneInfo("Europe/Warsaw")
    later = datetime(2026, 10, 25, 2, 30, fold=1, tzinfo=warsaw)
    earlier = datetime(2026, 10, 25, 2, 30, fold=0, tzinfo=warsaw)
    with pytest.raises(ValidationError, match="time order"):
        derived(
            review_state="rejected",
            reviewed_by=REVIEWER,
            reviewed_at=earlier,
            review_history=(
                ReviewDecision(state="accepted", reviewed_by=REVIEWER, reviewed_at=later),
            ),
        )


def test_review_time_is_timezone_aware():
    with pytest.raises(ValidationError, match="timezone"):
        derived(review_state="accepted", reviewed_by=REVIEWER, reviewed_at=datetime(2026, 3, 16))  # noqa: DTZ001
    item = derived(
        review_state="accepted", reviewed_by=REVIEWER, reviewed_at=datetime(2026, 3, 16, tzinfo=UTC)
    )
    assert item.reviewed_at is not None
