"""IN11 (b): the value check of ``ingest-resolve-v2`` (``hugin/ingest/values.py``; design note
``tech/in11-grid-content-v1.md`` §3, user D172).

No model is called. The token table of §3.1 case by case, the unit table of §3.2 (every unit
of the grid vocabulary present, no conversion), and the matching rule: strict on value,
lenient on form. The resolver's use of it (the checked text of §3.3, the correction message,
the drop) is in ``tests/test_ingest_in11.py``.
"""

import unicodedata
from decimal import Decimal

import pytest

from hugin.case.vocabularies import vocabularies
from hugin.ingest.values import (
    UNITS,
    Atom,
    Evidence,
    check_values,
    read_values,
    unit_of,
)

pytestmark = pytest.mark.unit

EN_DASH = chr(0x2013)
NBSP = chr(0xA0)
MICRO, MU, CIRCUMFLEX = chr(0xB5), chr(0x3BC), chr(0x302)


def readings(text: str, unit: str | None = None) -> list[tuple[str, set[tuple[Atom, ...]]]]:
    """Each number's words (offsets are on the NFC text) and its readings."""
    nfc = unicodedata.normalize("NFC", text)
    return [(nfc[v.start : v.end], set(v.readings)) for v in read_values(text, unit)]


def number(value: str, unit: str | None = None) -> Atom:
    return Atom("number", Decimal(value), unit)


def passes(statement: str, *evidence: str | Evidence) -> bool:
    pieces = [e if isinstance(e, Evidence) else Evidence(e) for e in evidence]
    return check_values(statement, pieces).missing == ()


# --- What counts as a number (§3.1) -------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "atoms"),
    [
        ("11.02.2026", {(Atom("date", (11, 2, 2026)),)}),
        ("1.2.2026", {(Atom("date", (1, 2, 2026)),)}),
        ("2026-02-11", {(Atom("date", (11, 2, 2026)),)}),
        ("11 lutego 2026", {(Atom("date", (11, 2, 2026)),)}),
        ("11 lutego", {(Atom("short_date", (11, 2)),)}),
        ("0:20", {(Atom("clock", (0, 20)),)}),
        ("00:20", {(Atom("clock", (0, 20)),)}),
        ("7:40:15", {(Atom("clock_s", (7, 40, 15)),)}),
        ("112", {(number("112"),)}),
        ("37,4", {(number("37.4"),)}),
        ("37.4", {(number("37.4"),)}),
        ("08", {(number("8"),)}),
        ("0.20", {(number("0.2"),), (Atom("clock", (0, 20)),)}),
        ("11.02", {(number("11.02"),), (Atom("clock", (11, 2)),), (Atom("short_date", (11, 2)),)}),
        ("12.30", {(number("12.3"),), (Atom("clock", (12, 30)),)}),
        ("1 000", {(number("1000"),), (number("1"), number("0"))}),
        ("4/10", {(number("4", "/10"),), (number("4"), number("10"))}),
    ],
)
def test_the_forms_of_a_number(text, atoms):
    assert readings(text) == [(text, atoms)]


def test_a_range_or_a_ratio_is_each_side_a_number_of_its_own():
    for dash in ("-", EN_DASH):
        assert [w for w, _ in readings(f"37{dash}38")] == ["37", "38"]
    assert readings("110/70 mmHg") == [
        ("110", {(number("110"),)}),
        ("70 mmHg", {(number("70", "mmHg"),)}),
    ]
    assert [w for w, _ in readings("22:00-23:00")] == ["22:00", "23:00"]


@pytest.mark.parametrize(
    "text",
    ["SpO2", "x2", "CO2", "B12", "2x", "Z-08", "ICD-10", "${lekarz_1}", "J18.9", "dwie", "XII"],
)
def test_what_is_no_number(text):
    assert read_values(text) == []


def test_a_sign_or_a_dash_before_a_number_is_ignored():
    assert readings("-5") == [("5", {(number("5"),)})]
    assert readings(f"{EN_DASH}5 i +6") == [("5", {(number("5"),)}), ("6", {(number("6"),)})]


def test_a_number_inside_a_longer_one_never_counts():
    assert not passes("4", "14")
    assert not passes("4:25", "14:25")
    assert not passes("1:10", "11:10")
    assert not passes("11.02", "211.02")
    assert passes("11.02", "11.02.2026")  # a short date stands in a date
    assert not passes("37,4", "137,4")


def test_digits_glued_to_a_known_unit_are_a_number_with_it():
    assert readings("5mg") == [("5mg", {(number("5", "mg"),)})]
    assert readings("98%") == [("98%", {(number("98", "%"),)})]
    assert readings("37,4°C") == [("37,4°C", {(number("37.4", "°C"),)})]


def test_a_date_with_a_glued_word_after_it_is_still_a_date():
    assert readings("11.02.2026r.") == [("11.02.2026", {(Atom("date", (11, 2, 2026)),)})]


def test_nfd_text_is_read_as_nfc():
    decomposed = f"te{CIRCUMFLEX}tno 112 ud./min"  # NFC composes it first
    assert [w for w, _ in readings(decomposed)] == ["112 ud./min"]


# --- Units (§3.2) --------------------------------------------------------------------------------


def test_every_unit_of_the_grid_vocabulary_is_in_the_table():
    grid = vocabularies().grid
    units = {u for p in grid.parameters for u in p.units if u is not None}
    units |= {u for c in grid.row_classes for u in c.typical_units}
    assert units, "the vocabulary names no unit"
    assert {u for u in units if unit_of(u) is None} == set()


@pytest.mark.parametrize(
    ("forms", "unit"),
    [
        (("°C", "*C", "st. C", "stopni", "stopnia"), "°C"),
        (
            ("/min", "/min.", "ud./min", "ud./min.", "uderzeń na minutę", "oddechów na minutę"),
            "/min",
        ),
        (("mcg", f"{MICRO}g", f"{MU}g"), "mcg"),
    ],
)
def test_several_forms_of_one_unit(forms, unit):
    assert {UNITS[f] for f in forms} == {unit}
    for form in forms:
        assert readings(f"5 {form} dalej")[0][1] == {(number("5", unit),)}, form


def test_no_conversion_between_units():
    assert not passes("1 g", "1000 mg")
    assert not passes("1000 mg", "1 g")
    assert not passes("5 mg", Evidence("5", "g"))
    assert passes("5 mg", Evidence("5", "mg"))


def test_a_unit_after_at_most_one_space():
    assert readings("5  mg") == [("5", {(number("5"),)})]
    assert readings(f"5{NBSP}mg") == [(f"5{NBSP}mg", {(number("5", "mg"),)})]


def test_a_unit_must_end_its_word():
    assert readings("5 godz.") == [("5", {(number("5"),)})]  # g, then a letter: no unit
    assert readings("5 lat") == [("5", {(number("5"),)})]
    assert readings("5 mg/dl") == [("5 mg/dl", {(number("5", "mg/dl"),)})]


def test_the_unit_rule():
    cell = Evidence("37,4", "°C")
    assert check_values("37,4 °C", [cell]).missing == ()
    assert check_values("37,4", [cell]).missing == ()  # the statement gives none: unchecked
    unchecked = check_values("37,4 °C", [Evidence("temp. 37,4")])
    assert (unchecked.missing, unchecked.units_unchecked) == ((), 1)
    (miss,) = check_values("37,4 mg", [cell]).missing
    assert (miss.miss, miss.written, miss.unit) == ("unit", "37,4 mg", "mg")
    # Another unit beside, and the same value with no unit: the unitless one stands.
    assert passes("37,4 °C", Evidence("37,4", "mg"), Evidence("37,4"))


# --- Matching: strict on value, lenient on form -------------------------------------------------


@pytest.mark.parametrize(
    ("statement", "evidence"),
    [
        ("37,40", "37,4"),
        ("37.4", "37,4"),
        ("8", "08"),
        ("00:20", "0:20"),
        ("0.20", "0:20"),
        ("11.02", "11.02.2026"),
        ("11 lutego 2026", "11.02.2026"),
        ("2026-02-11", "11.02.2026"),
        ("1000", "1 000"),
        ("1 000", "1000"),
        ("4/10", "4/10"),
        ("110/70 mmHg", "RR 110/70"),
    ],
)
def test_two_forms_of_one_value_match(statement, evidence):
    assert passes(statement, evidence)


@pytest.mark.parametrize(
    ("statement", "evidence"),
    [
        ("37,5", "37,4"),
        ("0:21", "0:20"),
        ("11.02.2026", "11.02"),  # the year must stand too
        ("12.02", "11.02.2026"),
        ("22", "22:00"),  # a number is no clock time
        ("7:40", "7:40:15"),
        ("135", "13:5"),
    ],
)
def test_two_values_never_match(statement, evidence):
    assert not passes(statement, evidence)


def test_a_ratio_needs_both_sides():
    assert not passes("110/70", "110/80")
    assert passes("4/10", Evidence("4", "/10"))  # a pain cell: 4 with its row's unit


def test_the_check_counts_and_names_the_missing_numbers():
    checked = check_values(
        "Temperatura 37,4 °C o 22:00, tętno 112, wpis po 8 min.",
        [Evidence("37,4", "°C"), Evidence("11.02.2026 22:00"), Evidence("112", "/min")],
    )
    assert (checked.values, checked.units_unchecked) == (4, 0)
    assert [(m.miss, m.written) for m in checked.missing] == [("value", "8")]
    assert check_values("Bez liczb.", []).values == 0


def test_nothing_in_the_results_repr_holds_case_text():
    checked = check_values("Temperatura 39,9 mg.", [Evidence("37,4", "°C")])
    shown = repr(checked) + repr(read_values("39,9 mg"))
    for words in ("39,9", "39.9", "mg", "37"):
        assert words not in shown


# --- A clock time before a colon (review fix, 2026-11-17) ----------------------------------------

# In the first live run a readout "… o 10.02.2026 9:50: temp. …" was read as the numbers 9 and
# 50, which no evidence holds, and the fact was dropped. Invented words below, the same forms.
CLOCK = Atom("clock", (9, 50))


@pytest.mark.parametrize(
    ("text", "words", "atoms"),
    [
        ("o 9:50: temp.", "9:50", {(CLOCK,)}),
        ("o 9:50:", "9:50", {(CLOCK,)}),  # the end of the text
        ("o 9:50:\n", "9:50", {(CLOCK,)}),
        ("o 9:50:: x", "9:50", {(CLOCK,)}),
        ("pobrano 19:15: WBC 12", "19:15", {(Atom("clock", (19, 15)),)}),
        ("o 9:50:30: temp.", "9:50:30", {(Atom("clock_s", (9, 50, 30)),)}),
        ("o 9.50: temp.", "9.50", {(number("9.5"),), (CLOCK,)}),  # a dotted clock
    ],
)
def test_a_clock_time_before_a_colon_is_a_clock(text, words, atoms):
    assert readings(text)[0] == (words, atoms)


def test_a_colon_and_a_digit_after_a_clock_keep_their_reading():
    assert readings("7:40:15") == [("7:40:15", {(Atom("clock_s", (7, 40, 15)),)})]
    # Seconds of one digit, or three, are no clock time: digits apart, as before.
    assert [w for w, _ in readings("9:50:3")] == ["9", "50", "3"]
    assert [w for w, _ in readings("9:50:300")] == ["9", "50", "300"]
    # A ratio: each side a number, also before a colon.
    for text in ("1:2", "1:2:", "w stosunku 1:2: dalej"):
        assert readings(text) == [("1", {(number("1"),)}), ("2", {(number("2"),)})], text


def test_a_readout_before_a_colon_stands_in_its_column():
    statement = "Pomiar o 10.02.2026 9:50: temp. 37,6 °C, tętno 106."
    column = [Evidence("10.02.2026 9:50"), Evidence("37,6", "°C"), Evidence("106", "/min")]
    assert passes(statement, *column)
    assert passes("Wyniki z 9.02.2026 19:15: WBC 12.", "Pobrano: 9.02.2026 19:15", "WBC 12")
    assert passes("Pomiar o 9:50.", "godz. 9:50: temp.")  # the colon in the evidence
    # Strict on value still: another minute or a clock with seconds is no match.
    (miss,) = check_values("Pomiar o 9:51: temp.", [Evidence("9:50")]).missing
    assert (miss.miss, miss.written) == ("value", "9:51")
    assert not passes("Pomiar o 9:50:30: temp.", "9:50")


# --- Digits that are not ASCII (review F1, 2026-11-17) -------------------------------------------

# Superscript two, three and one, a fullwidth five, an Arabic-Indic five: str.isdigit() is true
# for each, no pattern reads them, and before the fix each reached the AssertionError of
# ``_read_at`` (one statement or cited footnote mark lost the whole ingest run).
OTHER_DIGITS = tuple(map(chr, (0xB2, 0xB3, 0xB9, 0xFF15, 0x665)))


@pytest.mark.parametrize("digit", OTHER_DIGITS)
def test_a_digit_that_is_not_ascii_is_never_a_number_and_never_crashes(digit):
    for text in (
        f"ocena 5 {digit}",
        f"wartość {digit}",
        f"dawka {digit} mg",
        f"wynik 12.{digit}",
        f"BSA 1,9 m {digit}",
        f"{digit}5",
        f"J18.{digit}",
        f"{digit},5 i {digit}:30",
    ):
        nfc = unicodedata.normalize("NFC", text)
        assert all(nfc[v.start] in "0123456789" for v in read_values(text)), text
    assert readings(f"ocena 5 {digit}") == [("5", {(number("5"),)})]
    assert readings(f"wynik 12.{digit}") == [("12", {(number("12"),)})]
    # Glued to an ASCII digit it is a word character, as a letter is (``SpO2``, ``2x``).
    assert read_values(f"{digit}5") == read_values(f"5{digit}") == []
    assert read_values(f"dawka {digit} mg") == []


@pytest.mark.parametrize("digit", OTHER_DIGITS)
def test_the_check_runs_over_a_statement_or_a_citation_with_such_a_digit(digit):
    assert passes(f"Tętno 112/min {digit}.", f"tętno 112 ud./min {digit}")
    assert passes("Tętno 112/min.", f"tętno 112/min, przypis {digit}")
    checked = check_values(f"Ocena 5 {digit}.", [Evidence(f"ocena 4 {digit}")])
    assert [(m.miss, m.written) for m in checked.missing] == [("value", "5")]
