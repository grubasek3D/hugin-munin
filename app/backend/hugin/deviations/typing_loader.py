"""Reading a clause typing and checking it against the procedure corpus (design note
``tech/candidates-v1.md`` §2.1; package 1.7, step A1).

``load_typing`` reads the file, ``parse_typing`` its bytes. Three rounds, each reporting every
problem it finds: the bytes (at most ``MAX_FILE_BYTES``, UTF-8 YAML, a mapping, no repeated
key, no integer longer than ``MAX_INTEGER_CHARS``, at most ``MAX_EVENTS`` events and
``MAX_CLAUSES`` clauses), the shape (``typing_format.TypingFile``), then the references:
every event a clause names is in the catalogue, every clause id is a clause of the corpus,
a ``limit_word`` stands in its clause as whole words, and every ``within_minutes`` of an entry
with ``limit_from: clause`` equals a quantity of time that ``clause_minutes`` reads in the
clause (it reads little, so wording it does not read is refused). Only minutes are compared:
a threshold's bounds and a band's ``min`` and ``max`` are not.
A problem is a ``Refusal``: a code, the clause or event id, and the field, never a value from
the file and never clause text, so a ``TypingError`` may reach a log. It is raised outside the
handler of the error it replaces, so neither ``__cause__`` nor ``__context__`` holds a
parser's exception (which can quote the file).

Not an error: a clause of the corpus with no entry (``no_entry``), or whose entry's
``text_sha256`` is a well-formed hash other than the hash of its text now (``stale_hash``).
Such a clause is untyped: the checks skip and count it, so a clause added or reworded through
``scripts/procedure-apply`` is never checked against a stale typing. A stale entry is set
aside before the shape round and not validated further: it describes a text that no longer
exists, so only its key and its hash are read. An entry for a clause id the corpus does not
hold is refused (``unknown_clause``): ``procedure-apply`` only adds clauses, so such an id is
far likelier a typing error than a removed clause, and a silently dropped entry would hide
it; a removed clause is handled by deleting its entry.

The clause hash (``clause_text_sha256``) is the SHA-256 of ``Clause.text`` encoded as UTF-8:
the line exactly as ``load_procedures`` returns it, printed number included ("5.3. ..."), after
the parser's ``nfc-lf-v1`` normalisation. The file hash (``ClauseTyping.typing_sha256``) is the
SHA-256 of the file's bytes as read, for run records: a change of any byte, a comment
included, changes it.
"""

import hashlib
import re
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal, get_args

import yaml
from pydantic import ValidationError

from hugin.case.text import TextError, decode_plain
from hugin.deviations.typing_format import (
    CLAUSE_ID_PATTERN,
    CLAUSE_KINDS,
    EVENT_ID_PATTERN,
    ClauseEntry,
    Event,
    TypingFile,
    fold,
)
from hugin.retrieval.procedures import Clause, Procedure

type RefusalCode = Literal[
    # The bytes.
    "not_readable",  # no such file, or not a regular file
    "not_yaml",  # not UTF-8 (or with a byte-order mark), not YAML, or not a mapping
    "duplicate_key",  # a key repeats in one mapping: YAML would keep the last silently
    # The shape.
    "unknown_format",  # typing_format is not 1
    "missing_field",  # a field the kind needs is absent
    "surplus_field",  # a field the kind (or the file, or an event) does not take
    "bad_value",  # a value of the wrong type or form
    "bad_id",  # an event or clause key that is not of the id's form
    "unknown_kind",
    "non_positive_limit",  # a number of minutes that is zero or negative
    "unknown_fact_kind",
    "unknown_status",
    "status_not_done",  # not_done never matches (§3)
    "unknown_parameter",
    "unknown_finding",  # not a finding name of grid-parser-v1
    "bad_stem",  # not one folded word of letters and digits
    "bad_selector",  # an event with both or neither selectors; a band beside stems
    "bad_band",  # min above max, at_least above at_most
    "band_not_numeric",  # a value band on a parameter whose value is not a number
    "bands_overlap",
    "duplicate_item",  # a list holds one item twice
    "horizon_below_limit",
    "minutes_too_large",  # a limit or horizon over MAX_MINUTES (14 days)
    "same_event",  # an entry names one event twice (from and to, first and then, ...)
    "unknown_document",  # a document_types item that is no document type of the vocabulary
    "not_a_grid_document",  # a document type the grid parser does not read
    # The size of the file.
    "file_too_large",  # over MAX_FILE_BYTES
    "number_too_large",  # an integer of more than MAX_INTEGER_CHARS characters
    "too_many_events",
    "too_many_clauses",
    # The references.
    "unknown_event",
    "unknown_clause",
    "limit_word_not_in_clause",
    "limit_not_in_clause",  # a limit_from: clause whose minutes the clause does not state
]
REFUSAL_CODES: Final[frozenset[str]] = frozenset(get_args(RefusalCode.__value__))
type UntypedReason = Literal["no_entry", "stale_hash"]

_CLAUSE_ID: Final = re.compile(CLAUSE_ID_PATTERN)
_EVENT_ID: Final = re.compile(EVENT_ID_PATTERN)
_FIELD_NAME: Final = re.compile(r"[a-z][a-z0-9_]{0,31}")
_SHOWN: Final = 40  # refusals listed in a message; all of them stay on the exception
# Bounds on a file (A1 test, 2026-12-13): a hand-written typing of a whole hospital's
# procedures is far below them; a typing the local model proposes later (note §2.3) is read by
# the same loader.
MAX_FILE_BYTES: Final = 1 << 20  # 1 MiB
MAX_EVENTS: Final = 1_000
MAX_CLAUSES: Final = 5_000
MAX_INTEGER_CHARS: Final = 32  # Python refuses to convert integers of over 4 300 digits
_HASH: Final = re.compile(r"[0-9a-f]{64}")
_WORDS: Final = re.compile(r"[^\W_]+")


@dataclass(frozen=True, slots=True)
class Refusal:
    """One problem: its code, where (a clause or an event id, or neither for the file) and
    which field. Ids and field names only: a key that is not of an id's form is not named."""

    code: RefusalCode
    clause_id: str | None = None
    event_id: str | None = None
    field: str | None = None

    def __str__(self) -> str:
        if self.clause_id is not None:
            where = f"clause {self.clause_id}"
        elif self.event_id is not None:
            where = f"event {self.event_id}"
        else:
            where = "file"
        return f"{where}: {self.code}" + ("" if self.field is None else f" ({self.field})")


class TypingError(ValueError):
    """The typing is refused. ``refusals`` holds every problem of the round that failed."""

    def __init__(self, refusals: Sequence[Refusal]) -> None:
        self.refusals = tuple(refusals)
        super().__init__(*self.refusals)

    def __str__(self) -> str:
        shown = "; ".join(str(refusal) for refusal in self.refusals[:_SHOWN])
        more = len(self.refusals) - _SHOWN
        tail = f"; and {more} more" if more > 0 else ""
        return f"clause typing refused, {len(self.refusals)} problem(s): {shown}{tail}"


@dataclass(frozen=True, slots=True)
class ClauseTyping:
    """A typing checked against a corpus. ``clause_ids`` is every clause of the corpus in
    corpus order (files by name, clauses as printed); each is in ``entries`` (typed, its hash
    current) or in ``untyped`` with the reason, both in corpus order. Holds no clause text."""

    typing_sha256: str
    clause_ids: tuple[str, ...]
    events: Mapping[str, Event]
    entries: Mapping[str, ClauseEntry]
    untyped: Mapping[str, UntypedReason]

    def __repr__(self) -> str:
        """Ids and counts only: labels, stems and words of the file stay out of a log."""
        return (
            f"ClauseTyping(typing_sha256={self.typing_sha256!r}, clauses={len(self.clause_ids)},"
            f" events={tuple(self.events)!r}, entries={tuple(self.entries)!r},"
            f" untyped={dict(self.untyped)!r})"
        )


def clause_text_sha256(clause: Clause) -> str:
    """The hash an entry's ``text_sha256`` must equal (see the module's docstring)."""
    return hashlib.sha256(clause.text.encode("utf-8")).hexdigest()


def load_typing(path: Path, procedures: Sequence[Procedure]) -> ClauseTyping:
    """Read ``path`` and check it against ``procedures`` (``load_procedures`` of the corpus)."""
    raw = _read(path)
    if isinstance(raw, Refusal):
        raise TypingError([raw]) from None
    return parse_typing(raw, procedures)


def _read(path: Path) -> bytes | Refusal:
    try:
        if not path.is_file():
            return Refusal("not_readable")
        with path.open("rb") as file:
            raw = file.read(MAX_FILE_BYTES + 1)
    except OSError:
        return Refusal("not_readable")
    return Refusal("file_too_large") if len(raw) > MAX_FILE_BYTES else raw


def _attempt[T](step: Callable[[], T], refuse: Callable[[Exception], list[Refusal]]) -> T:
    """Run ``step``; a refused step raises ``TypingError`` from outside the handler, so the
    original exception is neither its cause nor its context."""
    refusals: list[Refusal] = []
    try:
        return step()
    except Exception as exc:  # refuse maps the expected kinds and re-raises any other
        refusals = refuse(exc)
    raise TypingError(refusals) from None


def _yaml_refusals(exc: Exception) -> list[Refusal]:
    match exc:
        case _DuplicateKeyError():
            return [_duplicate(exc.key)]
        case _NumberTooLargeError():
            return [Refusal("number_too_large")]
        # The parser's message may quote the file; the code is enough. A constructor raises
        # ValueError for a scalar it cannot build (an impossible date).
        case TextError() | yaml.YAMLError() | RecursionError() | ValueError():
            return [Refusal("not_yaml")]
    raise exc


def _shape_or_raise(exc: Exception) -> list[Refusal]:
    if isinstance(exc, ValidationError):
        return _shape_refusals(exc)
    raise exc


def parse_typing(raw: bytes, procedures: Sequence[Procedure]) -> ClauseTyping:
    """Check the bytes of a typing file against ``procedures``; see the module's docstring."""
    if len(raw) > MAX_FILE_BYTES:
        raise TypingError([Refusal("file_too_large")])
    data = _attempt(
        lambda: yaml.load(decode_plain(raw), Loader=_UniqueKeyLoader),  # noqa: S506 (SafeLoader)
        _yaml_refusals,
    )
    if not isinstance(data, dict):
        raise TypingError([Refusal("not_yaml")])
    bounds: tuple[tuple[str, int, RefusalCode], ...] = (
        ("events", MAX_EVENTS, "too_many_events"),
        ("clauses", MAX_CLAUSES, "too_many_clauses"),
    )
    counts = [
        Refusal(code)
        for key, limit, code in bounds
        if isinstance(data.get(key), dict) and len(data[key]) > limit
    ]
    if counts:
        raise TypingError(counts)
    stale = _stale(data, procedures)
    if stale:
        data = data | {"clauses": {k: v for k, v in data["clauses"].items() if k not in stale}}
    typing_file = _attempt(lambda: TypingFile.model_validate(data), _shape_or_raise)
    return _against_corpus(typing_file, procedures, hashlib.sha256(raw).hexdigest(), stale)


def _stale(data: dict[object, object], procedures: Sequence[Procedure]) -> frozenset[str]:
    """Clause ids of the corpus whose entry has a well-formed hash of another text: set aside
    before the shape round (see the module's docstring)."""
    clauses = data.get("clauses")
    if not isinstance(clauses, dict):
        return frozenset()
    current = {c.id: clause_text_sha256(c) for p in procedures for c in p.clauses}
    found = set()
    for key, entry in clauses.items():
        if key not in current or not isinstance(entry, dict):
            continue
        written = entry.get("text_sha256")
        if isinstance(written, str) and _HASH.fullmatch(written) and written != current[key]:
            found.add(key)
    return frozenset(found)


def stands_as_words(word: str, text: str) -> bool:
    """``word`` (one word or several) stands in ``text`` as whole words, both folded."""
    wanted, words = _WORDS.findall(fold(word)), _WORDS.findall(fold(text))
    size = len(wanted)
    return size > 0 and any(words[at : at + size] == wanted for at in range(len(words)))


_UNIT_MINUTES: Final = {
    **dict.fromkeys(("minuta", "minutę", "minuty", "minut"), 1),
    **dict.fromkeys(("godzina", "godzinę", "godziny", "godzin"), 60),
}
_FIXED_MINUTES: Final = {
    ("pół", "godziny"): 30,
    ("półtorej", "godziny"): 90,
    ("kwadrans",): 15,
    ("co", "godzinę"): 60,
    ("w", "ciągu", "godziny"): 60,
    ("w", "ciągu", "doby"): 1440,
    ("co", "dobę"): 1440,
}
_NUMBER: Final = r"\d+(?:[.,]\d{1,2})?"
# A number glued to letters ("30minut", "2a") is one token that is no number.
_TOKEN: Final = re.compile(rf"{_NUMBER}[^\W\d_]+|{_NUMBER}|[^\W\d_]+|[^\w\s]")
_NUMBER_TOKEN: Final = re.compile(_NUMBER)
_PREFIXES_BEFORE_A_QUANTITY: Final = (
    # number words, and words for time
    *("jede", "jedn", "dwa", "dwie", "dwó", "dwu", "trzy", "trzec", "trzem", "czter", "pięć"),
    *("pięci", "sześ", "siedem", "siedm", "osiem", "ośmi", "dziewi", "dziesi", "dwadzie"),
    *("dwudzie", "trzydzie", "czterdzie", "pół", "ćwier", "tysi", "kilk", "set"),
    *("godzin", "minut", "dob"),
)
_MAX_DIGITS: Final = 6
_NOT_A_COUNT: Final = frozenset({"i", "do", "lub", "albo", "oraz", "sto", "stu", "stom"})
_OPENERS: Final = frozenset({",", ";", ":", "(", "„", '"'})


def _is_number_or_time_word(token: str) -> bool:
    return (
        token in _NOT_A_COUNT
        or token.startswith(_PREFIXES_BEFORE_A_QUANTITY)
        or token.endswith("naście")
    )


def clause_minutes(text: str) -> frozenset[int]:
    """The quantities of time that ``text`` states, in whole minutes, after ``fold``.

    Accepted, as whole words: a number in digits (a decimal with a point or comma and one or
    two decimals is allowed: "1,5") followed by one of "minuta", "minutę", "minuty", "minut",
    "godzina", "godzinę", "godziny", "godzin"; and the phrases "pół godziny", "półtorej
    godziny", "kwadrans", "co godzinę", "w ciągu godziny", "w ciągu doby", "co dobę". A decimal
    that is no whole number of minutes is dropped.

    A quantity counts only when the token before it is the start of the text, a comma, a
    semicolon, a colon, an opening bracket or quote, or a word that is no number word, no word
    for time and not "i", "do", "lub", "albo" or "oraz"; and when it is not followed by another
    quantity ("2 godziny 30 minut", "2 godziny i 30 minut", "godzinę i pół"). So a number in
    words ("dwadzieścia pięć minut"), a larger number ("1 500 minut"), a fraction ("1/2
    godziny"), a range ("15-30 minut", "od 5 do 10 minut"), a sum, an ordinal or a case form of
    the unit ("po 2 godzinie") and a bare "doba" give nothing: wording this function does not
    fully read gives no quantity, and a limit that rests on it is refused.

    Known limits: a clause with two quantities does not show which of them the limit is; and
    only minutes are compared, not a threshold's bounds or a band's ``min`` and ``max``.
    """
    tokens = _TOKEN.findall(fold(text))
    found: set[int] = set()
    for at in range(len(tokens)):
        quantity = _quantity_at(tokens, at)
        if quantity is None:
            continue
        minutes, end = quantity
        before = tokens[at - 1] if at else ","
        # Before the quantity: an opener, or a plain word that says nothing of number or time.
        plain = before in _OPENERS or (before[0].isalpha() and not _is_number_or_time_word(before))
        if plain and not _followed_by_a_quantity(tokens, end):
            found.add(minutes)
    return frozenset(found)


def _quantity_at(tokens: list[str], at: int) -> tuple[int, int] | None:
    """(minutes, index after the quantity) when a quantity starts at ``tokens[at]``."""
    token = tokens[at]
    if _NUMBER_TOKEN.fullmatch(token):
        unit = tokens[at + 1] if at + 1 < len(tokens) else ""
        number = Decimal(token.replace(",", "."))
        exact = number * _UNIT_MINUTES.get(unit, 0)
        if exact == 0 or exact != exact.to_integral_value() or len(token) > _MAX_DIGITS:
            return None
        return int(exact), at + 2
    for phrase, fixed in _FIXED_MINUTES.items():
        if tuple(tokens[at : at + len(phrase)]) == phrase:
            return fixed, at + len(phrase)
    return None


def _followed_by_a_quantity(tokens: list[str], end: int) -> bool:
    """A sum: another number, or "pół", comes next, with or without "i" between."""
    rest = tokens[end : end + 2]
    if rest[:1] == ["i"]:
        rest = rest[1:]
    return bool(rest) and (rest[0][0].isdigit() or rest[0] in ("pół", "kwadrans"))


def _against_corpus(
    typing_file: TypingFile,
    procedures: Sequence[Procedure],
    digest: str,
    stale: frozenset[str] = frozenset(),
) -> ClauseTyping:
    clauses = {clause.id: clause for procedure in procedures for clause in procedure.clauses}
    refusals: list[Refusal] = []
    for clause_id, entry in typing_file.clauses.items():
        refusals += [
            Refusal("unknown_event", clause_id=clause_id, field=field)
            for field, event_id in entry.event_refs()
            if event_id not in typing_file.events
        ]
        clause = clauses.get(clause_id)
        if clause is None:
            refusals.append(Refusal("unknown_clause", clause_id=clause_id))
            continue
        word = entry.interpretation_word()
        current = entry.text_sha256 == clause_text_sha256(clause)
        # A stale entry is untyped, so its word is not looked for in the new text.
        if current and word is not None and not stands_as_words(word, clause.body):
            refusals.append(
                Refusal("limit_word_not_in_clause", clause_id=clause_id, field="limit_word")
            )
        # A stale entry's limits are not checked either. Every limit of an entry is listed.
        if current:
            stated = clause_minutes(clause.body)
            refusals += [
                Refusal("limit_not_in_clause", clause_id=clause_id, field=field)
                for field, minutes in entry.clause_limits()
                if minutes not in stated
            ]
    if refusals:
        raise TypingError(refusals)

    entries: dict[str, ClauseEntry] = {}
    untyped: dict[str, UntypedReason] = {}
    for clause_id, clause in clauses.items():
        found = typing_file.clauses.get(clause_id)
        if clause_id in stale:
            untyped[clause_id] = "stale_hash"
        elif found is None:
            untyped[clause_id] = "no_entry"
        elif found.text_sha256 != clause_text_sha256(clause):
            untyped[clause_id] = "stale_hash"
        else:
            entries[clause_id] = found
    return ClauseTyping(
        typing_sha256=digest,
        clause_ids=tuple(clauses),
        events=MappingProxyType(dict(typing_file.events)),
        entries=MappingProxyType(entries),
        untyped=MappingProxyType(untyped),
    )


# --- Refusals from the shape round ------------------------------------------------------------


def _shape_refusals(exc: ValidationError) -> list[Refusal]:
    errors = exc.errors(include_input=False, include_url=False)
    locs = [tuple(error["loc"]) for error in errors]
    refusals: list[Refusal] = []
    for error, loc in zip(errors, locs, strict=True):
        # Pydantic counts a list's length after dropping the items that failed, so a list whose
        # only item was refused is also "too short": an echo of the item's own refusal.
        if error["type"] == "too_short" and any(
            len(other) > len(loc) and other[: len(loc)] == loc for other in locs
        ):
            continue
        section = loc[0] if loc else None
        keyed = section in ("events", "clauses") and len(loc) > 1
        key = loc[1] if keyed else None
        rest = loc[2:] if keyed else loc
        if section == "clauses" and rest and rest[0] in CLAUSE_KINDS:
            rest = rest[1:]  # the discriminated union's tag
        kind = error["type"]
        code = _code(kind, loc, rest)
        parts = [_safe_part(part) for part in rest if part != "[key]"]
        own = (error.get("ctx") or {}).get("field") if kind in REFUSAL_CODES else None
        if kind == "union_tag_not_found":
            own = "kind"
        if isinstance(own, str):
            parts.append(own)
        refusal = Refusal(
            code,
            clause_id=_named(key, _CLAUSE_ID) if section == "clauses" else None,
            event_id=_named(key, _EVENT_ID) if section == "events" else None,
            field=".".join(parts) or None,
        )
        if refusal not in refusals:
            refusals.append(refusal)
    return refusals


# Pydantic's own error types that have a code of ours; any other is ``bad_value``.
_PYDANTIC_CODES: Final[dict[str, RefusalCode]] = {
    "missing": "missing_field",
    "union_tag_not_found": "missing_field",  # no ``kind``
    "extra_forbidden": "surplus_field",
    "greater_than": "non_positive_limit",  # minutes > 0
    "less_than_equal": "minutes_too_large",  # minutes <= MAX_MINUTES
    "union_tag_invalid": "unknown_kind",
}


def _code(kind: str, loc: tuple[object, ...], rest: tuple[object, ...]) -> RefusalCode:
    if rest and rest[-1] == "[key]":
        return "bad_id"
    if kind == "literal_error" and loc == ("typing_format",):
        return "unknown_format"
    if kind in REFUSAL_CODES:
        return kind  # type: ignore[return-value]  # a code our validators raised
    return _PYDANTIC_CODES.get(kind, "bad_value")


def _safe_part(part: object) -> str:
    if isinstance(part, int):
        return str(part)
    return part if isinstance(part, str) and _FIELD_NAME.fullmatch(part) else "?"


def _named(key: object, pattern: re.Pattern[str]) -> str | None:
    return key if isinstance(key, str) and pattern.fullmatch(key) else None


def _duplicate(key: Hashable) -> Refusal:
    return Refusal(
        "duplicate_key",
        clause_id=_named(key, _CLAUSE_ID),
        event_id=_named(key, _EVENT_ID),
        field=key if isinstance(key, str) and _FIELD_NAME.fullmatch(key) else None,
    )


# --- YAML without silently repeated keys ------------------------------------------------------


class _DuplicateKeyError(Exception):
    def __init__(self, key: Hashable) -> None:
        super().__init__("duplicate key")
        self.key = key


class _NumberTooLargeError(Exception):
    """An integer scalar too long to convert (no value is kept)."""


class _UniqueKeyLoader(yaml.SafeLoader):
    """The safe loader, refusing a key that repeats in one mapping (YAML keeps the last)."""


def _unique_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode) -> dict[Hashable, object]:
    seen: set[Hashable] = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=True)
        if isinstance(key, Hashable):
            if key in seen:
                raise _DuplicateKeyError(key)
            seen.add(key)
    return loader.construct_mapping(node, deep=True)


def _bounded_int(loader: yaml.SafeLoader, node: yaml.ScalarNode) -> int:
    if len(str(node.value)) > MAX_INTEGER_CHARS:
        raise _NumberTooLargeError
    return int(loader.construct_yaml_int(node))


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)
_UniqueKeyLoader.add_constructor("tag:yaml.org,2002:int", _bounded_int)
