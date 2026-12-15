"""The answer key of a case, as the evaluation reads it (key format 2).

``testdata/cases/<case-id>/key/key.yaml`` holds what a perfect run would find in the case: the
facts, the planted deviations, the defects and more (the file's own header lists them). This
reader takes what the retrieval sheet needs (design note ``tech/retrieval-v1.md`` section 7.1):

- each fact's id, kind (case schema v1), Polish statement and ``clause_refs`` (the procedure
  clauses the fact is evidence for; any one of them is a hit), and its citations by source id
  and offsets only (the value echo measure, ``hugin.eval.echo``, asks about the facts that
  cite a grid source and checks whether the model cites the cell the key cites);
- each deviation's id, category, Polish statement, ``clause_id`` (the clause it departs from)
  and ``also_acceptable`` (clauses that also count, the lenient gold).

Score sheet v1 (package 1.8, ``hugin.eval.score``) reads a little more: a fact's ``scoring``
mark (``acceptable_extra``: not planted, neither a hit nor a miss) and the sub-kind of a
``patient_attribute`` or ``diagnosis`` fact; a deviation's citations by source and offsets;
the clause ids of ``acceptable_extra`` and of the defects' ``clause_ref`` (a candidate on one
of them is neither a hit nor an invention).

Every other part of the key is left unread.

The case loader never opens ``key/`` (V14); this module is separate from it on purpose and is
imported by the evaluation only.

A key is case content, handled as if sensitive (``data-handling.md``): a statement is held in
memory to be embedded and is never shown (``repr=False``). Case files are untrusted input
(``security.md``): the case id must be a plain name, the file is opened without following a
symbolic link, its size is capped, ``yaml.safe_load`` parses it, and errors name the file, the
item and the field, never a statement.
"""

import errno
import hashlib
import os
import re
import stat
from pathlib import Path
from typing import Any, Final, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from hugin.case.values import ID_PATTERN

KEY_DIR: Final = "key"
KEY_NAME: Final = "key.yaml"
KEY_FORMAT: Final = 2
# Case 1's key is about 150 KB; the cap stops a runaway file, not a long key.
MAX_KEY_BYTES: Final = 1024 * 1024

_CASE_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
# <code>.<section>.<clause> of testdata/procedures (ST-PR-01.5.2).
_CLAUSE_ID = re.compile(r"ST-[A-Z]{2}-\d{2}(?:\.\d+)+")


class KeyReadError(Exception):
    """The key cannot be read. The message names the file, item or field, never key text."""


class _KeyPart(BaseModel):
    # The key has many more fields than the sheet reads; they are ignored, not refused.
    model_config = ConfigDict(frozen=True, extra="ignore", hide_input_in_errors=True)


type ClauseId = str


class KeyCitation(_KeyPart):
    """Where an expected fact stands: a span of one source, half-open, in code points of the
    source's text (case schema ``TextSpan``). Its quote and section hint are case text and are
    not read."""

    source_id: str = Field(pattern=ID_PATTERN)
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)

    @model_validator(mode="after")
    def _shape(self) -> Self:
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be greater than char_start")
        return self


class KeyFact(_KeyPart):
    """An expected fact. ``clause_refs`` is empty for a fact no procedure clause governs;
    ``citations`` is empty for a fact the key cites nowhere."""

    id: str = Field(pattern=r"^f\.\d+$")
    kind: str = Field(min_length=1, max_length=64)
    statement_pl: str = Field(min_length=1, repr=False)
    clause_refs: tuple[ClauseId, ...] = Field(default=())
    citations: tuple[KeyCitation, ...] = Field(default=())
    # A fact that was not planted and is marked so (key format 2, f.059 of case 1): a run that
    # finds it is neither right nor wrong, and one that misses it misses nothing.
    scoring: Literal["acceptable_extra"] | None = None
    # The sub-kind: an age or a sex (patient_attribute), a diagnosis's role (diagnosis).
    attribute: str | None = Field(default=None, max_length=64)
    diagnosis_role: str | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def _clause_ids(self) -> Self:
        _check_clause_ids(self.clause_refs)
        return self


class KeyDeviation(_KeyPart):
    """A planted deviation: the clause it departs from and the clauses also acceptable."""

    id: str = Field(pattern=r"^dev\.\d+$")
    category: str = Field(min_length=1, max_length=64)
    statement_pl: str = Field(min_length=1, repr=False)
    clause_id: ClauseId
    also_acceptable: tuple[ClauseId, ...] = Field(default=())
    # Where the departure shows: the score sheet pairs a candidate with it by these.
    citations: tuple[KeyCitation, ...] = Field(default=())

    @model_validator(mode="after")
    def _clause_ids(self) -> Self:
        _check_clause_ids((self.clause_id, *self.also_acceptable))
        return self


class KeyExtra(_KeyPart):
    """A true departure that was not planted (``acceptable_extra``): its clause only."""

    clause_id: ClauseId

    @model_validator(mode="after")
    def _clause_ids(self) -> Self:
        _check_clause_ids((self.clause_id,))
        return self


class KeyDefect(_KeyPart):
    """A planted documentation defect: its id and, when it has one, the clause it touches
    (a candidate on that clause counts as ``acceptable_extra`` does, says the key)."""

    id: str = Field(pattern=r"^dft\.\d+$")
    clause_ref: ClauseId | None = None

    @model_validator(mode="after")
    def _clause_ids(self) -> Self:
        _check_clause_ids(() if self.clause_ref is None else (self.clause_ref,))
        return self


class CaseKey(_KeyPart):
    """The parts of a key the evaluation reads, with the SHA-256 of the file's bytes (for a
    run's manifest) and the key's ``author`` line (who wrote the statements)."""

    case_id: str
    key_format: Literal[2]
    author: str = Field(min_length=1, max_length=200)
    facts: tuple[KeyFact, ...]
    deviations: tuple[KeyDeviation, ...]
    acceptable_extra: tuple[KeyExtra, ...] = ()
    defects: tuple[KeyDefect, ...] = ()
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        ids = [fact.id for fact in self.facts] + [dev.id for dev in self.deviations]
        if repeated := sorted({i for i in ids if ids.count(i) > 1}):
            raise ValueError(f"ids repeat: {', '.join(repeated)}")
        return self


def _check_clause_ids(ids: tuple[str, ...]) -> None:
    for clause_id in ids:
        if not _CLAUSE_ID.fullmatch(clause_id):
            raise ValueError("a clause id is not of the form ST-XX-NN.N.N")


def key_path(cases_dir: Path, case_id: str) -> Path:
    """``<cases_dir>/<case_id>/key/key.yaml``; refuses a case id that is not a plain name."""
    if not _CASE_ID.fullmatch(case_id):
        raise KeyReadError("a case id is lower-case letters, digits and hyphens only")
    return cases_dir / case_id / KEY_DIR / KEY_NAME


def read_key(cases_dir: Path, case_id: str) -> CaseKey:
    """Read and validate the key of ``case_id`` under ``cases_dir`` (``Settings.cases_dir``)."""
    path = key_path(cases_dir, case_id)
    where = f"{case_id}/{KEY_DIR}/{KEY_NAME}"
    raw = _read(path, where)
    try:
        data = yaml.safe_load(raw.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError, RecursionError) as exc:
        # The parser's message may quote the file; its class is enough.
        raise KeyReadError(f"{where}: not UTF-8 YAML ({type(exc).__name__})") from exc
    if not isinstance(data, dict):
        raise KeyReadError(f"{where}: not a mapping")
    fields = {name: data[name] for name in CaseKey.model_fields if name in data}
    try:
        key = CaseKey.model_validate(fields | {"sha256": hashlib.sha256(raw).hexdigest()})
    except ValidationError as exc:
        raise KeyReadError(f"{where}: {_describe(exc, data)}") from exc
    if key.case_id != case_id:
        raise KeyReadError(f"{where}: its case_id is not {case_id}")
    return key


def _read(path: Path, where: str) -> bytes:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as exc:
        reason = "a symbolic link" if exc.errno == errno.ELOOP else exc.strerror
        raise KeyReadError(f"{where}: {reason or 'cannot be opened'}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise KeyReadError(f"{where}: not a regular file")
        parts: list[bytes] = []
        size = 0
        while part := os.read(fd, 64 * 1024):
            size += len(part)
            if size > MAX_KEY_BYTES:
                raise KeyReadError(f"{where}: larger than {MAX_KEY_BYTES} bytes")
            parts.append(part)
    finally:
        os.close(fd)
    return b"".join(parts)


def _describe(exc: ValidationError, data: dict[str, Any]) -> str:
    """Where and what, without input values. A position in ``facts`` or ``deviations`` is
    shown with the item's id when it has a plain one."""
    parts = []
    for error in exc.errors(include_input=False, include_url=False):
        loc = [str(part)[:64] for part in error["loc"]]
        if loc[0:1] in (["facts"], ["deviations"]) and loc[1:2] and loc[1].isdigit():
            loc[1] = _item_id(data.get(loc[0]), int(loc[1])) or loc[1]
        parts.append(f"{'.'.join(loc) or '(root)'}: {error['msg'][:200]}")
    return "; ".join(parts)


def _item_id(items: object, position: int) -> str | None:
    if not isinstance(items, list) or position >= len(items):
        return None
    item = items[position]
    found = item.get("id") if isinstance(item, dict) else None
    plain = isinstance(found, str) and re.fullmatch(r"(f|dev)\.\d+", found)
    return found if plain else None
