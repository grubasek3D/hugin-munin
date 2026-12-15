"""The procedure-change path, developer level (plan 1.2; user decisions D146-D148, 2026-11-15).

A new clause enters ``testdata/procedures/`` only through three steps:

1. **A proposal file**, ``testdata/procedures/proposals/PC-NNN-<slug>.yaml`` (``Proposal``):
   the target procedure, the placement, the clause text in Polish, why, where it comes from
   (decision, gap, case, finding), and its effect on every case: whether the case's documents
   comply with the clause, deviate from it or do not touch it, with the source lines that show
   it.
2. **A review** by the developer or administrator (today the user), who edits the proposal,
   sets ``status`` to ``accepted`` or ``rejected`` and fills ``review``.
3. **The apply script**, ``scripts/procedure-apply`` (``hugin.retrieval.proposal_apply``): it
   edits the procedures with ``plan_edits`` and ``write_plan``, marks the proposals
   ``applied`` (``mark_applied``) and runs the index rebuild, the retrieval sheet and the case
   checks.

**No existing clause id ever changes.** A new clause takes the next number at the end of its
section (``placement.after`` is that section's last clause), or opens a new section after the
file's last clause. Every edit is parsed by ``hugin.retrieval.procedures`` before and after,
and is refused unless every old clause keeps its id and its text. Applying a proposal whose
clause is already in place changes nothing, so a run can be repeated.

A proposal may also carry ``adaptations`` (optional, step PC2, D170): entries the apply appends
to the target procedure's front-matter ``adaptations`` list, in the form of the existing ones
(the general rule, the local choice, why), so that a local choice the clause makes is written
in the procedure beside it. Every other front-matter line stays as it is, and an entry already
in the list is not added again.

A proposal quotes case documents (the evidence of its effect on the cases): synthetic case
content, handled as if sensitive. Errors and reports name files, ids, sources and line numbers,
never a quote.

The product level (plan 1.7) will draft proposals of the same shape from a review's findings.
"""

import datetime as dt
import json
import os
import re
import tempfile
from collections import Counter
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from hugin.case.text import TextError, decode_plain, normalise_text
from hugin.retrieval.procedures import Procedure, ProcedureError, load_procedures, parse_procedure

PROPOSAL_FORMAT: Final = 1
PROPOSALS_DIR: Final = "proposals"  # under the procedures directory
MAX_PROPOSAL_BYTES: Final = 64 * 1024
MAX_KEY_BYTES: Final = 1024 * 1024

_CLAUSE_ID = re.compile(r"(?P<code>ST-[A-Z]{2}-\d{2})\.(?P<sec>[1-9]\d*)\.(?P<no>[1-9]\d*)")
# Any clause id a key may name (a key's own grammar, as tests/test_case_key_refs.py reads it).
_KEY_CLAUSE_ID = re.compile(r"(?P<code>ST-[A-Z]{2}-\d{2})(?:\.\d+)+")
_PRINTED_NUMBER = re.compile(r"\d+(?:\.\d+)*\.(?:\s|$)")  # "6.1. " or "6. "
_STATUS_LINE = re.compile(r"^status: (?P<status>[a-z]+)$", re.MULTILINE)
_APPLIED_NULL = re.compile(r"^applied: null$", re.MULTILINE)
_ADAPTATIONS_LINE: Final = "adaptations:"  # the front-matter key, a block list under it
_ADAPTATION_ITEM: Final = "  - "  # how every procedure writes an entry's first line

# A key is about 150 KB; libyaml's safe loader reads it ten times faster than the pure one.
_SAFE_LOADER: Final = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

type Status = Literal["proposed", "accepted", "rejected", "applied"]
type Effect = Literal["complies", "deviates", "not_touched"]


class ProposalError(ValueError):
    """A proposal file that cannot be read or breaks the format. Names the file and the field."""


class EditRefusedError(ValueError):
    """An edit that would be wrong or ambiguous. Nothing has been written."""


@dataclass(frozen=True, slots=True, order=True)
class ClauseRef:
    """A clause id taken apart: ``ST-PR-04.6.1`` is code ``ST-PR-04``, section 6, number 1."""

    code: str
    section: int
    number: int

    @classmethod
    def parse(cls, value: str) -> Self:
        match = _CLAUSE_ID.fullmatch(value)
        if match is None:
            raise ValueError(f"{value!r} is not a clause id <code>.<section>.<number>")
        return cls(match["code"], int(match["sec"]), int(match["no"]))

    def __str__(self) -> str:
        return f"{self.code}.{self.section}.{self.number}"


# --- the format ----------------------------------------------------------------------------


class _Part(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)


class Evidence(_Part):
    """A source line that shows a case's effect: ``quote`` stands on line ``line`` (1-based)
    of the raw file of source ``source`` in the case's ``sources/``."""

    source: str = Field(pattern=r"^s\d{2}$")
    line: int = Field(ge=1)
    quote: str = Field(min_length=3)


class CaseEffect(_Part):
    """What the clause means for one case's documents."""

    effect: Effect
    summary: str = Field(min_length=1)
    evidence: tuple[Evidence, ...] = Field(min_length=1)
    note: str | None = None
    # Key items a later step re-points or checks (ids of the case's key.yaml).
    key_items: tuple[str, ...] = ()


class Origin(_Part):
    decision: str = Field(pattern=r"^D\d+$")
    gap: str = Field(min_length=1)
    cases: tuple[str, ...] = Field(min_length=1)
    finding: str = Field(min_length=1)
    notes: tuple[str, ...] = ()


class Placement(_Part):
    """Where the clause goes. ``after`` is an existing clause (or the new clause of another
    proposal applied in the same run). Without ``new_section`` the new id is the next number in
    ``after``'s section; with it, the clause opens section ``after``'s + 1 as its clause 1."""

    after: str
    new_id: str
    new_section: str | None = None  # the new section's heading, without its number

    @model_validator(mode="after")
    def _numbering(self) -> Self:
        after, new = ClauseRef.parse(self.after), ClauseRef.parse(self.new_id)
        if after.code != new.code:
            raise ValueError(f"new_id {new} is not in the procedure of after ({after.code})")
        if self.new_section is None:
            if (new.section, new.number) != (after.section, after.number + 1):
                raise ValueError(
                    f"new_id must be {after.code}.{after.section}.{after.number + 1}, the next"
                    f" number after {after} in its section (no existing id may change)"
                )
            return self
        if (new.section, new.number) != (after.section + 1, 1):
            raise ValueError(
                f"a new section after {after} has the id {after.code}.{after.section + 1}.1"
            )
        heading = self.new_section
        if heading != heading.strip() or "\n" in heading or not heading:
            raise ValueError("new_section is one line with no surrounding whitespace")
        if heading.startswith("#") or _PRINTED_NUMBER.match(heading):
            raise ValueError("new_section is the heading text only, without '##' or a number")
        return self


class Adaptation(_Part):
    """An entry for the target procedure's front-matter ``adaptations`` list, in the form every
    procedure's entries have: the general rule, the hospital's local choice, and why."""

    general_rule: str
    local_choice: str
    why: str

    @field_validator("general_rule", "local_choice", "why")
    @classmethod
    def _one_line(cls, text: str) -> str:
        if not text or "\n" in text or text != text.strip():
            raise ValueError("an adaptation field is one line with no surrounding whitespace")
        if normalise_text(text) != text:
            raise ValueError("an adaptation field is not NFC")
        return text

    def as_entry(self) -> dict[str, str]:
        """The entry as the front matter's YAML reads it."""
        return self.model_dump()


class Review(_Part):
    by: str | None = None
    date: dt.date | None = None
    note: str | None = None


class ProceduresHash(_Part):
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class Applied(_Part):
    """Written by the apply script, never by hand. Each hash stands on a line ``sha256: <hex>``
    of its own, the form the detect-secrets hook lets through as a content hash."""

    date: dt.date
    procedures_before: ProceduresHash  # hugin.retrieval.index.corpus_sha256
    procedures_after: ProceduresHash


class Proposal(_Part):
    """One proposed clause (format 1). See the module docstring for the three steps."""

    proposal_format: Literal[1]
    id: str = Field(pattern=r"^PC-\d{3}$")
    status: Status
    title: str = Field(min_length=1)
    written: dt.date
    author: str = Field(min_length=1)
    origin: Origin
    target: str = Field(pattern=r"^ST-[A-Z]{2}-\d{2}$")
    placement: Placement
    clause_pl: str  # the clause text without its printed number
    # Appended to the target's front-matter ``adaptations`` list by the apply (optional).
    adaptations: tuple[Adaptation, ...] = ()
    rationale: str = Field(min_length=1)
    effect_on_cases: dict[str, CaseEffect] = Field(min_length=1)
    warnings: tuple[str, ...] = ()
    review: Review = Review()
    applied: Applied | None = None

    @field_validator("clause_pl")
    @classmethod
    def _one_paragraph(cls, text: str) -> str:
        if "\n" in text or text != text.strip():
            raise ValueError("the clause is one line with no surrounding whitespace")
        if _PRINTED_NUMBER.match(text):
            raise ValueError("the clause text starts without its number (the apply adds it)")
        if not text.endswith("."):
            raise ValueError("the clause ends with a full stop, as every clause does")
        if normalise_text(text) != text:
            raise ValueError("the clause text is not NFC")
        return text

    @field_validator("effect_on_cases")
    @classmethod
    def _case_ids(cls, effects: dict[str, CaseEffect]) -> dict[str, CaseEffect]:
        bad = [case_id for case_id in effects if not re.fullmatch(r"case-[a-z0-9-]+", case_id)]
        if bad:
            raise ValueError(f"not case ids: {bad}")
        return effects

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if ClauseRef.parse(self.placement.new_id).code != self.target:
            raise ValueError(f"the placement is not in the target {self.target}")
        if (self.status == "applied") != (self.applied is not None):
            raise ValueError("'applied' is filled exactly when the status is applied")
        if self.status != "proposed" and (self.review.by is None or self.review.date is None):
            raise ValueError(f"status {self.status}: name the reviewer and the date (review)")
        if len(set(self.adaptations)) != len(self.adaptations):
            raise ValueError("adaptations: an entry is given twice")
        return self

    @property
    def new_ref(self) -> ClauseRef:
        return ClauseRef.parse(self.placement.new_id)


@dataclass(frozen=True, slots=True)
class ProposalFile:
    path: Path
    proposal: Proposal


def read_proposal(path: Path) -> ProposalFile:
    """One proposal file, validated. Its name is ``<id>-<slug>.yaml``, and it holds the
    ``status:`` line (and, until applied, the ``applied: null`` line) that the apply rewrites."""
    raw = _read_capped(path, MAX_PROPOSAL_BYTES)
    try:
        data = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ProposalError(f"{path.name}: not valid YAML") from exc
    if not isinstance(data, dict):
        raise ProposalError(f"{path.name}: not a mapping")
    try:
        proposal = Proposal.model_validate(data)
    except ValidationError as exc:
        raise ProposalError(f"{path.name}: {_describe(exc)}") from exc
    if not (path.name.startswith(f"{proposal.id}-") and path.suffix == ".yaml"):
        raise ProposalError(f"{path.name}: the file name is not '{proposal.id}-<slug>.yaml'")
    statuses = _STATUS_LINE.findall(raw)
    if statuses != [proposal.status]:
        raise ProposalError(f"{path.name}: one top-level line 'status: {proposal.status}' needed")
    if proposal.applied is None and len(_APPLIED_NULL.findall(raw)) != 1:
        raise ProposalError(f"{path.name}: one top-level line 'applied: null' needed")
    return ProposalFile(path, proposal)


def load_proposals(directory: Path) -> list[ProposalFile]:
    """Every ``PC-*.yaml`` of ``directory`` (none when it does not exist), sorted by id."""
    if not directory.is_dir():
        return []
    files = sorted((read_proposal(p) for p in directory.glob("PC-*.yaml")), key=_by_id)
    repeated = [i for i, n in Counter(f.proposal.id for f in files).items() if n > 1]
    if repeated:
        raise ProposalError(f"proposal ids used twice: {', '.join(sorted(repeated))}")
    return files


def _by_id(proposal_file: ProposalFile) -> str:
    return proposal_file.proposal.id


def _read_capped(path: Path, limit: int) -> str:
    if path.is_symlink() or not path.is_file():
        raise ProposalError(f"{path.name}: not a regular file")
    raw = path.read_bytes()
    if len(raw) > limit:
        raise ProposalError(f"{path.name}: larger than {limit} bytes")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ProposalError(f"{path.name}: not UTF-8") from exc


def _describe(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in error['loc']) or '(top)'}: {error['msg']}"
        for error in exc.errors()
    )


# --- the check of every proposal against the procedures and the cases ----------------------


def case_ids(cases_dir: Path) -> list[str]:
    """The cases: directories of ``cases_dir`` with a manifest and a key."""
    return sorted(
        path.name
        for path in cases_dir.iterdir()
        if (path / "manifest.yaml").is_file() and (path / "key" / "key.yaml").is_file()
    )


def clean_cases(cases_dir: Path) -> list[str]:
    """The cases whose key plants no deviation at all (case 6): a clause they would break
    must be flagged in the proposal's ``warnings``."""
    return [c for c in case_ids(cases_dir) if not _read_key(cases_dir / c).get("deviations")]


def check_tree(files: Sequence[ProposalFile], procedures_dir: Path, cases_dir: Path) -> list[str]:
    """Every problem of the proposals against the procedures and the cases as they are now;
    an empty list when there is none. Reads only."""
    procedures = {p.code: p for p in load_procedures(procedures_dir)}
    cases = case_ids(cases_dir)
    clean = set(clean_cases(cases_dir))
    pending = [f for f in files if f.proposal.status in ("proposed", "accepted")]
    pending_new = {f.proposal.placement.new_id for f in pending}
    problems = _ambiguous([f for f in files if f.proposal.status != "rejected"], pending)
    for proposal_file in files:
        proposal = proposal_file.proposal
        where = f"{proposal.id} ({proposal_file.path.name})"
        procedure = procedures.get(proposal.target)
        if procedure is None:
            problems.append(f"{where}: no procedure {proposal.target}")
        elif proposal.status != "rejected":
            problems += _placement_problems(where, proposal, procedure, pending_new)
            problems += _adaptation_problems(where, proposal, procedure)
        problems += _effect_problems(where, proposal, cases_dir, cases, clean)
    return problems


def _ambiguous(live: Sequence[ProposalFile], pending: Sequence[ProposalFile]) -> list[str]:
    problems = []
    for new_id, n in Counter(f.proposal.placement.new_id for f in live).items():
        if n > 1:
            problems.append(f"ambiguous: {n} proposals claim the new id {new_id}")
    for after, n in Counter(f.proposal.placement.after for f in pending).items():
        if n > 1:
            problems.append(
                f"ambiguous: {n} pending proposals go after {after}; chain them (the second"
                " goes after the first one's new id)"
            )
    return problems


def _placement_problems(
    where: str, proposal: Proposal, procedure: Procedure, pending_new: Collection[str]
) -> list[str]:
    clauses = {clause.id: clause for clause in procedure.clauses}
    placement = proposal.placement
    in_place = clauses.get(placement.new_id)
    if proposal.status == "applied":
        if in_place is None or in_place.body != proposal.clause_pl:
            return [f"{where}: applied, but {placement.new_id} is not in the procedure as written"]
        return []
    if in_place is not None:
        if proposal.status == "accepted" and in_place.body == proposal.clause_pl:
            return []  # a run stopped before it marked the proposal; the next run marks it
        return [f"{where}: {placement.new_id} already exists in {procedure.code}"]
    if placement.after not in clauses and placement.after not in pending_new:
        return [f"{where}: no clause {placement.after} to go after"]
    return []


def _adaptation_problems(where: str, proposal: Proposal, procedure: Procedure) -> list[str]:
    """A procedure with no list for the proposal's adaptations; an applied proposal whose
    entries are not all in it."""
    if not proposal.adaptations:
        return []
    try:
        missing = _missing_adaptations(procedure.text, procedure.code, proposal)
    except EditRefusedError as exc:
        return [f"{where}: {exc}"]
    if proposal.status == "applied" and missing:
        return [
            f"{where}: applied, but {len(missing)} of its adaptations are not in the front matter"
            f" of {procedure.code}"
        ]
    return []


def _effect_problems(
    where: str, proposal: Proposal, cases_dir: Path, cases: Sequence[str], clean: Collection[str]
) -> list[str]:
    problems = []
    named = set(proposal.effect_on_cases)
    if named != set(cases):
        missing, extra = sorted(set(cases) - named), sorted(named - set(cases))
        problems.append(
            f"{where}: effect_on_cases must name every case (missing {missing}, unknown {extra})"
        )
    for case_id, effect in sorted(proposal.effect_on_cases.items()):
        if case_id not in cases:
            continue
        for evidence in effect.evidence:
            problem = _evidence_problem(cases_dir / case_id, evidence)
            if problem is not None:
                problems.append(f"{where}: {case_id} {evidence.source}:{evidence.line}: {problem}")
        warned = any(case_id in warning for warning in proposal.warnings)
        if effect.effect == "deviates" and case_id in clean and not warned:
            problems.append(
                f"{where}: {case_id} plants no deviation, and this clause would make it"
                " deviate: name it in 'warnings'"
            )
    return problems


def _evidence_problem(case_dir: Path, evidence: Evidence) -> str | None:
    """Why the quote does not stand on its line, or None. Never quotes the source."""
    found = sorted((case_dir / "sources").glob(f"{evidence.source}-*"))
    if len(found) != 1:
        return f"{len(found)} source files"
    try:
        lines = decode_plain(found[0].read_bytes()).split("\n")
    except TextError:
        return "the source is not plain UTF-8 text"
    if evidence.line > len(lines):
        return f"the source has {len(lines)} lines"
    if evidence.quote not in lines[evidence.line - 1]:
        return "the quote is not on this line"
    return None


# --- the edit ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FileEdit:
    """One procedure file before and after the run's proposals."""

    path: Path
    code: str
    before: str
    after: str
    inserted: tuple[str, ...]  # new clause ids written by this run
    in_place: tuple[str, ...]  # clause ids that were already there, as proposed
    adaptations: int = 0  # entries this run appends to the front matter's adaptations

    @property
    def changed(self) -> bool:
        return self.before != self.after


@dataclass(frozen=True, slots=True)
class EditPlan:
    edits: tuple[FileEdit, ...]  # one per target procedure, in code order
    proposals: tuple[ProposalFile, ...]  # in the order they were applied

    @property
    def changed(self) -> tuple[FileEdit, ...]:
        return tuple(edit for edit in self.edits if edit.changed)


def plan_edits(selected: Sequence[ProposalFile], procedures_dir: Path) -> EditPlan:
    """The edits of the ``selected`` proposals, computed in memory; nothing is written.

    Refused (``EditRefusedError``): a proposal that is not ``accepted``; two proposals for the same
    new id or after the same clause (their order would be a guess); an ``after`` that is not
    in the procedure, or not the last clause of its section (of the file, for a new section),
    since the clause could only go there by renumbering; a new id that exists with another
    text; ``adaptations`` for a procedure whose front matter has no block list of them. A new
    id that exists with the proposal's own text is left as it is (``in_place``); an adaptation
    entry already in the list is not added again."""
    for proposal_file in selected:
        status = proposal_file.proposal.status
        if status != "accepted":
            raise EditRefusedError(
                f"{proposal_file.proposal.id} is {status}: only an accepted proposal is applied"
            )
    problems = _ambiguous(selected, selected)
    if problems:
        raise EditRefusedError("; ".join(problems))
    by_code: dict[str, list[ProposalFile]] = {}
    for proposal_file in selected:
        by_code.setdefault(proposal_file.proposal.target, []).append(proposal_file)
    edits, order = [], []
    for code in sorted(by_code):
        group = sorted(by_code[code], key=lambda f: f.proposal.new_ref)
        path = procedure_path(procedures_dir, code)
        before = read_procedure_text(path)
        text = before
        inserted: list[str] = []
        in_place: list[str] = []
        added = 0
        for proposal_file in group:
            text, wrote = _insert(text, path.name, proposal_file.proposal)
            text, n_added = _add_adaptations(text, path.name, proposal_file.proposal)
            (inserted if wrote else in_place).append(proposal_file.proposal.placement.new_id)
            added += n_added
            order.append(proposal_file)
        _check_no_renumbering(path.name, before, text, inserted)
        edits.append(FileEdit(path, code, before, text, tuple(inserted), tuple(in_place), added))
    return EditPlan(tuple(edits), tuple(order))


def procedure_path(procedures_dir: Path, code: str) -> Path:
    found = sorted(procedures_dir.glob(f"{code}-*.md"))
    if len(found) != 1:
        raise EditRefusedError(f"{len(found)} files for {code} in {procedures_dir}")
    return found[0]


def read_procedure_text(path: Path) -> str:
    """The file's text, which must already be in the parser's normal form (NFC, ``\\n``), so
    that the parser's offsets are offsets in the file."""
    raw = path.read_bytes()
    try:
        text = decode_plain(raw)
    except TextError as exc:
        raise EditRefusedError(f"{path.name}: {exc}") from exc
    if raw.decode("utf-8") != text:
        raise EditRefusedError(f"{path.name}: not in normal form (NFC, \\n line endings)")
    return text


def _insert(text: str, filename: str, proposal: Proposal) -> tuple[str, bool]:
    """``text`` with the proposal's clause, and whether it was written (False: in place)."""
    try:
        procedure = parse_procedure(text, filename)
    except ProcedureError as exc:
        raise EditRefusedError(f"{proposal.id}: {exc}") from exc
    placement, new = proposal.placement, proposal.new_ref
    clauses = {clause.id: clause for clause in procedure.clauses}
    existing = clauses.get(placement.new_id)
    if existing is not None:
        heading = procedure.sections[new.section - 1].heading
        if existing.body == proposal.clause_pl and placement.new_section in (None, heading):
            return text, False
        raise EditRefusedError(f"{proposal.id}: {placement.new_id} exists with another text")
    anchor = clauses.get(placement.after)
    if anchor is None:
        raise EditRefusedError(f"{proposal.id}: no clause {placement.after} in {filename}")
    if placement.new_section is None:
        last = [c for c in procedure.clauses if c.section_no == anchor.section_no][-1]
        if last.id != anchor.id:
            raise EditRefusedError(
                f"{proposal.id}: {placement.after} is not the last clause of its section"
                f" ({last.id} is); a new clause goes at the end of its section, so that no id"
                " changes"
            )
        insertion = f"\n\n{new.section}.{new.number}. {proposal.clause_pl}"
    else:
        last = procedure.clauses[-1]
        if last.id != anchor.id or new.section != len(procedure.sections) + 1:
            raise EditRefusedError(
                f"{proposal.id}: a new section goes after the last clause of the file"
                f" ({last.id}), not after {placement.after}"
            )
        insertion = (
            f"\n\n## {new.section}. {placement.new_section}\n\n{new.section}.1."
            f" {proposal.clause_pl}"
        )
    return text[: anchor.char_end] + insertion + text[anchor.char_end :], True


def _check_no_renumbering(filename: str, before: str, after: str, inserted: Sequence[str]) -> None:
    """Every old clause keeps its id and its text; every old section its number and heading;
    the only new ids are the inserted ones."""
    try:
        old, new = parse_procedure(before, filename), parse_procedure(after, filename)
    except ProcedureError as exc:
        raise EditRefusedError(str(exc)) from exc
    new_texts = {clause.id: clause.text for clause in new.clauses}
    changed = [c.id for c in old.clauses if new_texts.get(c.id) != c.text]
    added = set(new_texts) - {clause.id for clause in old.clauses}
    old_heads = [(s.number, s.heading) for s in old.sections]
    new_heads = [(s.number, s.heading) for s in new.sections][: len(old_heads)]
    if changed or added != set(inserted) or old_heads != new_heads:
        raise EditRefusedError(f"{filename}: the edit would change existing clauses {changed}")


def render_adaptation(entry: Adaptation) -> str:
    """The entry's lines in the form of the procedures' own (each value a double-quoted YAML
    scalar, which JSON's string syntax is), without a final newline."""

    def quoted(value: str) -> str:
        return json.dumps(value, ensure_ascii=False)

    return (
        f"{_ADAPTATION_ITEM}general_rule: {quoted(entry.general_rule)}\n"
        f"    local_choice: {quoted(entry.local_choice)}\n"
        f"    why: {quoted(entry.why)}"
    )


def _front_matter(text: str, filename: str) -> tuple[int, int, dict[str, Any]]:
    """The front matter's YAML block (from after the opening ``---`` line to the end of the
    line before the closing one, its last newline included) and its parsed mapping."""
    start = len("---\n")
    end = text.find("\n---\n", start - 1)
    if not text.startswith("---\n") or end < 0:
        raise EditRefusedError(f"{filename}: no closed front matter")
    try:
        meta = yaml.safe_load(text[start : end + 1])
    except yaml.YAMLError as exc:
        raise EditRefusedError(f"{filename}: the front matter is not valid YAML") from exc
    if not isinstance(meta, dict):
        raise EditRefusedError(f"{filename}: the front matter is not a mapping")
    return start, end + 1, meta


def _missing_adaptations(text: str, filename: str, proposal: Proposal) -> list[Adaptation]:
    """The proposal's adaptation entries not yet in the front matter's list."""
    _, _, meta = _front_matter(text, filename)
    present = meta.get("adaptations")
    if not isinstance(present, list):
        raise EditRefusedError(f"{proposal.id}: {filename} has no 'adaptations' list")
    return [entry for entry in proposal.adaptations if entry.as_entry() not in present]


def _add_adaptations(text: str, filename: str, proposal: Proposal) -> tuple[str, int]:
    """``text`` with the proposal's missing adaptation entries at the end of the front matter's
    ``adaptations`` block list, and how many were added. Refused unless the list is a block
    list in the procedures' form and the front matter reads back as before plus the entries."""
    if not proposal.adaptations:
        return text, 0
    missing = _missing_adaptations(text, filename, proposal)
    if not missing:
        return text, 0
    start, end, meta = _front_matter(text, filename)
    lines = text[start:end].split("\n")  # the last element is "" (the block ends with \n)
    heads = [n for n, line in enumerate(lines) if line == _ADAPTATIONS_LINE]
    if len(heads) != 1 or not lines[heads[0] + 1].startswith(_ADAPTATION_ITEM):
        raise EditRefusedError(
            f"{proposal.id}: the adaptations of {filename} are not one block list of"
            f" '{_ADAPTATION_ITEM.strip()} ' entries"
        )
    stop = heads[0] + 1
    while lines[stop].startswith(" "):
        stop += 1
    lines[stop:stop] = [render_adaptation(entry) for entry in missing]
    edited = text[:start] + "\n".join(lines) + text[end:]
    expected = {**meta, "adaptations": [*meta["adaptations"], *(e.as_entry() for e in missing)]}
    if _front_matter(edited, filename)[2] != expected:
        raise EditRefusedError(
            f"{proposal.id}: adding the adaptations would change other lines of the front"
            f" matter of {filename}"
        )
    return edited, len(missing)


def procedures_after(plan: EditPlan, procedures: Sequence[Procedure]) -> list[Procedure]:
    """The procedure set as it will be once ``plan`` is written (for its hash)."""
    by_code = {edit.code: edit for edit in plan.changed}
    return [
        parse_procedure(by_code[p.code].after, by_code[p.code].path.name)
        if p.code in by_code
        else p
        for p in procedures
    ]


def write_plan(plan: EditPlan) -> None:
    """Write the changed procedure files. Refused, writing nothing, when a file changed since
    the plan was made."""
    for edit in plan.changed:
        if read_procedure_text(edit.path) != edit.before:
            raise EditRefusedError(f"{edit.path.name} changed since the edit was planned")
    for edit in plan.changed:
        _replace(edit.path, edit.after)


def mark_applied(proposal_file: ProposalFile, applied: Applied) -> ProposalFile:
    """Rewrite the proposal's ``status: accepted`` line and its ``applied: null`` line; the
    rest of the file (comments included) stays as it is. Returns the file read back."""
    if proposal_file.proposal.status != "accepted":
        raise EditRefusedError(f"{proposal_file.proposal.id} is not accepted")
    raw = proposal_file.path.read_text(encoding="utf-8")
    block = (
        "applied:\n"
        f"  date: {applied.date.isoformat()}\n"
        "  procedures_before:\n"
        f"    sha256: {applied.procedures_before.sha256}\n"
        "  procedures_after:\n"
        f"    sha256: {applied.procedures_after.sha256}"
    )
    raw, n_status = _STATUS_LINE.subn("status: applied", raw)
    raw, n_applied = _APPLIED_NULL.subn(block, raw)
    if (n_status, n_applied) != (1, 1):
        raise EditRefusedError(f"{proposal_file.path.name}: cannot mark it applied")
    _replace(proposal_file.path, raw)
    return read_proposal(proposal_file.path)


def _replace(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` through a temporary file in the same directory, keeping the
    file's mode, so that a crash leaves the old file or the new one, never half of one."""
    mode = path.stat().st_mode & 0o777
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        Path(tmp).chmod(mode)
        Path(tmp).replace(path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# --- the key items that point into a procedure ---------------------------------------------


@dataclass(frozen=True, slots=True)
class KeyRef:
    """A clause id a case's key names: the item (its id, or ``group[index]``), the field."""

    item: str
    field: str
    clause_id: str

    @property
    def code(self) -> str:
        return self.clause_id.split(".", 1)[0]


def key_refs(case_dir: Path, codes: Collection[str]) -> list[KeyRef]:
    """Every clause id of ``codes``' procedures that the case's ``key/key.yaml`` names, in any
    group and field (citations are skipped: they hold quotes, not references)."""
    found: list[KeyRef] = []
    for group, items in _read_key(case_dir).items():
        if not isinstance(items, list):
            continue
        for index, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            name = item.get("id") if isinstance(item.get("id"), str) else f"{group}[{index}]"
            for field, value in _strings(item, ""):
                match = _KEY_CLAUSE_ID.fullmatch(value)
                if match is not None and match["code"] in codes:
                    found.append(KeyRef(str(name), field, value))
    return found


def _strings(value: object, path: str) -> Iterator[tuple[str, str]]:
    match value:
        case str():
            yield path, value
        case Mapping():
            for key, inner in value.items():
                if key != "citations":
                    yield from _strings(inner, f"{path}.{key}" if path else str(key))
        case list():
            for index, inner in enumerate(value):
                yield from _strings(inner, f"{path}[{index}]")
        case _:
            return


def _read_key(case_dir: Path) -> dict[str, Any]:
    path = case_dir / "key" / "key.yaml"
    try:
        data = yaml.load(_read_capped(path, MAX_KEY_BYTES), Loader=_SAFE_LOADER)  # noqa: S506 (a safe loader)
    except yaml.YAMLError as exc:
        raise ProposalError(f"{case_dir.name}/key/key.yaml: not valid YAML") from exc
    if not isinstance(data, dict):
        raise ProposalError(f"{case_dir.name}/key/key.yaml: not a mapping")
    return data
