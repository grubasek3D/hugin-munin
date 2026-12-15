"""The strict parser of ``testdata/procedures/ST-*.md`` (design note ``tech/retrieval-v1.md``
section 2).

Layout, identical in all ten files: a YAML front matter between ``---`` lines (``code``,
``title``, ``clause_id_rule``, author notes that are not procedure text), the line
``# <code> <title>``, then ``## N. heading`` sections holding one-line paragraphs
``N.M. text`` separated by blank lines. The parser is strict on purpose: an unknown line, a
clause that does not repeat its section number, a duplicate id, a code that is not the
file's, or an id that breaks the file's own ``clause_id_rule`` is a ``ProcedureError``, never
a guess. Offsets are code points of the normalised text (``nfc-lf-v1``) of the whole file.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from hugin.case.text import TextError, decode_plain, normalise_text

_FRONT_FENCE = "---"
_H1 = re.compile(r"# (?P<code>\S+) (?P<title>\S.*)")
_H2 = re.compile(r"## (?P<no>[1-9]\d*)\. (?P<heading>\S.*)")
_CLAUSE = re.compile(r"(?P<sec>[1-9]\d*)\.(?P<no>[1-9]\d*)\. (?P<body>\S.*)")
_RULE = re.compile(r"printed (?P<printed>\d+(?:\.\d+)*)\. has the id (?P<id>\S+)")
_CODE = re.compile(r"ST-[A-Z]{2}-\d{2}")


class ProcedureError(ValueError):
    """A procedure file that breaks the layout. The message names the problem and the line."""


@dataclass(frozen=True, slots=True)
class Section:
    number: int
    heading: str  # without its number
    char_start: int  # of the ``## `` line
    char_end: int


@dataclass(frozen=True, slots=True)
class Clause:
    id: str  # <code>.<section>.<clause>
    section_no: int
    clause_no: int
    section_heading: str
    char_start: int  # of the printed number
    char_end: int  # after the paragraph's last character
    text: str  # verbatim, number included
    body: str  # text without its number


@dataclass(frozen=True, slots=True)
class Procedure:
    code: str
    title: str  # from the front matter
    text: str  # the whole normalised file
    body_start: int  # offset of the ``# `` line: the fixed chunker's unit starts here
    body_end: int  # after the last non-whitespace character
    sections: tuple[Section, ...]
    clauses: tuple[Clause, ...]


def parse_procedure(raw: str, filename: str | None = None) -> Procedure:
    """Parse one file's text. ``filename`` (a name or path) is checked against the code."""
    text = normalise_text(raw)
    lines = _lines(text)
    meta, body_first = _front_matter(lines)
    code = _code(meta, filename)
    title = meta.get("title")
    if not isinstance(title, str) or not title.strip():
        raise ProcedureError(f"{code}: front matter has no title")
    _check_rule(meta, code)

    reader = _BodyReader(code)
    for line_no, start, line in lines[body_first:]:
        if line.strip():
            reader.line(f"{code} line {line_no}", start, line)
    return reader.finish(title.strip(), text)


class _BodyReader:
    """The body's lines, one at a time; each line type has a method."""

    def __init__(self, code: str) -> None:
        self.code = code
        self.sections: list[Section] = []
        self.clauses: list[Clause] = []
        self.h1_start: int | None = None
        self.open_section: Section | None = None
        self.last_end = 0

    def line(self, where: str, start: int, line: str) -> None:
        self.last_end = start + len(line)
        if line != line.strip():
            raise ProcedureError(f"{where}: leading or trailing whitespace")
        if h1 := _H1.fullmatch(line):
            self._heading(where, start, h1["code"])
        elif h2 := _H2.fullmatch(line):
            self._section(where, start, int(h2["no"]), h2["heading"], line)
        elif cl := _CLAUSE.fullmatch(line):
            self._clause(where, start, line, int(cl["sec"]), int(cl["no"]), cl["body"])
        else:
            raise ProcedureError(f"{where}: unknown line type")

    def _heading(self, where: str, start: int, code: str) -> None:
        if self.h1_start is not None or self.open_section is not None:
            raise ProcedureError(f"{where}: second or misplaced '# ' heading")
        if code != self.code:
            raise ProcedureError(f"{where}: heading code {code} is not {self.code}")
        self.h1_start = start

    def _section(self, where: str, start: int, number: int, heading: str, line: str) -> None:
        if self.h1_start is None:
            raise ProcedureError(f"{where}: section before the '# ' heading")
        if number != len(self.sections) + 1:
            raise ProcedureError(f"{where}: section {number} after {len(self.sections)}")
        section = Section(number, heading, start, start + len(line))
        self.sections.append(section)
        self.open_section = section

    def _clause(self, where: str, start: int, line: str, sec: int, no: int, body: str) -> None:
        section = self.open_section
        if section is None:
            raise ProcedureError(f"{where}: clause outside a section")
        if sec != section.number:
            raise ProcedureError(f"{where}: clause {sec}.{no} in section {section.number}")
        clause_id = f"{self.code}.{sec}.{no}"
        if any(c.id == clause_id for c in self.clauses):
            raise ProcedureError(f"{where}: duplicate clause id {clause_id}")
        self.clauses.append(
            Clause(
                id=clause_id,
                section_no=sec,
                clause_no=no,
                section_heading=section.heading,
                char_start=start,
                char_end=start + len(line),
                text=line,
                body=body,
            )
        )

    def finish(self, title: str, text: str) -> Procedure:
        if self.h1_start is None:
            raise ProcedureError(f"{self.code}: no '# ' heading")
        if not self.clauses:
            raise ProcedureError(f"{self.code}: no clauses")
        with_clauses = {c.section_no for c in self.clauses}
        for section in self.sections:
            if section.number not in with_clauses:
                raise ProcedureError(f"{self.code}: section {section.number} has no clause")
        return Procedure(
            code=self.code,
            title=title,
            text=text,
            body_start=self.h1_start,
            body_end=self.last_end,
            sections=tuple(self.sections),
            clauses=tuple(self.clauses),
        )


def load_procedures(directory: Path) -> list[Procedure]:
    """Every ``ST-*.md`` of ``directory``, sorted by file name. Nothing else is read (D21)."""
    paths = sorted(directory.glob("ST-*.md"))
    if not paths:
        raise ProcedureError(f"no ST-*.md in {directory}")
    procedures = []
    for path in paths:
        try:
            raw = decode_plain(path.read_bytes())
        except TextError as exc:
            raise ProcedureError(f"{path.name}: {exc}") from exc
        procedures.append(parse_procedure(raw, path.name))
    codes = [p.code for p in procedures]
    if len(set(codes)) != len(codes):
        raise ProcedureError("two files share a code")
    return procedures


def _lines(text: str) -> list[tuple[int, int, str]]:
    """(1-based line number, char offset, line without its newline) for each line."""
    out = []
    offset = 0
    for no, line in enumerate(text.split("\n"), start=1):
        out.append((no, offset, line))
        offset += len(line) + 1
    return out


def _front_matter(lines: Sequence[tuple[int, int, str]]) -> tuple[dict[str, Any], int]:
    """The parsed front matter and the index in ``lines`` of the first line after it."""
    if not lines or lines[0][2] != _FRONT_FENCE:
        raise ProcedureError("the file does not start with a '---' front matter line")
    for index in range(1, len(lines)):
        if lines[index][2] == _FRONT_FENCE:
            block = "\n".join(line for _, _, line in lines[1:index])
            try:
                meta = yaml.safe_load(block)
            except yaml.YAMLError as exc:
                raise ProcedureError("front matter is not valid YAML") from exc
            if not isinstance(meta, dict):
                raise ProcedureError("front matter is not a mapping")
            return meta, index + 1
    raise ProcedureError("front matter is not closed")


def _code(meta: dict[str, Any], filename: str | None) -> str:
    code = meta.get("code")
    if not isinstance(code, str) or not _CODE.fullmatch(code):
        raise ProcedureError("front matter has no valid code")
    if filename is not None:
        name = Path(filename).name
        if not (name.startswith(f"{code}-") and name.endswith(".md")):
            raise ProcedureError(f"code {code} does not match the file name {name}")
    return code


def _check_rule(meta: dict[str, Any], code: str) -> None:
    """The file's own ``clause_id_rule`` must give its example id from the code."""
    rule = meta.get("clause_id_rule")
    match = _RULE.search(rule) if isinstance(rule, str) else None
    if match is None:
        raise ProcedureError(f"{code}: front matter has no readable clause_id_rule")
    if match["id"] != f"{code}.{match['printed']}":
        raise ProcedureError(f"{code}: id {match['id']} breaks the file's clause_id_rule")
