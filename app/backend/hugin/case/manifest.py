"""The input schema: the sources of one case (D-E-schema.md §3, package 1.0).

Two containers share one header and one ``Source`` type:

- ``CaseManifest`` is the case on disk, ``testdata/cases/<case-id>/manifest.yaml``. Each
  source names its ``file`` under ``sources/`` and carries no text.
- ``CaseInput`` is the loaded case: each source carries its ``content``, the text offsets are
  counted on. ``load_case`` returns it; an API request body will carry the same model.

A source is one ``Source`` with a ``source_kind`` (D2): the kinds share the common fields of
§3.2 and add their own (§3.3). The manifest holds no admission or death time (D13). The answer
key is not part of the input (V14).

Rules enforced here: V1 (origin and licence), V2 (unique source ids), V3 (doc_type), V4 (the
fields of each kind), V5 (content matches its hash), V6-V8 (in the value types), V10 within
the input, V13 (no identity outside ``content``). V15 is a warning: ``oversized_sources``.
"""

from datetime import date
from functools import cache
from typing import Annotated, Literal, Self
from zoneinfo import available_timezones

from pydantic import BaseModel, Discriminator, Field, Tag, field_validator, model_validator

from hugin.case.text import (
    PLACEHOLDER_NAME,
    MediaType,
    estimate_tokens,
    identity_problem,
    normalisation_tag,
    normalise_text,
    sha256_text,
)
from hugin.case.values import (
    LONG_CHARS,
    CaseBase,
    Id,
    LongWords,
    RoleRef,
    Sha256,
    Text,
    TextSpan,
    TimeStamp,
    Words,
    check_order,
    iter_models,
)
from hugin.case.vocabularies import doc_type_ids

# The ingest window of the dev model is 32 768 tokens (.ai/rules/backend.md). A source should
# stay under about 20 000 so the prompt and the answer still fit (style sheet 0.4). Ingest
# (package 1.4) should pass the active model's window from the registry instead.
SOURCE_TOKEN_BUDGET = 20_000

# Limits of one case (our choice): far above a real case (about 30 documents), finite at an
# API boundary. A source's text is at most what the loader reads from one file.
MAX_SOURCES = 200
MAX_CONTENT_CHARS = 1024 * 1024

# A file under sources/, relative to it: plain names joined by "/". No absolute path, no
# "." or ".." component, no hidden file, no backslash.
SOURCE_FILE_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]*(/[A-Za-z0-9][A-Za-z0-9_.-]*)*$"
type SourceFile = Annotated[str, Field(pattern=SOURCE_FILE_PATTERN, max_length=255)]
type PlaceholderName = Annotated[str, Field(pattern=PLACEHOLDER_NAME, max_length=64)]
type Content = Annotated[str, Field(min_length=1, max_length=MAX_CONTENT_CHARS)]


# --- Source: common part (§3.2) -------------------------------------------------------------


class SourceRelation(CaseBase):
    """A link to another source of the case; a correction is a link, never an overwrite."""

    target_source_id: Id
    relation: Literal["corrects", "replaces", "transcribes", "part_of", "attachment_to", "reply_to"]


class Part(CaseBase):
    """Part ``index`` of ``total`` of a document split to fit the ingest window."""

    index: int = Field(ge=1)
    total: int = Field(ge=1)

    @model_validator(mode="after")
    def _in_range(self) -> Self:
        if self.index > self.total:
            raise ValueError("part index is greater than total")
        return self


class Covers(CaseBase):
    """The period a document's content refers to: one day of a chart, one shift."""

    start: TimeStamp
    end: TimeStamp

    @model_validator(mode="after")
    def _order(self) -> Self:
        check_order(self.start, self.end, "covers")
        return self


class _SourceBase(CaseBase):
    """The fields every kind of source has (§3.2).

    ``file`` is required in a manifest, ``content`` in a loaded case; the containers enforce
    which. When ``content`` is present it must be non-empty normalised text whose SHA-256 is
    ``content_sha256`` (V5). The manifest carries no hash of the raw file: offsets and quotes
    refer to the normalised text only, and ``text_normalisation`` names how it was made.
    """

    source_id: Id
    doc_type: Annotated[str, Field(max_length=128)]
    doc_type_label: Words | None = Field(default=None, repr=False)
    title_as_written: Words | None = Field(default=None, repr=False)
    file: SourceFile | None = None
    # Text of the case stays out of repr, so a source printed in a log line does not carry it.
    content: Content | None = Field(default=None, repr=False)
    media_type: MediaType = "text/plain"
    content_sha256: Sha256
    text_normalisation: Annotated[str, Field(max_length=64)]
    # How a text/plain source was made; grid_wide_v1 tells the grid parser to parse it. An
    # e-mail's rendering is fixed by its media type, so it has none.
    rendering: Literal["native_text", "printout", "paper_transcription", "grid_wide_v1"] | None = (
        None
    )
    origin_medium: Literal["electronic", "paper", "scan", "unknown"] = "unknown"
    part: Part | None = None
    author: RoleRef | None = None
    written_at: TimeStamp | None = None
    covers: Covers | None = None
    status: Literal["final", "draft", "amended", "unknown"] = "unknown"
    relations: tuple[SourceRelation, ...] = Field(default=(), max_length=MAX_SOURCES)
    received_at: date | None = None

    @field_validator("doc_type")
    @classmethod
    def _v3(cls, value: str) -> str:
        if value != "other" and value not in doc_type_ids():
            raise ValueError("not a doc_type of the vocabulary, nor 'other' (V3)")
        return value

    @model_validator(mode="after")
    def _common(self) -> Self:
        if self.doc_type == "other" and self.doc_type_label is None:
            raise ValueError("doc_type 'other' needs doc_type_label (V3)")
        expected = normalisation_tag(self.media_type)
        if self.text_normalisation != expected:
            raise ValueError(
                f"text_normalisation for {self.media_type} is '{expected}' in this version"
            )
        if self.media_type == "message/rfc822" and self.rendering is not None:
            raise ValueError("an e-mail has no rendering: its media type fixes it")
        if any(r.target_source_id == self.source_id for r in self.relations):
            raise ValueError("a source cannot relate to itself")
        if self.content is not None:
            if normalise_text(self.content) != self.content:
                raise ValueError("content is not normalised text (NFC, \\n line endings)")
            if sha256_text(self.content) != self.content_sha256:
                raise ValueError("content_sha256 does not match the content (V5)")
        return self


# --- Source kinds (§3.3, V4) ---------------------------------------------------------------


class RecordSource(_SourceBase):
    """A document of the medical record or its registers."""

    source_kind: Literal["record"]


class CertificateSource(_SourceBase):
    """The death certificate, a statutory document outside the record."""

    source_kind: Literal["certificate"]
    issued_by: RoleRef | None = None


class CorrespondenceSource(_SourceBase):
    """E-mail, a letter, a family complaint. An e-mail is a raw RFC 822 file (D11)."""

    source_kind: Literal["correspondence"]
    sender: RoleRef
    recipients: tuple[RoleRef, ...] = Field(default=(), max_length=MAX_SOURCES)
    # The time written, required for this kind; the body refers to earlier times.
    sent_at: TimeStamp
    subject_as_written: Words | None = Field(default=None, repr=False)


class InterviewNoteSource(_SourceBase):
    """The reviewer's notes of a conversation: recall, recorded weeks after the events."""

    source_kind: Literal["interview_note"]
    interviewer: RoleRef
    interviewee: RoleRef
    interview_at: TimeStamp
    notes_written_at: TimeStamp | None = None
    mode: Literal["in_person", "phone", "video", "written", "unknown"] = "unknown"
    # No default: "unknown" must be a choice, not an omission (§3.3).
    interviewee_saw_record: Literal["yes", "no", "unknown"]

    @field_validator("interviewee_saw_record", mode="before")
    @classmethod
    def _yaml_bool(cls, value: object) -> object:
        # YAML 1.1 reads a bare yes or no as a boolean.
        match value:
            case True:
                return "yes"
            case False:
                return "no"
            case _:
                return value


class StaffStatementSource(_SourceBase):
    """A memo or an employee's explanation, written under possible disciplinary exposure."""

    source_kind: Literal["staff_statement"]
    statement_type: Literal["notatka_sluzbowa", "wyjasnienia", "other"]
    addressed_to: RoleRef | None = None
    legal_note: Annotated[str, Field(min_length=1, max_length=LONG_CHARS)] | None = Field(
        default=None, repr=False
    )


class OperatorAnswerSource(_SourceBase):
    """A written answer to an item of the "to clarify" list; a source like any other. Its
    doc_type is the local id ``src.odpowiedz_operatora``."""

    source_kind: Literal["operator_answer"]
    operator: RoleRef
    # The case-model Gap this answers (§3.3 calls it question_ref; renamed so it is not
    # confused with Gap.question_ref). The gap lives in the case model: only its shape is
    # checked here.
    gap_id: Id | None = None
    question_text: LongWords = Field(repr=False)
    answered_at: TimeStamp
    knowledge_basis: Literal["first_hand", "relayed", "from_document", "unknown"]
    relayed_from: RoleRef | None = None
    from_source_id: Id | None = None

    @model_validator(mode="after")
    def _basis(self) -> Self:
        if self.knowledge_basis == "relayed" and self.relayed_from is None:
            raise ValueError("knowledge_basis 'relayed' needs relayed_from (V4)")
        if self.knowledge_basis == "from_document" and self.from_source_id is None:
            raise ValueError("knowledge_basis 'from_document' needs from_source_id (V4)")
        return self


class QualityRecordSource(_SourceBase):
    """An adverse-event report, the register, a mortality-review protocol."""

    source_kind: Literal["quality_record"]


class OtherSource(_SourceBase):
    """Anything else; it must be named (§2.6)."""

    source_kind: Literal["other"]

    @model_validator(mode="after")
    def _named(self) -> Self:
        if self.doc_type_label is None:
            raise ValueError("source_kind 'other' needs doc_type_label (V4)")
        return self


def _source_kind(value: object) -> object:
    if isinstance(value, dict):
        return value.get("source_kind")
    return getattr(value, "source_kind", None)


# A callable discriminator so that an unknown kind gets a fixed message: the default one
# quotes the value it found, and a manifest's text must not reach an error message.
type Source = Annotated[
    Annotated[RecordSource, Tag("record")]
    | Annotated[CertificateSource, Tag("certificate")]
    | Annotated[CorrespondenceSource, Tag("correspondence")]
    | Annotated[InterviewNoteSource, Tag("interview_note")]
    | Annotated[StaffStatementSource, Tag("staff_statement")]
    | Annotated[OperatorAnswerSource, Tag("operator_answer")]
    | Annotated[QualityRecordSource, Tag("quality_record")]
    | Annotated[OtherSource, Tag("other")],
    Discriminator(
        _source_kind,
        custom_error_type="source_kind",
        custom_error_message="source_kind is missing or not one of the eight kinds (V4)",
        custom_error_context={},
    ),
]


# --- The case (§3.1) -----------------------------------------------------------------------


@cache
def _timezones() -> frozenset[str]:
    return frozenset(available_timezones())


class _CaseHeader(CaseBase):
    """What a manifest and a loaded case share (§3.1, without ``known_frame``: D13)."""

    # 1 while the schema is a draft under the user's review; a change after it is version 2.
    schema_version: Literal[1]
    case_id: Id
    title: Text | None = None
    setting: Text | None = None
    language: Literal["pl"]
    timezone: Annotated[str, Field(max_length=64)] = "Europe/Warsaw"
    data_origin: Literal["synthetic", "open_source"]
    licence: Text | None = None
    author: Text
    created: date
    # The bare names of the ${name} placeholders the sources use (style sheet 1.7). Required
    # for a synthetic case: every test case carries canary markers (data-handling rule).
    canary_placeholders: tuple[PlaceholderName, ...] = Field(default=(), max_length=MAX_SOURCES)
    sources: tuple[Source, ...] = Field(min_length=1, max_length=MAX_SOURCES)

    @field_validator("timezone")
    @classmethod
    def _iana(cls, value: str) -> str:
        if value not in _timezones():
            raise ValueError("not an IANA time zone name")
        return value

    @model_validator(mode="after")
    def _case_rules(self) -> Self:
        if self.data_origin == "open_source" and self.licence is None:
            raise ValueError("an open-source case needs its licence (V1)")
        if self.data_origin == "synthetic" and not self.canary_placeholders:
            raise ValueError("a synthetic case names at least one canary placeholder")
        if len(set(self.canary_placeholders)) != len(self.canary_placeholders):
            raise ValueError("canary_placeholders repeats a name")
        ids = [source.source_id for source in self.sources]
        if len(set(ids)) != len(ids):
            raise ValueError("source_id values repeat (V2)")
        self._v10()
        self._v13()
        return self

    def _v10(self) -> None:
        hashes = {source.source_id: source.content_sha256 for source in self.sources}
        for source in self.sources:
            referenced = {relation.target_source_id for relation in source.relations}
            if isinstance(source, OperatorAnswerSource) and source.from_source_id is not None:
                referenced.add(source.from_source_id)
            for span in input_spans(source):
                referenced.add(span.source_id)
                if span.content_sha256 not in (None, hashes.get(span.source_id)):
                    raise ValueError(f"{source.source_id}: a span computed on another text (V10)")
            unknown = referenced - hashes.keys()
            if unknown:
                raise ValueError(f"{source.source_id} refers to unknown {sorted(unknown)} (V10)")

    def _v13(self) -> None:
        for path, value in _strings(self, "case"):
            problem = identity_problem(value)
            if problem is not None:
                raise ValueError(f"{path} holds {problem}; only content may (V13)")


def input_spans(source: BaseModel) -> list[TextSpan]:
    """The spans in a source's own fields (the span of ``written_at``, ``sent_at``...)."""
    return [model for model in iter_models(source) if isinstance(model, TextSpan)]


# Fields V13 does not look at: the text itself, and a hash (hex digits, not identity).
_V13_EXEMPT = frozenset({"content", "content_sha256"})


def _strings(value: object, path: str) -> list[tuple[str, str]]:
    """Every string in ``value`` with its path, except the fields exempt from V13."""
    found: list[tuple[str, str]] = []
    if isinstance(value, str):
        found.append((path, value))
    elif isinstance(value, BaseModel):
        for name in type(value).model_fields:
            if name not in _V13_EXEMPT:
                found.extend(_strings(getattr(value, name), f"{path}.{name}"))
    elif isinstance(value, tuple):
        for index, item in enumerate(value):
            found.extend(_strings(item, f"{path}[{index}]"))
    return found


class CaseManifest(_CaseHeader):
    """The case on disk: every source names its own file under ``sources/``, holds no text."""

    @model_validator(mode="after")
    def _on_disk(self) -> Self:
        files: set[str] = set()
        for source in self.sources:
            if source.file is None:
                raise ValueError(f"{source.source_id}: a manifest source needs its file")
            if source.content is not None:
                raise ValueError(f"{source.source_id}: a manifest carries no content")
            if source.file in files:
                raise ValueError(f"{source.source_id}: a file named by two sources")
            files.add(source.file)
        return self


class CaseInput(_CaseHeader):
    """The loaded case: every source holds its normalised text (what ``load_case`` returns,
    and what an API request will carry). ``file`` stays when the text came from one.

    A span in a source's own fields (the span of a ``written_at``, for example) is checked
    against the text it cites: its quote, prefix and suffix must stand at its offsets.
    """

    @model_validator(mode="after")
    def _loaded(self) -> Self:
        for source in self.sources:
            if source.content is None:
                raise ValueError(f"{source.source_id}: a loaded source needs its content")
        for source in self.sources:
            for span in input_spans(source):
                if not span_matches(span, self.content_of(span.source_id)):
                    raise ValueError(f"{source.source_id}: a span does not match its text (V9)")
        return self

    def content_of(self, source_id: str) -> str:
        """The text of a source; ``KeyError`` for an unknown id."""
        for source in self.sources:
            if source.source_id == source_id and source.content is not None:
                return source.content
        raise KeyError(source_id)


def span_matches(span: TextSpan, text: str) -> bool:
    """The quote, prefix and suffix of ``span`` stand at its offsets in ``text``."""
    before = text[max(0, span.char_start - len(span.prefix or "")) : span.char_start]
    after = text[span.char_end : span.char_end + len(span.suffix or "")]
    return (
        text[span.char_start : span.char_end] == span.quote
        and before == (span.prefix or "")
        and after == (span.suffix or "")
    )


# --- V15: the ingest window (a warning) ------------------------------------------------------


class SizeWarning(BaseModel):
    """A source whose estimated tokens exceed the budget. Ids and numbers only, no text, so
    it may be logged."""

    source_id: str
    estimated_tokens: int
    budget: int
    declares_part: bool


def oversized_sources(
    case: CaseInput, budget: int = SOURCE_TOKEN_BUDGET
) -> tuple[SizeWarning, ...]:
    """The sources that may not fit the ingest window (V15).

    The estimate is code points divided by ``CHARS_PER_TOKEN``. A source that declares
    ``part`` is still reported when it is too large: each part is ingested on its own.
    """
    warnings = []
    for source in case.sources:
        tokens = estimate_tokens(source.content or "")
        if tokens > budget:
            warnings.append(
                SizeWarning(
                    source_id=source.source_id,
                    estimated_tokens=tokens,
                    budget=budget,
                    declares_part=source.part is not None,
                )
            )
    return tuple(warnings)
