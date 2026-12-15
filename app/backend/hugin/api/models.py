"""The explorer API's response models (pydantic, as every boundary of the app).

Every response that shows facts says where they come from (``origin`` and ``facts_label``):
the key, written by the case author, not the model. Every response that shows clauses names
the stored run, its variant and search, and says it is not a live search. The case's data
origin is in every case response (honest labels, scope brief section 6).
"""

from datetime import date, datetime
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

FACTS_LABEL: Final = "facts from the key, not from the model"
RETRIEVAL_LABEL: Final = (
    "clauses from a stored run of the retrieval sheet, not a live search; its queries were"
    " the key's statements"
)
CLAUSE_TEXT_SOURCE: Final = (
    "testdata/procedures (the files the indexes were built from: the run's corpus hash is theirs)"
)
DATA_ORIGIN_LABELS: Final = {
    "synthetic": "a synthetic case: invented from start to end, no real patient",
    "open_source": "an open-source case",
}


class _Response(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Health(_Response):
    status: Literal["ok"] = "ok"
    case_id: str
    run_id: str


class SourceSummary(_Response):
    source_id: str
    source_kind: str
    doc_type: str
    doc_type_label: str | None
    title_as_written: str | None
    media_type: str
    rendering: str | None
    n_chars: int = Field(ge=0, description="length of the rendered text in code points")


class CaseSummary(_Response):
    case_id: str
    title: str | None
    data_origin: str
    data_origin_label: str
    language: str
    n_sources: int
    n_facts: int
    retrieval_run_id: str


class CaseDetail(CaseSummary):
    setting: str | None
    licence: str | None
    author: str
    created: date
    timezone: str
    sources: list[SourceSummary]


class Span(_Response):
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)


class SourceText(_Response):
    """A source's rendered text, whole or a fragment; offsets are code points on the whole
    text, half-open, as the key's citations count them."""

    case_id: str
    source_id: str
    n_chars: int
    fragment_start: int
    fragment_end: int
    text: str
    highlight: Span | None = Field(description="the span asked for, on the whole text")
    data_origin_label: str


class Citation(_Response):
    source_id: str
    char_start: int
    char_end: int
    quote: str = Field(description="the rendered source text at the span")


class Fact(_Response):
    fact_id: str
    kind: str
    statement_pl: str
    clause_refs: list[str] = Field(description="the key's gold clauses for this fact")
    citations: list[Citation]
    origin: Literal["key"] = "key"
    facts_label: str = FACTS_LABEL


class FactList(_Response):
    case_id: str
    origin: Literal["key"] = "key"
    facts_label: str = FACTS_LABEL
    key_author: str
    data_origin_label: str
    facts: list[Fact]


class ClauseText(_Response):
    clause_id: str
    procedure_code: str
    procedure_title: str
    section_heading: str
    text: str
    gold: bool = Field(description="one of the key's gold clauses for the fact")


class RankedHit(_Response):
    """One ranked chunk of the index and the clauses it hits (one for a clause chunk)."""

    rank: int = Field(ge=1)
    doc_code: str
    chunk_no: int
    distance: float
    gold: bool
    clauses: list[ClauseText]


class GoldRank(_Response):
    """Where the run found the key's first gold clause (strict view); null when not within
    the search's depth."""

    chunk_rank: int | None
    clause_rank: int | None
    depth: int


class FactClauses(_Response):
    case_id: str
    fact_id: str
    origin: Literal["key"] = "key"
    facts_label: str = FACTS_LABEL
    run_id: str
    variant: str
    search: Literal["exact", "hnsw"]
    ef_search: int | None
    k: int
    searched: bool = Field(description="false for a fact the key gives no clause")
    gold_clause_ids: list[str]
    gold_rank: GoldRank | None
    hits: list[RankedHit]
    retrieval_label: str = RETRIEVAL_LABEL
    query_source: str = Field(description="who wrote the queries, from the run's manifest")
    clause_text_source: str = CLAUSE_TEXT_SOURCE


class SearchOption(_Response):
    search: Literal["exact", "hnsw"]
    ef_search: int | None


class AgreementEntry(_Response):
    index_id: str
    variant: str
    build_placement: str
    check_placement: str
    min_cosine: float
    level: float
    passed: bool


class RetrievalRun(_Response):
    """The run the explorer serves and why it counts as fresh (``hugin.api.freshness``)."""

    case_id: str
    run_id: str
    created_at: datetime
    embedder_id: str
    query_placement: str
    variants: list[str]
    searches: list[SearchOption]
    max_k: int
    agreement: list[AgreementEntry]
    freshness: str
    retrieval_label: str = RETRIEVAL_LABEL
    query_source: str
