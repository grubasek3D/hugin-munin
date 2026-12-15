"""What the explorer serves, read once before the API listens: the case of the stored retrieval
run, its key, the procedures and the run's rankings.

- **The case** through the case loader (``load_case``): the sources rendered by
  ``render_source``, the text the key's citation offsets count in (code points; the
  ``${name}`` placeholders stay in it, no canary marker is filled in).
- **The facts** from the key (``hugin.eval.key``): every fact's id, kind, statement, gold
  clauses and citations; a citation's quote is the rendered source text at its span. The store
  is not read: it holds no case (the facts are the key's, not a model's).
- **The rankings** from the run (``hugin.api.run``), checked fresh first (``hugin.api.freshness``).
- **The clause texts** from ``testdata/procedures/`` (``load_procedures``), not from the index:
  the index holds chunks (a fixed-size chunk cuts across clauses, a clause chunk carries a
  context line), while the key's gold and the run's hits name clauses; the corpus hash the
  freshness check compares is the hash of these very files, so the text is the indexed one.
  Reading the files needs no database at request time.

Everything is checked against everything else here, so a request never meets a dangling id:
each citation's source exists and holds its span, each fact the run searched is a fact of the
key with the same gold clauses, each searched fact has a row for every index and search of the
run, with at least one hit, and each clause a row names is in the procedures. Every source
and fact id fits the pattern the API's routes take (``SOURCE_ID_PATTERN``,
``FACT_ID_PATTERN``), so no part of the case answers 422 on every request (review F7,
2026-11-17). Nothing here calls a model.
"""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from hugin.api.freshness import Expected, ReadyIndex, active_spec, require_fresh
from hugin.api.run import StoredRun, read_manifest, read_run
from hugin.case.loader import load_case
from hugin.case.manifest import CaseInput, Source
from hugin.core.config import Settings
from hugin.eval.key import CaseKey, KeyFact, read_key
from hugin.retrieval.index import corpus_sha256
from hugin.retrieval.procedures import load_procedures

# The ids the API's routes take (``hugin.api.app``): plain names, looked up, never a path. A
# source id is narrower than the case model's (no dot); a fact id is the key's ``f.`` and
# ASCII digits. A case or key with another id is refused at load (``_check_ids``).
SOURCE_ID_PATTERN: Final = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
FACT_ID_PATTERN: Final = r"^f\.[0-9]{1,62}$"


class ExplorerDataError(Exception):
    """The case, the key, the procedures and the run do not fit together. Names ids only."""


@dataclass(frozen=True, slots=True)
class ClauseInfo:
    """A procedure clause as the explorer shows it."""

    clause_id: str
    procedure_code: str
    procedure_title: str
    section_heading: str
    text: str


@dataclass(frozen=True, slots=True)
class ExplorerData:
    """The one case the API serves, with its key, its run and the clause texts."""

    case: CaseInput
    key: CaseKey
    run: StoredRun
    expected: Expected
    clauses: Mapping[str, ClauseInfo]

    @property
    def case_id(self) -> str:
        return self.case.case_id

    def source(self, source_id: str) -> Source | None:
        return next((s for s in self.case.sources if s.source_id == source_id), None)

    def fact(self, fact_id: str) -> KeyFact | None:
        return next((f for f in self.key.facts if f.id == fact_id), None)

    def text(self, source: Source) -> str:
        return source.content or ""


type ReadyIndexes = Callable[[str], Sequence[ReadyIndex]]


def load_explorer(settings: Settings, run_id: str, ready_indexes: ReadyIndexes) -> ExplorerData:
    """Read, check fresh and cross-check everything the API serves for ``run_id``.

    ``ready_indexes(embedder_id)`` lists the store's ready indexes of that embedder now (the API
    passes the retrieval store's list; tests pass a fake). Raises ``RunReadError``,
    ``KeyReadError``, ``ProcedureError``, ``CaseLoadError`` or ``RegistryError`` for an input
    that cannot be read, ``StaleRunError`` for a run that is not fresh and
    ``ExplorerDataError`` for inputs that do not fit together.
    """
    manifest = read_manifest(settings.retrieval_runs_dir, run_id)
    case_id = manifest.case.case_id
    key = read_key(settings.cases_dir, case_id)
    procedures = load_procedures(settings.procedures_dir)
    spec = active_spec(settings)
    expected = Expected(
        spec=spec,
        ready=tuple(ready_indexes(spec.embedder_id)),
        key_sha256=key.sha256,
        corpus_sha256=corpus_sha256(procedures),
    )
    require_fresh(manifest, expected)
    # The manifest just checked, not a second read of the file (review F6).
    run = read_run(settings.retrieval_runs_dir, run_id, manifest)
    case = load_case(settings.cases_dir / case_id)
    if case.data_origin != manifest.case.data_origin:
        raise ExplorerDataError(f"{case_id}: the run names another data origin than the case")
    clauses = {
        clause.id: ClauseInfo(
            clause_id=clause.id,
            procedure_code=procedure.code,
            procedure_title=procedure.title,
            section_heading=clause.section_heading,
            text=clause.text,
        )
        for procedure in procedures
        for clause in procedure.clauses
    }
    data = ExplorerData(case, key, run, expected, MappingProxyType(clauses))
    _check_ids(data)
    _check_citations(data)
    _check_rows(data)
    return data


def _check_ids(data: ExplorerData) -> None:
    for source in data.case.sources:
        if not re.fullmatch(SOURCE_ID_PATTERN, source.source_id):
            raise ExplorerDataError(
                f"source {source.source_id}: an id the API's routes do not take"
                f" ({SOURCE_ID_PATTERN}); the explorer would hide it"
            )
    for fact in data.key.facts:
        if not re.fullmatch(FACT_ID_PATTERN, fact.id):
            raise ExplorerDataError(
                f"key fact {fact.id}: an id the API's routes do not take ({FACT_ID_PATTERN});"
                " the explorer would hide it"
            )


def _check_citations(data: ExplorerData) -> None:
    for fact in data.key.facts:
        for citation in fact.citations:
            source = data.source(citation.source_id)
            if source is None:
                raise ExplorerDataError(f"{fact.id}: cites {citation.source_id}, not a source")
            if citation.char_end > len(data.text(source)):
                raise ExplorerDataError(
                    f"{fact.id}: its span in {citation.source_id} ends past the source's text"
                )


def _check_rows(data: ExplorerData) -> None:
    manifest = data.run.manifest
    searches = [(search.search, search.ef_search) for search in manifest.searches]
    searched = {query_id for query_id, *_ in data.run.fact_rows}
    for query_id in sorted(searched):
        fact = data.fact(query_id)
        if fact is None:
            raise ExplorerDataError(f"the run searched {query_id}, not a fact of the key")
        for index in manifest.indexes:
            for search, ef_search in searches:
                row = data.run.fact_rows.get((query_id, index.variant, search, ef_search))
                if row is None:
                    raise ExplorerDataError(
                        f"{query_id}: no row for {index.variant}, {search} {ef_search or ''}"
                    )
                if set(row.gold.strict) != set(fact.clause_refs):
                    raise ExplorerDataError(f"{query_id}: the run's gold is not the key's")
                if not row.top:  # review F7: the depth served is the shortest row's
                    raise ExplorerDataError(
                        f"{query_id}: no hit for {index.variant}, {search} {ef_search or ''}"
                    )
                for hit in row.top:
                    if unknown := [c for c in hit.clause_ids if c not in data.clauses]:
                        raise ExplorerDataError(f"{query_id}: hit names {unknown[0]}, no clause")
    unsearched = [f.id for f in data.key.facts if f.clause_refs and f.id not in searched]
    if unsearched:
        raise ExplorerDataError(f"the run did not search {unsearched[0]}, a fact with clauses")
