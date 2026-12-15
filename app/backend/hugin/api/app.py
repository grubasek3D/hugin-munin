"""The explorer's FastAPI app: read-only endpoints over one case, its key and a stored run.

Built by ``create_app`` from an ``ExplorerData`` read and checked before the server listens
(``hugin.api.data``); the data sits on ``app.state`` and every endpoint reads it through a
dependency. No endpoint writes anything, opens a file or calls a model or a store: a request's
ids are matched against what was loaded (plain names, checked by pattern first), never joined
into a path. Every route takes GET only.

- ``GET /api/health``
- ``GET /api/cases`` and ``GET /api/cases/{case_id}`` (with its sources)
- ``GET /api/cases/{case_id}/sources`` and ``.../sources/{source_id}``
- ``GET /api/cases/{case_id}/sources/{source_id}/text[?start=&end=&context=]``: the rendered
  text, whole or a fragment around a span, the span marked
- ``GET /api/cases/{case_id}/facts`` and ``.../facts/{fact_id}``: the key's facts with their
  citations (source id, span, quote)
- ``GET /api/cases/{case_id}/facts/{fact_id}/clauses[?variant=&search=&ef_search=&k=]``: the top
  k ranked chunks of the stored run for the fact, their clauses' texts, the key's gold marked
- ``GET /api/cases/{case_id}/retrieval``: the run, its agreement record, its options

Same origin: the built frontend (EX-UI) is served by this app from ``frontend_dir`` at ``/``,
so no CORS. The page has no client-side routes, so no deep link needs ``index.html`` under
another path. Every answer carries ``CONTENT_SECURITY_POLICY`` (this origin only, nothing
inline, Trusted Types required). The interactive docs page is off (it loads its scripts from
a CDN); the schema is at ``/api/openapi.json``. Requests must name a loopback host
(``TrustedHostMiddleware``): a page elsewhere cannot read the API through a DNS name rebound
to 127.0.0.1.
"""

from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Annotated, Final, Literal

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from fastapi import Path as PathParam
from fastapi import Query as QueryParam
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from hugin.api.data import FACT_ID_PATTERN, SOURCE_ID_PATTERN, ExplorerData
from hugin.api.freshness import REFRESH_HINT
from hugin.api.models import (
    DATA_ORIGIN_LABELS,
    AgreementEntry,
    CaseDetail,
    CaseSummary,
    Citation,
    ClauseText,
    Fact,
    FactClauses,
    FactList,
    GoldRank,
    Health,
    RankedHit,
    RetrievalRun,
    SearchOption,
    SourceSummary,
    SourceText,
    Span,
)
from hugin.case.manifest import Source
from hugin.eval.key import KeyFact

API_PREFIX: Final = "/api"
# Plain names only: what a request names is looked up, never used as a path. The source and
# fact patterns live in ``hugin.api.data``, which refuses at load a case or key with an id
# they do not take (review F7, 2026-11-17: such an id answered 422 on every route).
CASE_ID_PATTERN: Final = r"^[a-z0-9][a-z0-9-]{0,62}$"
VARIANT_PATTERN: Final = r"^[a-z0-9][a-z0-9_-]{0,63}$"
# Code points of context on each side of a span; a fragment never exceeds 2 * this + the span.
DEFAULT_CONTEXT: Final = 300
MAX_CONTEXT: Final = 4000
# The hosts a browser may name: explorer-view.sh's bridge and the e2e tests' API listen on
# 127.0.0.1 (D149, D112).
LOOPBACK_HOSTS: Final = ("127.0.0.1", "localhost")
READ_ONLY_METHODS: Final = frozenset({"GET", "HEAD"})
# The page's content security policy (step EX-UI), on every answer: the bundle's own scripts and
# stylesheet, calls to this origin only, nothing inline (the frontend declares no component
# styles, which Angular would insert as inline <style> elements), no other origin, no frame, no
# form target, no plugin. A JSON answer opened as a page runs nothing. Trusted Types (user
# decision D155, P45, 2026-11-15): the DOM's script sinks (innerHTML, insertAdjacentHTML, a
# script's text, eval-like calls) refuse a plain string, so text from the case or the API
# cannot become markup or code by a slip in the page; the page runs under it unchanged (step
# PW1's probe, scripts/e2e.sh). No trusted-types directive: Angular makes its own policy.
CONTENT_SECURITY_POLICY: Final = "; ".join(
    (
        "default-src 'none'",
        "script-src 'self'",
        "style-src 'self'",
        "img-src 'self'",
        "font-src 'self'",
        "connect-src 'self'",
        "manifest-src 'self'",
        "base-uri 'self'",
        "form-action 'none'",
        "frame-ancestors 'none'",
        "require-trusted-types-for 'script'",
    )
)

CaseId = Annotated[str, PathParam(pattern=CASE_ID_PATTERN)]
SourceId = Annotated[str, PathParam(pattern=SOURCE_ID_PATTERN)]
FactId = Annotated[str, PathParam(pattern=FACT_ID_PATTERN)]


def explorer(request: Request) -> ExplorerData:
    """The data the app was built with."""
    data: ExplorerData = request.app.state.explorer
    return data


Data = Annotated[ExplorerData, Depends(explorer)]


def create_app(
    data: ExplorerData,
    *,
    frontend_dir: Path | None = None,
    allowed_hosts: Sequence[str] = LOOPBACK_HOSTS,
) -> FastAPI:
    """The explorer app over ``data``; the built frontend at ``/`` when ``frontend_dir`` holds
    an ``index.html``."""
    app = FastAPI(
        title="Hugin Munin case explorer",
        docs_url=None,
        redoc_url=None,
        openapi_url=f"{API_PREFIX}/openapi.json",
    )
    app.state.explorer = data
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))
    app.middleware("http")(_headers)
    app.include_router(_router())
    if frontend_dir is not None and (frontend_dir / "index.html").is_file():
        # After the API routes: /api/... never reaches the files. No symbolic link is followed.
        app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
    return app


async def _headers(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = CONTENT_SECURITY_POLICY
    if request.url.path.startswith(API_PREFIX):
        # Case text: kept out of the browser's disk cache.
        response.headers["Cache-Control"] = "no-store"
    else:
        # The page's files: asked again each time (a 304 when unchanged), so a new build's
        # index.html never points at the old build's deleted bundle files.
        response.headers["Cache-Control"] = "no-cache"
    return response


def _router() -> APIRouter:
    router = APIRouter(prefix=API_PREFIX)

    @router.get("/health")
    async def health(data: Data) -> Health:
        return Health(case_id=data.case_id, run_id=data.run.run_id)

    @router.get("/cases")
    async def cases(data: Data) -> list[CaseSummary]:
        return [_summary(data)]

    @router.get("/cases/{case_id}")
    async def case(case_id: CaseId, data: Data) -> CaseDetail:
        _require_case(data, case_id)
        head = data.case
        return CaseDetail(
            **_summary(data).model_dump(),
            setting=head.setting,
            licence=head.licence,
            author=head.author,
            created=head.created,
            timezone=head.timezone,
            sources=[_source_summary(data, source) for source in head.sources],
        )

    @router.get("/cases/{case_id}/sources")
    async def sources(case_id: CaseId, data: Data) -> list[SourceSummary]:
        _require_case(data, case_id)
        return [_source_summary(data, source) for source in data.case.sources]

    @router.get("/cases/{case_id}/sources/{source_id}")
    async def source(case_id: CaseId, source_id: SourceId, data: Data) -> SourceSummary:
        return _source_summary(data, _require_source(data, case_id, source_id))

    @router.get("/cases/{case_id}/sources/{source_id}/text")
    async def source_text(
        case_id: CaseId,
        source_id: SourceId,
        data: Data,
        start: Annotated[int | None, QueryParam(ge=0)] = None,
        end: Annotated[int | None, QueryParam(gt=0)] = None,
        context: Annotated[int, QueryParam(ge=0, le=MAX_CONTEXT)] = DEFAULT_CONTEXT,
    ) -> SourceText:
        found = _require_source(data, case_id, source_id)
        text = data.text(found)
        if start is None and end is None:
            lo, hi, highlight = 0, len(text), None
        else:
            if start is None or end is None:
                raise HTTPException(422, "start and end come together")
            if not start < end <= len(text):
                raise HTTPException(422, f"the span must lie in the text (0 to {len(text)})")
            lo, hi = max(0, start - context), min(len(text), end + context)
            highlight = Span(char_start=start, char_end=end)
        return SourceText(
            case_id=data.case_id,
            source_id=found.source_id,
            n_chars=len(text),
            fragment_start=lo,
            fragment_end=hi,
            text=text[lo:hi],
            highlight=highlight,
            data_origin_label=_origin_label(data),
        )

    @router.get("/cases/{case_id}/facts")
    async def facts(case_id: CaseId, data: Data) -> FactList:
        _require_case(data, case_id)
        return FactList(
            case_id=data.case_id,
            key_author=data.key.author,
            data_origin_label=_origin_label(data),
            facts=[_fact(data, fact) for fact in data.key.facts],
        )

    @router.get("/cases/{case_id}/facts/{fact_id}")
    async def fact(case_id: CaseId, fact_id: FactId, data: Data) -> Fact:
        return _fact(data, _require_fact(data, case_id, fact_id))

    @router.get("/cases/{case_id}/facts/{fact_id}/clauses")
    async def fact_clauses(
        case_id: CaseId,
        fact_id: FactId,
        data: Data,
        variant: Annotated[str | None, QueryParam(pattern=VARIANT_PATTERN)] = None,
        search: Literal["exact", "hnsw"] = "exact",
        ef_search: Annotated[int | None, QueryParam(ge=1, le=10_000)] = None,
        k: Annotated[int, QueryParam(ge=1, le=100)] = 5,
    ) -> FactClauses:
        found = _require_fact(data, case_id, fact_id)
        return _clauses(data, found, variant, search, ef_search, k)

    @router.get("/cases/{case_id}/retrieval")
    async def retrieval(case_id: CaseId, data: Data) -> RetrievalRun:
        _require_case(data, case_id)
        manifest = data.run.manifest
        variants = {index.index_id: index.variant for index in manifest.indexes}
        return RetrievalRun(
            case_id=data.case_id,
            run_id=manifest.run_id,
            created_at=manifest.created_at,
            embedder_id=manifest.embedder.embedder_id,
            query_placement=manifest.embedder.query_placement,
            variants=[index.variant for index in manifest.indexes],
            searches=[
                SearchOption(search=s.search, ef_search=s.ef_search) for s in manifest.searches
            ],
            max_k=_max_k(data),
            agreement=[
                AgreementEntry(
                    index_id=str(entry.index_id),
                    variant=variants.get(entry.index_id, "?"),
                    build_placement=entry.build_placement,
                    check_placement=entry.check_placement,
                    min_cosine=entry.min_cosine,
                    level=entry.level,
                    passed=entry.passed,
                )
                for entry in manifest.agreement
            ],
            freshness=(
                "checked when the API started: the agreement record passed for every index,"
                " the same embedder spec, index ids, key and procedures as now; " + REFRESH_HINT
            ),
            query_source=_query_source(data),
        )

    return router


def _require_case(data: ExplorerData, case_id: str) -> None:
    if case_id != data.case_id:
        raise HTTPException(404, "no such case")


def _require_source(data: ExplorerData, case_id: str, source_id: str) -> Source:
    _require_case(data, case_id)
    found = data.source(source_id)
    if found is None:
        raise HTTPException(404, "no such source in this case")
    return found


def _require_fact(data: ExplorerData, case_id: str, fact_id: str) -> KeyFact:
    _require_case(data, case_id)
    found = data.fact(fact_id)
    if found is None:
        raise HTTPException(404, "no such fact in the key")
    return found


def _origin_label(data: ExplorerData) -> str:
    origin = data.case.data_origin
    return DATA_ORIGIN_LABELS.get(origin, origin)


def _summary(data: ExplorerData) -> CaseSummary:
    head = data.case
    return CaseSummary(
        case_id=head.case_id,
        title=head.title,
        data_origin=head.data_origin,
        data_origin_label=_origin_label(data),
        language=head.language,
        n_sources=len(head.sources),
        n_facts=len(data.key.facts),
        retrieval_run_id=data.run.run_id,
    )


def _source_summary(data: ExplorerData, source: Source) -> SourceSummary:
    return SourceSummary(
        source_id=source.source_id,
        source_kind=source.source_kind,
        doc_type=source.doc_type,
        doc_type_label=source.doc_type_label,
        title_as_written=source.title_as_written,
        media_type=source.media_type,
        rendering=source.rendering,
        n_chars=len(data.text(source)),
    )


def _fact(data: ExplorerData, fact: KeyFact) -> Fact:
    citations = []
    for citation in fact.citations:
        source = data.source(citation.source_id)
        text = data.text(source) if source is not None else ""
        citations.append(
            Citation(
                source_id=citation.source_id,
                char_start=citation.char_start,
                char_end=citation.char_end,
                quote=text[citation.char_start : citation.char_end],
            )
        )
    return Fact(
        fact_id=fact.id,
        kind=fact.kind,
        statement_pl=fact.statement_pl,
        clause_refs=list(fact.clause_refs),
        citations=citations,
    )


def _max_k(data: ExplorerData) -> int:
    return min((len(row.top) for row in data.run.fact_rows.values()), default=0)


def _query_source(data: ExplorerData) -> str:
    fact_set = data.run.manifest.query_sets.get("fact")
    return fact_set.source if fact_set is not None else "not recorded"


def _clauses(
    data: ExplorerData,
    fact: KeyFact,
    variant: str | None,
    search: Literal["exact", "hnsw"],
    ef_search: int | None,
    k: int,
) -> FactClauses:
    manifest = data.run.manifest
    variants = [index.variant for index in manifest.indexes]
    chosen = variant if variant is not None else variants[0]
    if chosen not in variants:
        raise HTTPException(422, f"variant: one of {', '.join(variants)}")
    options = {(s.search, s.ef_search) for s in manifest.searches}
    if (search, ef_search) not in options:
        listed = ", ".join(
            "exact" if ef is None else f"hnsw ef_search={ef}"
            for _, ef in sorted(options, key=lambda option: (option[0], option[1] or 0))
        )
        raise HTTPException(422, f"search: one of {listed}")
    max_k = _max_k(data)
    if k > max_k:
        raise HTTPException(422, f"k: 1 to {max_k}, the depth the run stored")
    gold = set(fact.clause_refs)
    row = data.run.fact_rows.get((fact.id, chosen, search, ef_search))
    hits = []
    gold_rank = None
    if row is not None:
        for rank, hit in enumerate(row.top[:k], start=1):
            clauses = [_clause_text(data, clause_id, gold) for clause_id in hit.clause_ids]
            hits.append(
                RankedHit(
                    rank=rank,
                    doc_code=hit.doc_code,
                    chunk_no=hit.chunk_no,
                    distance=hit.distance,
                    gold=any(clause.gold for clause in clauses),
                    clauses=clauses,
                )
            )
        strict = row.ranks.get("strict")
        gold_rank = GoldRank(
            chunk_rank=strict.chunk_rank if strict else None,
            clause_rank=strict.clause_rank if strict else None,
            depth=row.depth,
        )
    return FactClauses(
        case_id=data.case_id,
        fact_id=fact.id,
        run_id=manifest.run_id,
        variant=chosen,
        search=search,
        ef_search=ef_search,
        k=k,
        searched=row is not None,
        gold_clause_ids=list(fact.clause_refs),
        gold_rank=gold_rank,
        hits=hits,
        query_source=_query_source(data),
    )


def _clause_text(data: ExplorerData, clause_id: str, gold: set[str]) -> ClauseText:
    info = data.clauses[clause_id]  # every hit's clause was checked at load
    return ClauseText(
        clause_id=info.clause_id,
        procedure_code=info.procedure_code,
        procedure_title=info.procedure_title,
        section_heading=info.section_heading,
        text=info.text,
        gold=clause_id in gold,
    )
