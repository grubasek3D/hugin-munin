"""A stored retrieval sheet run re-scored with BM25 and RRF, with no model call (package 1.9).

``python -m hugin retrieval hybrid RUN_ID``. The live way to the hybrid numbers is a new sheet
run with ``--hybrid``, which embeds every query again (an embedder call evicts the chat model
on the shared router). This command reaches the same numbers from what a past run already
recorded: the query vectors are in the call log, verbatim, under the call ids its
``results.jsonl`` names. It calls no model, so it takes no ``--allow-evict``.

1. **Fresh.** The run must be fresh exactly as the explorer requires (``hugin.api.freshness``,
   user decision D110): its agreement record passed, the same embedder spec, the same ready
   indexes in the store, the same key and procedures.
2. **Queries.** Built from the key and the paraphrase file as the sheet builds them; every
   query of the run must exist now, with the gold the run recorded in every view.
3. **Query vectors.** For each query, the one embedding call its rows name, read from the call
   log (the run's day and up to ``CALL_LOG_DAYS_BACK`` days before): the run's embedder id,
   configuration version and adapter, an ``ok`` outcome, the served name of the run's query
   placement, exactly one input equal to the run's query prefix plus the query's text now, and
   a vector that passes the adapter's own checks (``hugin.provider.embeddings
   .recorded_embedding``).
4. **Dense, checked.** The store's exact scan of each index with that vector, as the sheet
   searches (``check_queries`` first, then ``search``). Every replayed ranking must give the
   run's stored row back: the same depth, the same top five chunks with distances within
   ``DISTANCE_TOLERANCE``, the same ranks in every gold view. One difference refuses the whole
   replay, so its dense numbers are the run's.
5. **Hybrid.** BM25 and RRF from each exact ranking, as the live sheet does
   (``hugin.retrieval.hybrid``).

Writes ``<runs dir>/<new run id>/`` with ``hybrid.jsonl``, ``hybrid-summary.json`` and
``hybrid-manifest.json`` (what was replayed and how it was checked); it has no
``manifest.json``, so the explorer refuses to serve it. A query's text is compared in memory
and never written, logged or raised; the query vector reaches the store as the sheet's does,
as a parameter of one ``select``.
"""

import errno
import os
import secrets
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final, Protocol, TextIO
from uuid import UUID

from pydantic import BaseModel, ConfigDict, ValidationError

from hugin.api.freshness import Expected, ReadyIndex, active_spec, freshness_problems
from hugin.api.run import RunManifest, RunReadError, read_manifest, run_dir
from hugin.calllog import CallRecord, JsonlCallLog
from hugin.case.loader import read_manifest as read_case_manifest
from hugin.core.config import Settings
from hugin.eval.key import read_key
from hugin.provider import EmbedderEntry, EmbedResult, embedder_in_use
from hugin.provider.embeddings import recorded_embedding
from hugin.retrieval.fusion import RRF_K
from hugin.retrieval.hybrid import (
    HybridCollector,
    HybridResult,
    build_hybrid_summary,
    hybrid_row,
    lexical_index,
    lexical_record,
    render_hybrid,
    write_hybrid,
)
from hugin.retrieval.index import corpus_sha256
from hugin.retrieval.lexical import LexicalConfig
from hugin.retrieval.metrics import Span
from hugin.retrieval.procedures import Procedure, load_procedures
from hugin.retrieval.queries import (
    GOLD_VIEWS,
    QuerySet,
    SheetQuery,
    check_gold,
    gold_of,
    key_queries,
    paraphrase_queries,
)
from hugin.retrieval.search import check_queries
from hugin.retrieval.sheet import TOP_KEPT, SheetError, SheetIndex, clause_spans, score_ranking
from hugin.retrieval.sheet_report import (
    KEY_SOURCE,
    PARAPHRASE_SOURCE,
    RESULTS_NAME,
    code_version,
    shown_path,
)
from hugin.retrieval.store import ChunkSource, Hit, IndexStore

type Json = dict[str, Any]

DISTANCE_TOLERANCE: Final = 1e-6
CALL_LOG_DAYS_BACK: Final = 2
# As the explorer caps a run's results (hugin.api.run): case 1's are 1.9 MB.
MAX_RESULTS_BYTES: Final = 64 * 1024 * 1024
COMMAND: Final = "python -m hugin retrieval hybrid"
# Problems listed in a refusal; the count is always given.
SHOWN_PROBLEMS: Final = 8


class ReplayError(SheetError):
    """The stored run cannot be re-scored. Names ids, hashes and counts, never a text."""


class ReplayStore(IndexStore, ChunkSource, Protocol):
    """What the replay uses of the store: the index rows, the exact search, the chunks."""


class _StoredHit(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", hide_input_in_errors=True)

    doc_code: str
    chunk_no: int
    distance: float


class _StoredRanks(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", hide_input_in_errors=True)

    chunk_rank: int | None
    clause_rank: int | None
    gold_found_top5: int
    gold_total: int
    distinct_clauses_top5: int


class _StoredRow(BaseModel):
    """The fields of a ``results.jsonl`` row the replay checks against."""

    model_config = ConfigDict(frozen=True, extra="ignore", hide_input_in_errors=True)

    run_id: str
    variant: str
    index_id: UUID
    search: str
    query_set: QuerySet
    query_id: str
    depth: int
    gold: dict[str, list[str]]
    ranks: dict[str, _StoredRanks | None]
    top: list[_StoredHit]
    embed_call_ids: list[str]


@dataclass(frozen=True, slots=True)
class Replay:
    """The re-scored run: the hybrid results and what the replay checked."""

    manifest: RunManifest
    indexes: tuple[SheetIndex, ...]
    queries: tuple[SheetQuery, ...]
    results: tuple[HybridResult, ...]
    rows_verified: int
    max_distance_difference: float
    calls: int
    days: tuple[str, ...]


# --- The command ---------------------------------------------------------------------------


def run_replay(
    store: ReplayStore,
    settings: Settings,
    run_id: str,
    out: TextIO,
    *,
    config: LexicalConfig | None = None,
    rrf_k: int = RRF_K,
    now: datetime | None = None,
) -> int:
    """``python -m hugin retrieval hybrid RUN_ID``: replay, write, print; the exit status."""
    config = config or LexicalConfig()
    try:
        manifest = read_manifest(settings.retrieval_runs_dir, run_id)
    except RunReadError as exc:
        raise ReplayError(str(exc)) from exc
    key = read_key(settings.cases_dir, manifest.case.case_id)
    procedures = load_procedures(settings.procedures_dir)
    spec = active_spec(settings)
    expected = Expected(
        spec=spec,
        ready=tuple(
            ReadyIndex(row.index_id, row.spec.compat_hash, row.spec.corpus_sha256)
            for row in store.list_indexes(embedder_id=spec.embedder_id, state="ready")
        ),
        key_sha256=key.sha256,
        corpus_sha256=corpus_sha256(procedures),
    )
    if problems := freshness_problems(manifest, expected):
        raise ReplayError(_listed(f"run {run_id} is not fresh", problems))
    rows = read_exact_rows(settings.retrieval_runs_dir, run_id)
    queries = key_queries(key)
    if any(row.query_set == "paraphrase" for row in rows):
        queries += paraphrase_queries(settings.retrieval_paraphrases_path)
    entry = embedder_in_use(settings)
    replay = replay_hybrid(
        store,
        manifest,
        rows,
        queries,
        procedures,
        JsonlCallLog(settings.calllog_dir),
        entry,
        config=config,
        rrf_k=rrf_k,
    )
    stamp = now or datetime.now(UTC)
    new_id = f"{stamp:%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"
    case_id = manifest.case.case_id
    summary = build_hybrid_summary(
        replay.results, run_id=new_id, case_id=case_id, config=config, rrf_k=rrf_k
    )
    record = replay_manifest(
        replay,
        run_id=new_id,
        created_at=stamp.isoformat(),
        data_origin=read_case_manifest(settings.cases_dir / case_id).data_origin,
        lexical=lexical_record(config, rrf_k),
    )
    directory = settings.retrieval_runs_dir / new_id
    names = write_hybrid(
        directory, [hybrid_row(new_id, r) for r in replay.results], summary, record
    )
    out.write(render_replay(record))
    out.write(render_hybrid(summary))
    print(f"files: {shown_path(directory)}/ ({', '.join(names)})", file=out)
    return 0


def _listed(head: str, problems: Sequence[str]) -> str:
    shown = "".join(f"\n  - {problem}" for problem in problems[:SHOWN_PROBLEMS])
    more = len(problems) - SHOWN_PROBLEMS
    tail = f"\n  - and {more} more" if more > 0 else ""
    return f"{head} ({len(problems)} problems):{shown}{tail}"


# --- Reading the run -----------------------------------------------------------------------


def read_exact_rows(runs_dir: Path, run_id: str) -> list[_StoredRow]:
    """The exact-scan rows of the run's ``results.jsonl``, validated; the file is read as the
    explorer reads it (no symbolic link, a regular file, capped)."""
    where = f"{run_id}/{RESULTS_NAME}"
    try:
        path = run_dir(runs_dir, run_id) / RESULTS_NAME
    except RunReadError as exc:
        raise ReplayError(str(exc)) from exc
    raw = _read(path, where)
    rows = []
    for number, line in enumerate(raw.split(b"\n"), start=1):
        if not line.strip():
            continue
        try:
            row = _StoredRow.model_validate_json(line)
        except ValidationError as exc:
            raise ReplayError(f"{where} line {number}: not a sheet row") from exc
        if row.run_id != run_id:
            raise ReplayError(f"{where} line {number}: a row of another run")
        if row.search == "exact":
            rows.append(row)
    if not rows:
        raise ReplayError(f"{where}: no exact-scan row")
    return rows


def _read(path: Path, where: str) -> bytes:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as exc:
        reason = "a symbolic link" if exc.errno == errno.ELOOP else exc.strerror
        raise ReplayError(f"{where}: {reason or 'cannot be opened'}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ReplayError(f"{where}: not a regular file")
        parts: list[bytes] = []
        size = 0
        while part := os.read(fd, 1024 * 1024):
            size += len(part)
            if size > MAX_RESULTS_BYTES:
                raise ReplayError(f"{where}: larger than {MAX_RESULTS_BYTES} bytes")
            parts.append(part)
    finally:
        os.close(fd)
    return b"".join(parts)


# --- The replay ----------------------------------------------------------------------------


def replay_hybrid(
    store: ReplayStore,
    manifest: RunManifest,
    rows: Sequence[_StoredRow],
    queries: Sequence[SheetQuery],
    procedures: Sequence[Procedure],
    calllog: JsonlCallLog,
    entry: EmbedderEntry,
    *,
    config: LexicalConfig,
    rrf_k: int = RRF_K,
) -> Replay:
    """Steps 2 to 5 of the module's docstring on a run already found fresh (step 1)."""
    spans = clause_spans(procedures)
    chosen = _run_queries(rows, queries)
    check_gold(chosen, spans)
    by_query = {query.id: query for query in chosen}
    call_of = _call_ids(rows)
    records, days = _records(calllog, manifest, set(call_of.values()))
    vectors = {
        query_id: _query_vector(records[call_id], manifest, entry, by_query[query_id])
        for query_id, call_id in call_of.items()
    }
    stored = {(row.variant, row.query_id): row for row in rows}
    indexes = []
    lexical = {}
    for listed in manifest.indexes:
        index_row = store.get_index(listed.index_id)
        index = SheetIndex(listed.variant, index_row)
        indexes.append(index)
        lexical[str(index_row.index_id)] = lexical_index(
            index, store.read_chunks(index_row), procedures, config
        )
    collector = HybridCollector(lexical, spans, rrf_k=rrf_k)
    problems: list[str] = []
    largest = 0.0
    verified = 0
    for index in indexes:
        depth = index.row.n_chunks or 0
        if depth < 1:
            raise ReplayError(f"index {index.row.index_id} has no chunk count")
        for query in chosen:
            row = stored.get((index.variant, query.id))
            if row is None or row.index_id != index.row.index_id:
                problems.append(f"{query.id}: no exact row of index {index.row.index_id}")
                continue
            result = vectors[query.id]
            check_queries(index.row, result)
            (vector,) = result.vectors
            dense = store.search(
                index.row, vector, compat_hash=result.compat_hash, k=depth, mode="exact"
            )
            found, difference = _differences(row, query, dense, spans)
            largest = max(largest, difference)
            if found:
                problems.extend(f"{query.id} in {index.variant}: {what}" for what in found)
                continue
            verified += 1
            collector(index, query, dense)
    if problems:
        raise ReplayError(
            _listed("the replayed dense rankings do not give the stored run back", problems)
        )
    return Replay(
        manifest=manifest,
        indexes=tuple(indexes),
        queries=tuple(chosen),
        results=tuple(collector.results),
        rows_verified=verified,
        max_distance_difference=largest,
        calls=len(records),
        days=days,
    )


def _run_queries(rows: Sequence[_StoredRow], queries: Sequence[SheetQuery]) -> list[SheetQuery]:
    """The run's queries as they are now, in the run's order; each with the run's gold."""
    now = {query.id: query for query in queries}
    order = list(dict.fromkeys(row.query_id for row in rows))
    missing = [query_id for query_id in order if query_id not in now]
    if missing:
        raise ReplayError(
            _listed("queries of the run are not in the key or paraphrases now", missing)
        )
    chosen = [now[query_id] for query_id in order]
    first = {row.query_id: row for row in reversed(rows)}
    changed = [
        query.id
        for query in chosen
        if first[query.id].query_set != query.query_set
        or any(first[query.id].gold.get(view) != list(gold_of(query, view)) for view in GOLD_VIEWS)
    ]
    if changed:
        raise ReplayError(_listed("the gold or the set of queries changed since the run", changed))
    return chosen


def _call_ids(rows: Sequence[_StoredRow]) -> dict[str, str]:
    """Each query's one embedding call; refuses a query whose rows name other calls."""
    calls: dict[str, str] = {}
    for row in rows:
        if len(row.embed_call_ids) != 1:
            raise ReplayError(
                f"{row.query_id}: {len(row.embed_call_ids)} embedding calls, one expected"
            )
        (call_id,) = row.embed_call_ids
        if calls.setdefault(row.query_id, call_id) != call_id:
            raise ReplayError(f"{row.query_id}: its rows name different embedding calls")
    return calls


def _records(
    calllog: JsonlCallLog, manifest: RunManifest, wanted: set[str]
) -> tuple[dict[str, CallRecord], tuple[str, ...]]:
    """The wanted calls from the run's day file and the days before it."""
    found: dict[str, CallRecord] = {}
    days: list[str] = []
    day = manifest.created_at.astimezone(UTC).date()
    for back in range(CALL_LOG_DAYS_BACK + 1):
        if len(found) == len(wanted):
            break
        current = day - timedelta(days=back)
        days.append(current.isoformat())
        for record in calllog.read(current):
            if record.call_id in wanted:
                found[record.call_id] = record
    if missing := sorted(wanted - found.keys()):
        raise ReplayError(
            _listed(f"embedding calls of the run not in the call log ({', '.join(days)})", missing)
        )
    return found, tuple(days)


def _query_vector(
    record: CallRecord, manifest: RunManifest, entry: EmbedderEntry, query: SheetQuery
) -> EmbedResult:
    """The query's vector from its recorded call, checked (step 3 of the module's text)."""
    run = manifest.embedder
    request, outcome = record.request, record.outcome
    name = f"call {record.call_id} ({query.id})"
    if (request.model_id, request.config_version, request.adapter) != (
        run.embedder_id,
        run.config_version,
        entry.adapter,
    ):
        raise ReplayError(f"{name}: not a call of the run's embedder configuration")
    if outcome is None or outcome.status != "ok" or outcome.body is None:
        raise ReplayError(f"{name}: no successful outcome is recorded")
    recorded = recorded_embedding(
        request.body.raw(),
        outcome.body.raw(),
        dimensions=entry.dimensions,
        normalisation=entry.normalisation,
    )
    if recorded.served_name != run.query_engine.served_name:
        raise ReplayError(f"{name}: answered by another placement than the run's queries")
    if recorded.inputs != (run.query_prefix + query.text,):
        raise ReplayError(f"{name}: the text embedded is not the query's text now")
    return EmbedResult(
        vectors=recorded.vectors,
        kind="query",
        prefix=run.query_prefix,
        embedder_id=run.embedder_id,
        compat_hash=run.compat_hash,
        config_version=run.config_version,
        placement=run.query_placement,
        latency_ms=outcome.latency_ms,
        prompt_tokens=recorded.prompt_tokens,
        call_ids=(record.call_id,),
    )


def _differences(
    row: _StoredRow, query: SheetQuery, dense: Sequence[Hit], spans: Mapping[str, Span]
) -> tuple[list[str], float]:
    """What differs between a replayed exact ranking and the stored row, and the largest
    difference of a top-five distance."""
    found = []
    if row.depth != len(dense):
        found.append(f"depth {len(dense)}, stored {row.depth}")
    top = dense[:TOP_KEPT]
    if [(h.doc_code, h.chunk_no) for h in top] != [(t.doc_code, t.chunk_no) for t in row.top]:
        found.append("another top five")
        return found, 0.0
    largest = max(
        (abs(h.distance - t.distance) for h, t in zip(top, row.top, strict=True)), default=0.0
    )
    if largest > DISTANCE_TOLERANCE:
        found.append(f"a top-five distance differs by {largest:.1e}")
    scores = score_ranking(query, dense, spans)
    for view in GOLD_VIEWS:
        stored = row.ranks.get(view)
        score = scores.get(view)
        now = (
            None
            if score is None
            else (
                score.chunk_rank,
                score.clause_rank,
                score.gold_found,
                score.gold_total,
                score.distinct_clauses,
            )
        )
        then = (
            None
            if stored is None
            else (
                stored.chunk_rank,
                stored.clause_rank,
                stored.gold_found_top5,
                stored.gold_total,
                stored.distinct_clauses_top5,
            )
        )
        if now != then:
            found.append(f"other ranks in the {view} view")
    return found, largest


# --- Record and print ----------------------------------------------------------------------


def replay_manifest(
    replay: Replay, *, run_id: str, created_at: str, data_origin: str, lexical: Json
) -> Json:
    """``hybrid-manifest.json``: what was replayed, from what, and how it was checked."""
    run = replay.manifest
    counts: dict[str, int] = {}
    for query in replay.queries:
        counts[query.query_set] = counts.get(query.query_set, 0) + 1
    return {
        "run_id": run_id,
        "created_at": created_at,
        "command": COMMAND,
        "replay_of": run.run_id,
        "what": (
            "BM25 and RRF on a stored sheet run, with no model call: the dense rankings are the"
            " store's exact scan of the query vectors the run recorded in the call log, each"
            " checked to give the run's stored row back"
        ),
        "fresh": (
            "as the explorer requires (hugin.api.freshness): agreement passed, the same"
            " embedder spec, the same ready indexes, the same key and procedures"
        ),
        "case": {
            "case_id": run.case.case_id,
            "data_origin": data_origin,
            "key": {"path": run.case.key.path, "sha256": run.case.key.sha256},
        },
        "query_sets": counts,
        "corpus": {"path": run.corpus.path, "sha256": run.corpus.sha256},
        "embedder": {
            "embedder_id": run.embedder.embedder_id,
            "compat_hash": run.embedder.compat_hash,
            "config_version": run.embedder.config_version,
            "query_placement": run.embedder.query_placement,
            "query_served_name": run.embedder.query_engine.served_name,
            "query_prefix": run.embedder.query_prefix,
        },
        "indexes": [
            {
                "variant": index.variant,
                "index_id": str(index.row.index_id),
                "n_chunks": index.row.n_chunks,
            }
            for index in replay.indexes
        ],
        "query_vectors": {
            "source": "call log",
            "calls": replay.calls,
            "days": list(replay.days),
        },
        "verified": {
            "exact_rows": replay.rows_verified,
            "checked": "depth, top five chunks and distances, ranks in every gold view",
            "max_distance_difference": replay.max_distance_difference,
            "tolerance": DISTANCE_TOLERANCE,
        },
        "lexical": dict(lexical),
        "code": code_version(),
    }


def render_replay(record: Json) -> str:
    """The head of the printed replay, from its manifest."""
    case, verified = record["case"], record["verified"]
    vectors, sets = record["query_vectors"], record["query_sets"]
    origin = case["data_origin"]
    invented = " (an invented case, not a hospital's)" if origin == "synthetic" else ""
    key_sets = [f"{sets[name]} {name}s" for name in ("fact", "deviation") if name in sets]
    lines = [
        f"# Hybrid re-score of retrieval run {record['replay_of']}: {case['case_id']},"
        f" run {record['run_id']}",
        "",
        f"- No model call. Dense rankings: the store's exact scan of the query vectors run"
        f" {record['replay_of']} recorded in the call log ({vectors['calls']} calls, day files"
        f" {', '.join(vectors['days'])}); {verified['exact_rows']} exact rows give the run's"
        " stored rows back (depth, top five, ranks in every gold view; largest distance"
        f" difference {verified['max_distance_difference']:.1e}).",
        f"- The run is fresh {record['fresh']}.",
        f"- Case: {case['case_id']}, data origin **{origin}**{invented}.",
    ]
    if key_sets:
        lines.append(f"- Queries from the key ({', '.join(key_sets)}): {KEY_SOURCE}.")
    if "paraphrase" in sets:
        lines.append(f"- Paraphrase queries ({sets['paraphrase']}): {PARAPHRASE_SOURCE}.")
    return "\n".join([*lines, "", ""])
