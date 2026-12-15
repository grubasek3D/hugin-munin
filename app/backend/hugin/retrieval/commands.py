"""``python -m hugin retrieval build|check|retire|list``: the retrieval indexes from the command
line (design note ``tech/retrieval-v1.md`` sections 4.6, 5.4 and 9 step 6); and ``python -m hugin
retrieval-sheet CASE_ID``, the retrieval sheet (section 7, ``hugin.retrieval.sheet``).

- ``build [--variant NAME]... [--rebuild]``: build the four chunker variants (or the named
  ones) of the active embedder on the build placement; a variant whose ready index has the
  same spec is left as it is unless ``--rebuild``; older ready indexes of a built variant are
  retired (``hugin.retrieval.index``).
- ``check``: the agreement check of section 4.6 on the query placement, for every ready index
  of the active embedder; exit 1 when one is refused (``hugin.retrieval.canary_check``).
- ``retire --index ID``: retire one index (kept, ignored by the search). ``retire --stale
  [--older-than MINUTES]``: delete the ``building`` indexes older than that (crashed builds;
  60 minutes by default, so a build under way is left alone). ``retire --delete ID``: delete
  a retired or building index with its chunks, vectors and canaries.
- ``list [--all]``: the ready (or all) indexes of the active embedder, their spec, counts and
  sizes.
- ``hybrid RUN_ID``: a stored sheet run re-scored with BM25 and RRF beside dense, with no model
  call: the query vectors from the call log, the dense ranks from the store's exact scan, each
  checked against the run's rows (``hugin.retrieval.hybrid_replay``, package 1.9).

- ``retrieval-sheet CASE_ID [--variant NAME]... [--set fact|deviation|paraphrase]...
  [--ef-search N]... [--hybrid]``: the agreement check, then the queries of the case's key and
  the paraphrase set embedded on the query placement, each searched in the ready index of each
  variant (exact scan and HNSW), scored and written to ``var/retrieval/<run_id>/``
  (``hugin.retrieval.sheet_report``); the sheet is printed as markdown. ``--hybrid`` adds BM25
  and RRF fusion beside the dense exact scan (``hugin.retrieval.hybrid``).

``build``, ``check`` and ``retrieval-sheet`` call the embedder, so they take ``--allow-evict``
(checked by ``hugin.__main__`` before anything is read); ``retire``, ``list`` and ``hybrid``
call no model. The
store connects as ``hugin_app`` (``HUGIN_DATABASE_URL``). This module loads ``psycopg``
through the store, so ``hugin.__main__`` imports it only when a ``retrieval`` command runs.
Output names ids, counts, hashes and timings; never a query or a chunk's text.
"""

import argparse
import asyncio
import functools
import re
import secrets
import uuid
from collections.abc import Callable, Sequence
from contextlib import aclosing, closing
from datetime import UTC, datetime, timedelta
from typing import Final, TextIO

from hugin.api.run import RUN_ID_PATTERN
from hugin.calllog import CallLogError
from hugin.case.loader import CaseLoadError, read_manifest
from hugin.core.config import Settings
from hugin.core.secrets import SecretFileExposedError
from hugin.eval.key import KeyReadError, key_path, read_key
from hugin.provider import (
    EgressBlocked,
    EmbeddingError,
    RegistryError,
    embedder_in_use,
    open_embedder,
)
from hugin.retrieval.canaries import CanaryError, load_canaries
from hugin.retrieval.canary_check import ORDER_TOP, AgreementReport, check_agreement
from hugin.retrieval.chunks import ChunkError
from hugin.retrieval.fusion import RRF_K
from hugin.retrieval.hybrid import (
    HybridCollector,
    build_hybrid_summary,
    hybrid_row,
    lexical_index,
    lexical_record,
    render_hybrid,
    write_hybrid,
)
from hugin.retrieval.hybrid_replay import run_replay
from hugin.retrieval.index import (
    VARIANTS,
    BuildOutcome,
    build_variant,
    chunk_corpus,
    corpus_sha256,
    index_spec,
    variant_named,
    variant_of,
)
from hugin.retrieval.lexical import LexicalConfig, LexicalError
from hugin.retrieval.procedures import ProcedureError, load_procedures
from hugin.retrieval.queries import QUERY_SETS, QueryError, key_queries, paraphrase_queries
from hugin.retrieval.sheet import (
    DEFAULT_EF_SEARCH,
    SheetError,
    SheetIndex,
    SheetRun,
    clause_spans,
    run_sheet,
)
from hugin.retrieval.sheet_report import (
    MANIFEST_NAME,
    RESULTS_NAME,
    SUMMARY_NAME,
    CaseInfo,
    build_manifest,
    build_summary,
    render,
    result_row,
    shown_path,
    write_run,
)
from hugin.retrieval.store import (
    DatabaseConfigError,
    DatabaseError,
    IndexRow,
    RetrievalStore,
    RetrievalStoreError,
    connect,
)
from hugin.retrieval.tokens import RouterTokenCounter

EXIT_FAILED: Final = 1
EXIT_CONFIG: Final = 2
# Commands that call the embedder (they need --allow-evict).
EVICTING: Final = frozenset({"build", "check"})
STALE_MINUTES: Final = 60


def add_parsers(
    parser: argparse.ArgumentParser, add_allow_evict: Callable[[argparse.ArgumentParser], None]
) -> None:
    """The ``retrieval`` sub-commands on ``parser``; ``add_allow_evict`` adds the flag to the
    two that call the embedder (``EVICTING``)."""
    commands = parser.add_subparsers(dest="retrieval_command", required=True)
    build = commands.add_parser("build", help="build the indexes of the chunker variants")
    build.add_argument(
        "--variant",
        action="append",
        choices=[variant.name for variant in VARIANTS],
        help="one variant (repeatable; default: all four)",
    )
    build.add_argument(
        "--rebuild",
        action="store_true",
        help="build even when a ready index has the same spec",
    )
    add_allow_evict(build)
    check = commands.add_parser("check", help="CPU/GPU agreement on the canaries (section 4.6)")
    add_allow_evict(check)
    retire = commands.add_parser("retire", help="retire an index, or delete one")
    which = retire.add_mutually_exclusive_group(required=True)
    which.add_argument("--index", type=uuid.UUID, help="retire this index (it is kept)")
    which.add_argument("--delete", type=uuid.UUID, help="delete this retired or building index")
    which.add_argument(
        "--stale", action="store_true", help="delete building indexes (crashed builds)"
    )
    retire.add_argument(
        "--older-than",
        type=int,
        default=STALE_MINUTES,
        metavar="MINUTES",
        help=f"with --stale: only those started this long ago (default {STALE_MINUTES})",
    )
    listing = commands.add_parser("list", help="the indexes of the active embedder")
    listing.add_argument("--all", action="store_true", help="every state, not only ready")
    hybrid = commands.add_parser(
        "hybrid",
        help="re-score a stored sheet run with BM25 and RRF beside dense (no model call)",
    )
    hybrid.add_argument("run_id", type=_run_id, metavar="RUN_ID", help="a retrieval sheet run")


def run(args: argparse.Namespace, settings: Settings, out: TextIO, err: TextIO) -> int:
    """Run the ``retrieval`` sub-command of ``args``; its exit status."""
    return _guarded(_COMMANDS[args.retrieval_command], args, settings, out, err)


def run_sheet_command(
    args: argparse.Namespace, settings: Settings, out: TextIO, err: TextIO
) -> int:
    """Run ``retrieval-sheet``; its exit status."""
    return _guarded(_sheet, args, settings, out, err)


def _guarded(
    command: "_Command", args: argparse.Namespace, settings: Settings, out: TextIO, err: TextIO
) -> int:
    """``command`` on the store, its errors as messages on ``err`` and an exit status."""
    try:
        with closing(connect(settings)) as conn:
            return command(RetrievalStore(conn), settings, args, out)
    except (DatabaseConfigError, RegistryError, SecretFileExposedError) as exc:
        print(f"error: {exc}", file=err)
        return EXIT_CONFIG
    except (CanaryError, ProcedureError, KeyReadError, QueryError, CaseLoadError) as exc:
        print(f"error: {exc}", file=err)
        return EXIT_CONFIG
    except (
        EmbeddingError,
        EgressBlocked,
        CallLogError,
        ChunkError,
        RetrievalStoreError,
        LexicalError,
    ) as exc:
        print(f"error: {exc}", file=err)
        return EXIT_FAILED
    except DatabaseError as exc:
        # The class and the SQL state only: the server's message may quote a value.
        state = exc.sqlstate or "no SQL state"
        print(f"error: database: {type(exc).__name__} ({state})", file=err)
        return EXIT_FAILED


# --- build -------------------------------------------------------------------------------------


def _build(store: RetrievalStore, settings: Settings, args: argparse.Namespace, out: TextIO) -> int:
    names: Sequence[str] | None = args.variant
    rebuild: bool = args.rebuild
    variants = [variant_named(name) for name in names] if names else list(VARIANTS)
    entry = embedder_in_use(settings)
    procedures = load_procedures(settings.procedures_dir)
    canaries = load_canaries(settings.retrieval_canaries_path)
    corpus = corpus_sha256(procedures)
    placement = settings.embed_build_placement
    # Counted on the placement that embeds, so the router does not switch models between.
    counter = RouterTokenCounter(lambda: open_embedder(settings, placement=placement))

    async def build_all() -> list[BuildOutcome]:
        outcomes = []
        async with aclosing(open_embedder(settings, placement=placement)) as embedder:
            engine = await embedder.engine()
            print(f"engine      {_engine(engine)}", file=out)
            print(f"corpus      {len(procedures)} files, sha256 {corpus[:12]}", file=out)
            for variant in variants:
                spec = index_spec(entry, embedder, variant, corpus, engine)
                chunks = functools.partial(
                    chunk_corpus,
                    procedures,
                    variant,
                    counter,
                    max_input_tokens=embedder.max_input_tokens,
                )
                outcome = await build_variant(
                    store, embedder, spec, chunks, canaries, rebuild=rebuild
                )
                _print_outcome(outcome, out)
                outcomes.append(outcome)
        return outcomes

    asyncio.run(build_all())
    print(f"count calls {len(counter.call_ids)}", file=out)
    return 0


def _engine(engine: dict[str, object]) -> str:
    args = engine.get("args")
    shown = " ".join(
        f"{name}" if value is True else f"{name} {value}"
        for name, value in (args.items() if isinstance(args, dict) else ())
    )
    return f"{engine.get('build')} {engine.get('served_name')} {shown}".rstrip()


def _print_outcome(outcome: BuildOutcome, out: TextIO) -> None:
    index = outcome.index
    if outcome.built:
        what = f"built in {index.built_ms} ms (chunking and counting {outcome.count_ms} ms)"
    else:
        what = "up to date (a ready index has the same spec)"
    print(f"{outcome.variant.name:<21} {index.index_id} {index.n_chunks} chunks, {what}", file=out)
    for retired in outcome.retired:
        print(f"{'':<21} retired {retired}", file=out)


# --- check -------------------------------------------------------------------------------------


def _check(
    store: RetrievalStore, settings: Settings, _args: argparse.Namespace, out: TextIO
) -> int:
    canaries = load_canaries(settings.retrieval_canaries_path)
    placement = settings.embed_query_placement

    async def check() -> list[AgreementReport]:
        async with aclosing(open_embedder(settings, placement=placement)) as embedder:
            return await check_agreement(store, embedder, canaries)

    reports = asyncio.run(check())
    for report in reports:
        _print_report(report, out)
    failed = [report for report in reports if not report.passed]
    level = reports[0].level
    print(
        f"agreement   {len(reports) - len(failed)} of {len(reports)} indexes at or above"
        f" {level} (lowest {min(report.min_cosine for report in reports):.6f})",
        file=out,
    )
    return EXIT_FAILED if failed else 0


def _print_report(report: AgreementReport, out: TextIO) -> None:
    index = report.index
    name = _variant_name(index)
    verdict = "pass" if report.passed else "REFUSED"
    where = f"{index.spec.placement} build, {report.placement} check"
    print(
        f"{name:<21} {index.index_id} {where}: min cosine {report.min_cosine:.6f}"
        f" ({verdict} at {report.level}), nearest {ORDER_TOP} in the same order for"
        f" {report.same_order} of {len(report.orders)} queries",
        file=out,
    )
    cosines = " ".join(f"{c.no}:{c.cosine:.6f}" for c in report.cosines)
    print(f"{'':<21} cosines {cosines}", file=out)
    for order in report.orders:
        if not order.same:
            print(
                f"{'':<21} canary {order.no}: built {_keys(order.built)},"
                f" checked {_keys(order.checked)}",
                file=out,
            )


def _keys(keys: Sequence[tuple[str, int]]) -> str:
    return " ".join(f"{doc_code}/{chunk_no}" for doc_code, chunk_no in keys)


# --- retire ------------------------------------------------------------------------------------


def _retire(
    store: RetrievalStore, _settings: Settings, args: argparse.Namespace, out: TextIO
) -> int:
    if args.index is not None:
        row = store.retire(args.index)
        print(f"retired     {row.index_id} ({_variant_name(row)})", file=out)
        return 0
    if args.delete is not None:
        n_chunks = store.delete(args.delete)
        print(f"deleted     {args.delete} with {n_chunks} chunks", file=out)
        return 0
    if args.older_than < 0:
        raise RetrievalStoreError("--older-than must be 0 or more minutes")
    cutoff = datetime.now(UTC) - timedelta(minutes=args.older_than)
    stale = [row for row in store.list_indexes(state="building") if row.created_at <= cutoff]
    for row in stale:
        n_chunks = store.delete(row.index_id)
        print(
            f"deleted     {row.index_id} (building since {row.created_at:%Y-%m-%d %H:%M}, "
            f"{n_chunks} chunks)",
            file=out,
        )
    print(
        f"stale       {len(stale)} building indexes older than {args.older_than} min deleted",
        file=out,
    )
    return 0


# --- list --------------------------------------------------------------------------------------


def _list(store: RetrievalStore, settings: Settings, args: argparse.Namespace, out: TextIO) -> int:
    embedder_id = embedder_in_use(settings).id
    rows = store.list_indexes(embedder_id=embedder_id, state=None if args.all else "ready")
    for row in rows:
        sizes = store.sizes(row)
        kib = (sizes.chunks + sizes.vectors + sizes.canaries) / 1024
        engine = row.spec.engine
        print(
            f"{_variant_name(row):<21} {row.index_id} {row.state:<8} {row.spec.placement}"
            f" {row.n_chunks or 0:>4} chunks {row.built_ms or 0:>6} ms {kib:8.1f} KiB"
            f" compat {row.spec.compat_hash[:12]} corpus {row.spec.corpus_sha256[:12]}"
            f" engine {engine.get('build')} {row.created_at:%Y-%m-%d %H:%M}",
            file=out,
        )
    sizes_on_disk = store.relation_sizes(embedder_id)
    shown = ", ".join(
        f"{name} {'?' if size is None else f'{size / 1024:.0f} KiB'}"
        for name, size in sizes_on_disk.items()
    )
    print(f"{len(rows)} indexes; on disk (all indexes): {shown}", file=out)
    return 0


def _variant_name(row: IndexRow) -> str:
    variant = variant_of(row.spec)
    return variant.name if variant is not None else f"{row.spec.chunker}?"


# --- retrieval-sheet ---------------------------------------------------------------------------


def add_sheet_parser(
    commands: "argparse._SubParsersAction[argparse.ArgumentParser]",
    add_allow_evict: Callable[[argparse.ArgumentParser], None],
) -> None:
    """``retrieval-sheet CASE_ID`` on the top-level ``commands``; it calls the embedder, so
    it takes ``--allow-evict``."""
    sheet = commands.add_parser(
        "retrieval-sheet",
        help="recall@k and MRR of the retrieval indexes on a case's key and the paraphrases",
    )
    sheet.add_argument("case_id", metavar="CASE_ID", help="a case under HUGIN_CASES_DIR")
    sheet.add_argument(
        "--variant",
        action="append",
        choices=[variant.name for variant in VARIANTS],
        help="one chunker variant (repeatable; default: all four)",
    )
    sheet.add_argument(
        "--set",
        dest="query_sets",
        action="append",
        choices=QUERY_SETS,
        help="one query set (repeatable; default: all three)",
    )
    sheet.add_argument(
        "--ef-search",
        type=int,
        action="append",
        metavar="N",
        help=f"HNSW ef_search (repeatable; default {DEFAULT_EF_SEARCH[0]})",
    )
    sheet.add_argument(
        "--hybrid",
        action="store_true",
        help="also rank by BM25 and by RRF fusion of dense and BM25 (package 1.9)",
    )
    add_allow_evict(sheet)


def _run_id(value: str) -> str:
    if not re.fullmatch(RUN_ID_PATTERN, value):
        raise argparse.ArgumentTypeError("not a run id (<UTC time>-<6 hex digits>)")
    return value


def _hybrid(
    store: RetrievalStore, settings: Settings, args: argparse.Namespace, out: TextIO
) -> int:
    return run_replay(store, settings, args.run_id, out)


def _sheet(store: RetrievalStore, settings: Settings, args: argparse.Namespace, out: TextIO) -> int:
    case_id: str = args.case_id
    sets: Sequence[str] = args.query_sets or QUERY_SETS
    key = read_key(settings.cases_dir, case_id)
    case = read_manifest(settings.cases_dir / case_id)
    queries = [query for query in key_queries(key) if query.query_set in sets]
    paraphrases = settings.retrieval_paraphrases_path if "paraphrase" in sets else None
    if paraphrases is not None:
        queries += paraphrase_queries(paraphrases)
    procedures = load_procedures(settings.procedures_dir)
    canaries = load_canaries(settings.retrieval_canaries_path)
    indexes = _sheet_indexes(store, embedder_in_use(settings).id, args.variant)
    ef_searches: Sequence[int] = args.ef_search or DEFAULT_EF_SEARCH
    hybrid: HybridCollector | None = None
    lexical = LexicalConfig()
    if getattr(args, "hybrid", False):
        # Before any model call: the chunks are read and checked against their hashes first.
        hybrid = HybridCollector(
            {
                str(index.row.index_id): lexical_index(
                    index, store.read_chunks(index.row), procedures, lexical
                )
                for index in indexes
            },
            clause_spans(procedures),
            rrf_k=RRF_K,
        )

    async def sheet() -> SheetRun:
        placement = settings.embed_query_placement
        async with aclosing(open_embedder(settings, placement=placement)) as embedder:
            return await run_sheet(
                store,
                embedder,
                indexes,
                queries,
                procedures,
                canaries,
                ef_searches=ef_searches,
                on_exact=hybrid,
            )

    run = asyncio.run(sheet())
    now = datetime.now(UTC)
    run_id = f"{now:%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"
    rows = [result_row(run_id, result) for result in run.results]
    summary = build_summary(run, run_id, case_id)
    manifest = build_manifest(
        run,
        run_id=run_id,
        created_at=now.isoformat(),
        case=CaseInfo(
            case_id=case_id,
            data_origin=case.data_origin,
            key_path=key_path(settings.cases_dir, case_id),
            key_sha256=key.sha256,
            key_format=key.key_format,
            key_author=key.author,
        ),
        paraphrase_path=paraphrases,
        procedures_dir=settings.procedures_dir,
        index_sizes={str(index.row.index_id): store.sizes(index.row) for index in indexes},
    )
    if hybrid is not None:
        manifest["lexical"] = lexical_record(lexical, hybrid.rrf_k)
    directory = settings.retrieval_runs_dir / run_id
    write_run(directory, rows, summary, manifest)
    out.write(render(manifest, summary, rows))
    names = [RESULTS_NAME, SUMMARY_NAME, MANIFEST_NAME]
    if hybrid is not None:
        hybrid_summary = build_hybrid_summary(
            hybrid.results, run_id=run_id, case_id=case_id, config=lexical, rrf_k=hybrid.rrf_k
        )
        hybrid_rows = [hybrid_row(run_id, result) for result in hybrid.results]
        names += write_hybrid(directory, hybrid_rows, hybrid_summary)
        out.write(render_hybrid(hybrid_summary))
    print(f"files: {shown_path(directory)}/ ({', '.join(names)})", file=out)
    return 0


def _sheet_indexes(
    store: RetrievalStore, embedder_id: str, names: Sequence[str] | None
) -> list[SheetIndex]:
    """The ready index of each variant asked for (all four by default), in variant order;
    refuses a variant with none or with two."""
    found: dict[str, list[IndexRow]] = {}
    for row in store.list_indexes(embedder_id=embedder_id, state="ready"):
        variant = variant_of(row.spec)
        if variant is not None:
            found.setdefault(variant.name, []).append(row)
    chosen = []
    for variant in VARIANTS:
        if names and variant.name not in names:
            continue
        rows = found.get(variant.name, [])
        if len(rows) != 1:
            raise SheetError(
                f"variant {variant.name}: {len(rows)} ready indexes of {embedder_id!r}, the sheet"
                " needs one (python -m hugin retrieval build)"
            )
        chosen.append(SheetIndex(variant.name, rows[0]))
    return chosen


type _Command = Callable[[RetrievalStore, Settings, argparse.Namespace, TextIO], int]
_COMMANDS: Final[dict[str, _Command]] = {
    "build": _build,
    "check": _check,
    "retire": _retire,
    "list": _list,
    "hybrid": _hybrid,
}
