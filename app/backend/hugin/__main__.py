"""Command line: ``python -m hugin ping [--model ID]``, ``python -m hugin graph-ping``,
``python -m hugin embed-ping [--placement cpu|gpu] --allow-evict``, ``python -m hugin
retrieval build|check|retire|list`` (``hugin.retrieval.commands``; ``build`` and ``check``
take ``--allow-evict``), ``python -m hugin retrieval-sheet CASE_ID --allow-evict`` (the
retrieval sheet, also in ``hugin.retrieval.commands``), ``python -m hugin ingest CASE_DIR
[--model ID]`` (a case in, a case model stored, ``hugin.ingest.run``), ``python -m hugin
check-citations CASE_DIR [--run RUN_ID]`` (the citation checker on a stored case and the record
of the run that stored it, ``hugin.cite``), ``python -m hugin case-delete CASE_ID [--yes]``
(the explicit delete of a stored case; without ``--yes`` it only counts what it would delete)
and ``python -m hugin api --run RUN_ID [--uds PATH]`` (the case explorer's read-only API over a
stored retrieval run, ``hugin.api.serve``). ``python -m hugin score-sheet CASE_ID [--run
RUN_ID] [--split holdout]``: what a stored case model found of its answer key
(``hugin.eval.score_sheet``, plan 1.8). ``python -m hugin candidates CASE_ID --checks-only
[--dry-run] [--replace] [--split holdout] [--unattended]``: the code checks of package 1.7,
stage 1, over a stored case, their candidates appended to it as proposals
(``hugin.deviations.command``; no model call).

Exit codes, for every command: 0 done, 1 failed, 2 a configuration or usage error; and for
``candidates`` only, 3: its candidates are stored but its run record could not be written.

A command that calls an embedder takes ``--allow-evict`` (``add_allow_evict``,
``eviction_refused``): the model router holds one model at a time, so the first embedding
call unloads the chat model, for this process and for anyone else using the router
(decision 2026-10-27, retrieval point 14). Without the flag the command refuses before it
reads any configuration. The index build and the retrieval sheet use the same two helpers.
"""

import argparse
import asyncio
import json
import logging
import math
import re
import sys
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, aclosing, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

from pydantic import ValidationError

from hugin.calllog import CallLogError
from hugin.case.values import ID_PATTERN
from hugin.core.config import Settings
from hugin.core.egress import NetworkNotIsolatedError
from hugin.core.secrets import EnvSecrets, SecretFileExposedError
from hugin.core.startup import startup
from hugin.graph import (
    CaseStore,
    GraphCheckError,
    GraphConfigError,
    GraphSettings,
    smoke_check,
)
from hugin.graph.smoke import open_driver
from hugin.provider import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    EgressBlocked,
    EmbedderRegistry,
    EmbeddingError,
    EmbeddingProvider,
    EmbedResult,
    LLMError,
    ModelProvider,
    Placement,
    Registry,
    RegistryError,
    TokenCount,
    compat_hash,
    config_version,
    open_embedder,
    open_provider,
    resolve_embedder_id,
    resolve_model_id,
)

if TYPE_CHECKING:  # the case and ingest stacks are imported by the commands that use them
    from hugin.case import CaseInput, CaseModel
    from hugin.ingest.record import RunRecord

# Every Polish diacritic, lower and upper case: a mangled encoding shows at once.
PING_TEXT = "Zażółć gęślą jaźń. ZAŻÓŁĆ GĘŚLĄ JAŹŃ."
PING_PROMPT = f"Przepisz dokładnie poniższy tekst, bez żadnych zmian i dodatków:\n{PING_TEXT}"

EXIT_FAILED = 1
EXIT_CONFIG = 2

EVICTION_NOTICE = (
    "{command} calls the embedder on the model router, which holds one model at a time: "
    "it unloads the chat model, also for anyone else using the router, and the next chat "
    "call loads it back (about 6 s). Pass --allow-evict to go ahead."
)


def add_allow_evict(parser: argparse.ArgumentParser) -> None:
    """The flag every command that calls an embedder takes."""
    parser.add_argument(
        "--allow-evict",
        action="store_true",
        help="accept that the model router unloads the chat model to load the embedder",
    )


def eviction_refused(command: str, allowed: bool, err: TextIO) -> bool:
    """True, with the reason on ``err``, when ``command`` would call an embedder and the
    caller did not pass ``--allow-evict``. Checked before anything is read or called."""
    if allowed:
        return False
    print(f"refused: {EVICTION_NOTICE.format(command=command)}", file=err)
    return True


async def ping(provider: ModelProvider) -> ChatResponse:
    """One fixed call through the contract."""
    message = ChatMessage(role="user", content=PING_PROMPT)
    return await provider.complete(ChatRequest(messages=(message,)))


def print_ping(response: ChatResponse, calllog_dir: Path, out: TextIO) -> None:
    diacritics = "intact" if PING_TEXT in response.text else "CHANGED"
    tokens = f"{_count(response.prompt_tokens)} in, {_count(response.completion_tokens)} out"
    print(f"model       {response.model_id} (config {response.config_version[:12]})", file=out)
    print(f"answer      {response.text}", file=out)
    print(f"diacritics  {diacritics}", file=out)
    print(f"call id     {response.call_id}", file=out)
    print(f"call log    {calllog_dir}", file=out)
    print(f"latency     {response.latency_ms} ms, tokens {tokens}", file=out)


def _count(tokens: int | None) -> str:
    return "?" if tokens is None else str(tokens)


async def _ping(settings: Settings, model_id: str | None) -> int:
    try:
        provider = open_provider(settings, model_id)
    except (RegistryError, SecretFileExposedError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    except EgressBlocked as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_FAILED
    async with aclosing(provider):
        try:
            response = await ping(provider)
        except (LLMError, EgressBlocked, CallLogError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_FAILED
    print_ping(response, settings.calllog_dir, sys.stdout)
    return 0


async def embed_ping(provider: EmbeddingProvider) -> tuple[EmbedResult, TokenCount]:
    """One fixed embedding and one count with the embedder's tokenizer, through the contract.
    The text is the fixed Polish pangram, a passage: no case text."""
    result = await provider.embed([PING_TEXT], "passage")
    count = await provider.count_tokens(PING_TEXT)
    return result, count


def print_embed_ping(
    result: EmbedResult, count: TokenCount, calllog_dir: Path, out: TextIO
) -> None:
    norm = math.sqrt(math.fsum(value * value for value in result.vectors[0]))
    where = f"{result.embedder_id} ({result.placement}, config {result.config_version[:12]})"
    print(f"embedder    {where}", file=out)
    print(f"compat      {result.compat_hash[:12]}", file=out)
    print(f"vector      {result.dimensions} dimensions, L2 norm {norm:.6f}", file=out)
    print(f"tokens      {count.tokens} (the embedder's tokenizer, no special tokens)", file=out)
    print(f"call ids    embed {result.call_id}, count {count.call_id}", file=out)
    print(f"call log    {calllog_dir}", file=out)
    tokens = f"{_count(result.prompt_tokens)} prompt tokens"
    print(f"latency     {result.latency_ms} ms, {tokens}", file=out)


async def _embed_ping(settings: Settings, placement: Placement | None) -> int:
    try:
        provider = open_embedder(settings, placement=placement or settings.embed_query_placement)
    except (RegistryError, SecretFileExposedError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    except EgressBlocked as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_FAILED
    async with aclosing(provider):
        try:
            result, count = await embed_ping(provider)
        except (EmbeddingError, EgressBlocked, CallLogError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_FAILED
    print_embed_ping(result, count, settings.calllog_dir, sys.stdout)
    return 0


def _models(settings: Settings, as_json: bool) -> int:
    """``models``: the chat model and the embedder the app would use, each from its registry,
    and where each id came from (a role of the registry or an override). Reads configuration
    only: no model is called."""
    try:
        registry = Registry.load(settings.registry_path)
        model_id, source = resolve_model_id(settings, registry)
        entry = registry.entry(model_id)
        embedders = EmbedderRegistry.load(settings.embedder_registry_path)
        embedder_id, embedder_source = resolve_embedder_id(settings, embedders)
        embedder = embedders.entry(embedder_id)
    except RegistryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    version = config_version(entry)[:12]
    placements = {
        name: embedder.placements[name].served_name for name in sorted(embedder.placements)
    }
    # The compatibility hash is what a stored index must match; the config version is what the
    # call log records for the embedder's calls.
    compat = compat_hash(embedder)[:12]
    embedder_version = config_version(embedder)[:12]
    if as_json:
        report = {
            "registry": str(registry.path),
            "chat": {
                "id": entry.id,
                "served_name": entry.served_name,
                "config_version": version,
                "source": source,
            },
            "embedder": {
                "registry": str(embedders.path),
                "id": embedder.id,
                "placements": placements,
                "compat_hash": compat,
                "config_version": embedder_version,
                "source": embedder_source,
            },
        }
        print(json.dumps(report))
        return 0
    where = ", ".join(f"{name} {served}" for name, served in placements.items())
    print(f"registry    {registry.path}")
    print(f"chat        {entry.id} (served {entry.served_name}, config {version}, from {source})")
    print(f"embedders   {embedders.path}")
    print(
        f"embedder    {embedder.id} ({where}, compat {compat}, config {embedder_version},"
        f" from {embedder_source})"
    )
    return 0


def _graph_ping() -> int:
    """Log in to the graph store through the app's startup (jail check, egress guard)."""
    try:
        graph = GraphSettings.from_secrets(EnvSecrets())
    except (GraphConfigError, SecretFileExposedError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    try:
        report = smoke_check(graph)
    except (GraphCheckError, EgressBlocked) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_FAILED
    print(f"store       neo4j {report.version} {report.edition} at {graph.uri}")
    problems = report.problems()
    print(f"settings    {'as configured' if not problems else '; '.join(problems)}")
    return EXIT_FAILED if problems else 0


@contextmanager
def open_case_store() -> Iterator[CaseStore]:
    """The graph store's cases, logged in through the secret source (``NEO4J_URI``,
    ``NEO4J_PASSWORD``). ``GraphConfigError`` or ``SecretFileExposedError`` when the store is
    not configured; the driver connects at its first query."""
    graph = GraphSettings.from_secrets(EnvSecrets())
    with open_driver(graph) as driver:
        yield CaseStore(driver)


def _ingest(settings: Settings, case_dir: Path, model_id: str | None) -> int:
    """``ingest``: configuration first (exit 2), then the case and the run (exit 0 or 1)."""
    with ExitStack() as stack:
        try:
            store = stack.enter_context(open_case_store())
            provider = open_provider(settings, model_id)
        except (GraphConfigError, RegistryError, SecretFileExposedError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_CONFIG
        except EgressBlocked as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_FAILED
        return asyncio.run(_ingest_case(settings, provider, store, case_dir, sys.stdout))


async def _ingest_case(
    settings: Settings, provider: ModelProvider, store: CaseStore, case_dir: Path, out: TextIO
) -> int:
    # Imported here: the ingest stack is not needed by the other commands.
    from hugin.case import CaseLoadError, load_case  # noqa: PLC0415
    from hugin.ingest.record import RecordError, SourceRun  # noqa: PLC0415
    from hugin.ingest.run import (  # noqa: PLC0415
        ingest,
        labelled,
        merge_line,
        source_line,
        summary_lines,
    )

    async with aclosing(provider):
        try:
            case = load_case(case_dir)
        except CaseLoadError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_FAILED
        model = f"model {provider.model_id} (config {provider.config_version[:12]})"
        print(
            labelled("case", f"{case.case_id}: {len(case.sources)} sources, {model}"),
            file=out,
            flush=True,
        )
        shown: set[str] = set()

        def show(source: SourceRun) -> None:
            shown.add(source.source_id)
            print(source_line(source), file=out, flush=True)

        try:
            result = await ingest(
                case, provider, store, runs_dir=settings.ingest_runs_dir, on_source=show
            )
        except RecordError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_CONFIG
    record = result.record
    for source in record.sources:
        if source.source_id not in shown:
            print(source_line(source), file=out)
    if record.merge is not None:
        print(merge_line(record.merge), file=out)
    for line in summary_lines(result, settings.calllog_dir):
        print(line, file=out)
    if result.detail is not None:
        print(f"error: {result.detail}", file=sys.stderr)
    return result.exit_status


def _case_delete(case_id: str, yes: bool, out: TextIO) -> int:
    """``case-delete``: the nodes of a stored case by label; deleted only with ``--yes``."""
    # Imported here, as in _ingest_case.
    from hugin.ingest.run import STORE_ERRORS, labelled, store_error  # noqa: PLC0415

    with ExitStack() as stack:
        try:
            store = stack.enter_context(open_case_store())
        except (GraphConfigError, SecretFileExposedError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_CONFIG
        try:
            census = store.census(case_id)
            if not census:
                print(f"error: no case {case_id} in the store", file=sys.stderr)
                return EXIT_FAILED
            labels = ", ".join(f"{count} {label}" for label, count in census.items())
            print(labelled("case", f"{case_id}: {sum(census.values())} nodes ({labels})"), file=out)
            if not yes:
                print("nothing deleted: pass --yes to delete these nodes", file=out)
                return 0
            deleted = store.delete(case_id)
        except STORE_ERRORS as exc:
            print(f"error: the store: {store_error(exc)}", file=sys.stderr)
            return EXIT_FAILED
    print(f"deleted {deleted} nodes of case {case_id}", file=out)
    return 0


class _StopError(Exception):
    """A command stops before its work: the message for stderr (ids, paths and our own error
    messages, never case text) and the exit code."""

    def __init__(self, message: str, code: int = EXIT_FAILED) -> None:
        super().__init__(message)
        self.code = code


def _check_citations(settings: Settings, case_dir: Path, run_id: str | None, out: TextIO) -> int:
    """``check-citations`` (citation-checker-v1 §8): configuration first (exit 2); then the
    case, the record of the run (``--run``, or the latest that stored the case) and the
    stored case model; checks 1 to 10 (``check_stored``) and the report. Exit 0 only at
    100% of at least one span: a stored case with no span exits 1 (review F3). The answer
    key is not read: the eval harness checks it (V14)."""
    # Imported here, as in _ingest_case.
    from hugin.cite import CitationReport, check_stored  # noqa: PLC0415
    from hugin.ingest.run import labelled  # noqa: PLC0415

    try:
        case, path, record, model = _citation_inputs(settings, case_dir, run_id)
        result = check_stored(case, model, record)
    except _StopError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.code
    except ValueError as exc:  # our own message: a record or model of another case
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_FAILED
    report = CitationReport(case_id=case.case_id, inputs=(result,))
    print(report.render(), file=out)
    versions = record.versions
    run = f"{record.run_id}, model {record.model.model_id}, {versions.grid_parser}, "
    print(labelled("run", run + versions.grid_render), file=out)
    print(labelled("record", str(path)), file=out)
    if report.passed:
        return 0
    count = len(report.failures)
    if count:
        failures = f"{count} failure" if count == 1 else f"{count} failures"
        print(f"error: case {case.case_id}: citations below 100% ({failures})", file=sys.stderr)
    if report.empty:  # review F3: 100% of nothing is no pass
        print(
            f"error: case {case.case_id}: nothing to check, no span in the stored case; not a pass",
            file=sys.stderr,
        )
    return EXIT_FAILED


def _citation_inputs(
    settings: Settings, case_dir: Path, run_id: str | None
) -> "tuple[CaseInput, Path, RunRecord, CaseModel]":
    """What ``check-citations`` checks: the case, the run record and its path, the stored
    case model. ``_StopError`` when one of them cannot be had."""
    from hugin.case import CaseLoadError, load_case  # noqa: PLC0415
    from hugin.graph import CaseNotFoundError, GraphMappingError  # noqa: PLC0415
    from hugin.ingest.record import RecordError, find_record  # noqa: PLC0415
    from hugin.ingest.run import STORE_ERRORS, store_error  # noqa: PLC0415

    with ExitStack() as stack:
        try:
            store = stack.enter_context(open_case_store())
        except (GraphConfigError, SecretFileExposedError) as exc:
            raise _StopError(str(exc), EXIT_CONFIG) from exc
        try:
            case = load_case(case_dir)
            path, record = find_record(settings.ingest_runs_dir, case.case_id, run_id)
        except (CaseLoadError, RecordError) as exc:
            raise _StopError(str(exc)) from exc
        if not record.stored:
            raise _StopError(f"run {record.run_id} did not store case {case.case_id}")
        try:
            model = store.read(case.case_id)
        except CaseNotFoundError as exc:
            raise _StopError(f"no case {case.case_id} in the store") from exc
        except STORE_ERRORS as exc:
            raise _StopError(f"the store: {store_error(exc)}") from exc
        except (GraphMappingError, ValidationError) as exc:  # their messages may hold values
            name = type(exc).__name__
            raise _StopError(f"the stored case does not read back ({name})") from exc
    return case, path, record, model


def _case_command(args: argparse.Namespace, settings: Settings) -> int:
    if args.command == "ingest":
        return _ingest(settings, args.case_dir, args.model)
    if args.command == "check-citations":
        return _check_citations(settings, args.case_dir, args.run, sys.stdout)
    return _case_delete(args.case_id, args.yes, sys.stdout)


def _case_id(value: str) -> str:
    if not re.fullmatch(ID_PATTERN, value):
        raise argparse.ArgumentTypeError("not a case id")
    return value


def _run_id(value: str) -> str:
    # Imported here: the ingest stack is not needed by the other commands.
    from hugin.ingest.record import RUN_ID_PATTERN  # noqa: PLC0415

    if not re.fullmatch(RUN_ID_PATTERN, value):
        raise argparse.ArgumentTypeError("not a run id")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m hugin")
    commands = parser.add_subparsers(dest="command", required=True)
    ping_parser = commands.add_parser("ping", help="one fixed model call through the contract")
    ping_parser.add_argument(
        "--model",
        help="registry id (default: HUGIN_ACTIVE_MODEL, else [roles] chat of the registry)",
    )
    models_parser = commands.add_parser(
        "models", help="print the chat model and the embedder in use, and where each id came from"
    )
    models_parser.add_argument("--json", action="store_true", help="one JSON object, for scripts")
    commands.add_parser("graph-ping", help="log in to the graph store (Neo4j) and check it")
    embed_parser = commands.add_parser(
        "embed-ping", help="one fixed embedding and one token count through the contract"
    )
    embed_parser.add_argument(
        "--placement",
        choices=["cpu", "gpu"],
        help="router preset (default: HUGIN_EMBED_QUERY_PLACEMENT)",
    )
    add_allow_evict(embed_parser)
    retrieval_parser = commands.add_parser(
        "retrieval", help="build, check, retire or list the retrieval indexes"
    )
    # Imported here: the retrieval commands load psycopg through the store, which importing
    # this module must not.
    from hugin.retrieval.commands import add_parsers, add_sheet_parser  # noqa: PLC0415

    add_parsers(retrieval_parser, add_allow_evict)
    add_sheet_parser(commands, add_allow_evict)
    ingest_parser = commands.add_parser(
        "ingest", help="read a case through the model and store its case model"
    )
    ingest_parser.add_argument("case_dir", type=Path, help="the case directory (manifest.yaml)")
    ingest_parser.add_argument(
        "--model",
        help="registry id (default: HUGIN_ACTIVE_MODEL, else [roles] chat of the registry)",
    )
    check_parser = commands.add_parser(
        "check-citations",
        help="check a stored case's citations against its sources and its run record",
    )
    check_parser.add_argument("case_dir", type=Path, help="the case directory (manifest.yaml)")
    check_parser.add_argument(
        "--run", type=_run_id, help="the run's id (default: the latest run that stored the case)"
    )
    delete_parser = commands.add_parser("case-delete", help="delete a stored case")
    delete_parser.add_argument("case_id", type=_case_id, help="the stored case's id")
    delete_parser.add_argument(
        "--yes", action="store_true", help="delete; without it, only count what would go"
    )
    # Imported here: the API loads FastAPI and uvicorn, which the other commands do not need.
    from hugin.api.serve import add_parser as add_api_parser  # noqa: PLC0415

    add_api_parser(commands)
    # Imported here: the score sheet (plan 1.8) loads the ingest stack.
    from hugin.eval.score_sheet import add_parser as add_score_parser  # noqa: PLC0415

    add_score_parser(commands)
    # Imported here: the candidates command loads the deviations package and the eval stack.
    from hugin.deviations.command import add_parser as add_candidates_parser  # noqa: PLC0415

    add_candidates_parser(commands)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if _eviction_refused(args):
        return EXIT_CONFIG
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        settings = startup()
    except ValidationError as exc:
        print(f"error: settings: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    except NetworkNotIsolatedError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    return _run(args, settings)


def _eviction_refused(args: argparse.Namespace) -> bool:
    """Whether the command calls an embedder and ``--allow-evict`` was not passed: the
    commands with the flag are the ones that call one."""
    if not hasattr(args, "allow_evict"):
        return False
    command = args.command
    if command == "retrieval":
        command = f"retrieval {args.retrieval_command}"
    return eviction_refused(command, args.allow_evict, sys.stderr)


def _run(args: argparse.Namespace, settings: Settings) -> int:  # noqa: PLR0911 (one per command)
    match args.command:
        case "ping":
            return asyncio.run(_ping(settings, args.model))
        case "models":
            return _models(settings, args.json)
        case "graph-ping":
            return _graph_ping()
        case "embed-ping":
            return asyncio.run(_embed_ping(settings, args.placement))
        case "retrieval":
            from hugin.retrieval.commands import run  # noqa: PLC0415 (see _parser)

            return run(args, settings, sys.stdout, sys.stderr)
        case "retrieval-sheet":
            from hugin.retrieval.commands import run_sheet_command  # noqa: PLC0415 (see _parser)

            return run_sheet_command(args, settings, sys.stdout, sys.stderr)
        case "ingest" | "check-citations" | "case-delete":
            return _case_command(args, settings)
        case "api":
            from hugin.api.serve import run_api  # noqa: PLC0415 (see _parser)

            return run_api(args, settings)
        case "score-sheet":
            from hugin.eval.score_sheet import run_command  # noqa: PLC0415 (see _parser)

            return run_command(args, settings, sys.stdout, sys.stderr)
        case "candidates":
            from hugin.deviations.command import run_command as run_candidates  # noqa: PLC0415

            return run_candidates(args, settings, sys.stdout, sys.stderr)
        case _:
            raise AssertionError(f"unhandled command {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
