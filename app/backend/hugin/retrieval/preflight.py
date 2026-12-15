"""The preflight of ``scripts/procedure-apply`` (D165, step PC1b).

Before the real apply edits a procedure, every check here must pass; one failed check
prints its reason, the run goes on to the others so the user sees every reason at once, and
nothing is edited. Two sides, because the facts live in two places:

- **in the jail** (``python -m hugin.retrieval.preflight --allow-evict``, run by
  ``deploy/devbox/hugin-jail``): the model router answers through its socket (the embedder's
  ``engine()``, the same two reads the index build starts with); the database answers as the
  app's role (``connect``: not an administrative role, the session logging the build needs) and
  the retrieval store's tables and the active embedder's vector table exist; the embedder
  answers one real call on the placement the index build uses (``embed_build_placement``,
  the GPU by default), with the fixed pangram and no case text. It prints one line per check,
  ``ok <name> <detail>`` or ``FAIL <name>: <reason>``, and exits 1 when one failed.
- **on the host** (``run_preflight``): ``nvidia-smi`` is read before and after the jailed
  call, the state of the GPU (power state, memory, utilisation) is printed and a temperature
  over ``MAX_GPU_TEMP_C`` refuses; the free space under the checkout must be at least
  ``MIN_FREE_BYTES``.

The call evicts the chat model from the router, as the build does; the probe takes
``--allow-evict`` for the same reason as every command that calls an embedder.
"""

import argparse
import asyncio
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from contextlib import aclosing, closing
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, TextIO

if TYPE_CHECKING:
    from hugin.core.config import Settings
    from hugin.retrieval.chunks import Chunk

# The Quadro RTX 4000 Max-Q of devbox slows down at 95 C and shuts down at 100 C (nvidia-smi
# -q -d TEMPERATURE); it idles at about 50 C. A rebuild is hours of embedding, so the run is
# refused well before the slowdown: at 80 C the card is hot already, before a long load.
MAX_GPU_TEMP_C: Final = 80
# A rebuild writes four indexes (a few hundred MB with the vectors and the HNSW graphs) and the
# database's write-ahead log; the checkout's disk had 26 GiB free on 2026-11-15.
MIN_FREE_BYTES: Final = 5 * 1024**3
SMI_FIELDS: Final = "temperature.gpu,pstate,memory.used,memory.total,utilization.gpu"
OK: Final = "ok"
FAIL: Final = "FAIL"

type SmiReader = Callable[[], str]
type JailRunner = Callable[[Path, Sequence[str]], tuple[int, str]]
type FreeBytes = Callable[[Path], int]


@dataclass(frozen=True, slots=True)
class Gpu:
    temp_c: int
    pstate: str
    memory_used_mib: int
    memory_total_mib: int
    utilisation: int

    @property
    def shown(self) -> str:
        return (
            f"{self.temp_c} C, {self.pstate}, memory {self.memory_used_mib}/"
            f"{self.memory_total_mib} MiB, utilisation {self.utilisation} %"
        )


def read_smi() -> str:
    """The raw ``nvidia-smi`` CSV line; raises ``OSError`` or ``RuntimeError`` when it fails."""
    try:
        done = subprocess.run(  # noqa: S603 (fixed argv)
            ["nvidia-smi", f"--query-gpu={SMI_FIELDS}", "--format=csv,noheader,nounits"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError("nvidia-smi gave no answer in 30 s") from None
    if done.returncode != 0:
        raise RuntimeError(f"nvidia-smi exited {done.returncode}")
    return done.stdout


def parse_gpu(raw: str) -> Gpu:
    """The first GPU of ``read_smi``'s output; ``ValueError`` when it is not the expected CSV."""
    lines = [line for line in raw.splitlines() if line.strip()]
    if not lines:
        raise ValueError("nvidia-smi printed no GPU")
    fields = [field.strip() for field in lines[0].split(",")]
    if len(fields) != len(SMI_FIELDS.split(",")):
        raise ValueError("nvidia-smi printed an unexpected line")
    try:
        temp, pstate, used, total, util = fields
        return Gpu(int(temp), pstate, int(used), int(total), int(util))
    except ValueError:
        raise ValueError("nvidia-smi printed a value that is not a number (N/A?)") from None


def check_gpu(label: str, smi: SmiReader, out: TextIO) -> str | None:
    """Read the GPU and print its state; a reason when it cannot be read or is too hot."""
    try:
        gpu = parse_gpu(smi())
    except (OSError, RuntimeError, ValueError) as exc:
        return f"GPU ({label}): {exc}"
    print(f"{OK:<5} gpu {label}: {gpu.shown}", file=out)
    if gpu.temp_c > MAX_GPU_TEMP_C:
        return f"GPU ({label}): {gpu.temp_c} C is over the limit of {MAX_GPU_TEMP_C} C"
    return None


def check_disk(root: Path, free_bytes: FreeBytes, out: TextIO) -> str | None:
    try:
        free = free_bytes(root)
    except OSError as exc:
        return f"disk: cannot read the free space under {root}: {exc.strerror or 'error'}"
    print(f"{OK:<5} disk: {free / 1024**3:.1f} GiB free under the checkout", file=out)
    if free < MIN_FREE_BYTES:
        return (
            f"disk: {free / 1024**3:.1f} GiB free under the checkout, a rebuild needs"
            f" {MIN_FREE_BYTES / 1024**3:.0f} GiB"
        )
    return None


def run_jail(root: Path, ids: Sequence[str] = ()) -> tuple[int, str]:
    """The probe in the jail: its exit status and its stdout (the probe prints no case text).
    ``ids`` are the proposals to be applied; their chunks are measured."""
    argv = [
        str(root / "deploy/devbox/hugin-jail"),
        "python",
        "-m",
        "hugin.retrieval.preflight",
        "--allow-evict",
    ]
    if ids:
        argv += ["--proposals", *ids]
    try:
        done = subprocess.run(  # noqa: S603 (fixed argv)
            argv, cwd=root, capture_output=True, text=True, timeout=600, check=False
        )
    except subprocess.TimeoutExpired:
        return 124, f"{FAIL} jail: the probe gave no answer in 600 s\n"
    return done.returncode, done.stdout


def check_jailed(root: Path, jail: JailRunner, out: TextIO, ids: Sequence[str] = ()) -> list[str]:
    """Run the probe; print its ``ok`` lines; the reasons of its ``FAIL`` lines."""
    status, stdout = jail(root, ids)
    reasons: list[str] = []
    for line in stdout.splitlines():
        if line.startswith(f"{FAIL} "):
            reasons.append(line.removeprefix(f"{FAIL} "))
        elif line.startswith(f"{OK} "):
            print(f"{OK:<5} {line.removeprefix(f'{OK} ')}", file=out)
    if status != 0 and not reasons:
        reasons.append(f"jail: the probe exited {status} and named no failed check")
    lines = stdout.splitlines()
    if status == 0 and not any(line.startswith(f"{OK} ") for line in lines):
        reasons.append("jail: the probe passed but reported no check")
    elif ids and not reasons and not any(line.startswith(f"{OK} length ") for line in lines):
        # Review F5: proposals to apply, and no chunk of them measured.
        reasons.append("jail: the probe passed but measured no chunk length (no 'ok length')")
    return reasons


def run_preflight(
    root: Path,
    out: TextIO,
    ids: Sequence[str] = (),
    *,
    jail: JailRunner = run_jail,
    smi: SmiReader = read_smi,
    free_bytes: FreeBytes = lambda path: shutil.disk_usage(path).free,
) -> list[str]:
    """Every check; the reasons of those that failed (empty when all passed). Prints one line
    per passed check. ``ids`` are the proposals to be applied: the jail also measures the chunks
    of the corpus after their edit. Changes nothing."""
    reasons: list[str] = []
    for reason in (check_gpu("before", smi, out), check_disk(root, free_bytes, out)):
        if reason:
            reasons.append(reason)
    reasons += check_jailed(root, jail, out, ids)
    if reason := check_gpu("after the embedder call", smi, out):
        reasons.append(reason)
    return reasons


def report(reasons: Sequence[str], out: TextIO, err: TextIO) -> int:
    """Print the verdict; 0 when no reason."""
    if not reasons:
        print("preflight   passed", file=out)
        return 0
    for reason in reasons:
        print(f"preflight   FAIL {reason}", file=err)
    print(f"preflight   refused: {len(reasons)} check(s) failed; nothing was edited", file=err)
    return 1


# --- The probe in the jail -----------------------------------------------------------------


def _line(ok: bool, name: str, text: str, out: TextIO) -> bool:
    print(f"{OK} {name} {text}" if ok else f"{FAIL} {name}: {text}", file=out, flush=True)
    return ok


def probe_database(settings: "Settings", out: TextIO) -> bool:
    """The app's role connects and the retrieval store's tables and the embedder's vector
    table exist."""
    from hugin.provider import RegistryError, embedder_in_use  # noqa: PLC0415
    from hugin.retrieval.store import (  # noqa: PLC0415
        VECTOR_TABLES,
        DatabaseConfigError,
        DatabaseError,
        RetrievalStore,
        RetrievalStoreError,
        connect,
    )

    try:
        embedder_id = embedder_in_use(settings).id
    except RegistryError as exc:
        return _line(False, "database", str(exc), out)
    try:
        with closing(connect(settings)) as conn:
            sizes = RetrievalStore(conn).relation_sizes(embedder_id)
    except (DatabaseConfigError, RetrievalStoreError) as exc:
        return _line(False, "database", str(exc), out)
    except DatabaseError as exc:
        state = exc.sqlstate or "no SQL state"
        return _line(False, "database", f"{type(exc).__name__} ({state})", out)
    except OSError as exc:
        return _line(False, "database", f"no connection ({type(exc).__name__})", out)
    missing = sorted(name for name, size in sizes.items() if size is None)
    if missing:
        return _line(False, "database", f"tables missing: {', '.join(missing)}", out)
    table = VECTOR_TABLES[embedder_id].name
    return _line(True, "database", f"hugin_app connects; {len(sizes)} relations incl. {table}", out)


async def probe_embedder(settings: "Settings", out: TextIO) -> bool:
    """The router answers (the engine reads), then one real embedding on the build placement."""
    from hugin.__main__ import PING_TEXT  # noqa: PLC0415
    from hugin.calllog import CallLogError  # noqa: PLC0415
    from hugin.core.secrets import SecretFileExposedError  # noqa: PLC0415
    from hugin.provider import (  # noqa: PLC0415
        EgressBlocked,
        EmbeddingError,
        RegistryError,
        open_embedder,
    )

    placement = settings.embed_build_placement
    try:
        provider = open_embedder(settings, placement=placement)
    except (RegistryError, SecretFileExposedError, EgressBlocked) as exc:
        return _line(False, "router", str(exc), out)
    async with aclosing(provider):
        try:
            engine = await provider.engine()
        except (EmbeddingError, EgressBlocked) as exc:
            return _line(False, "router", str(exc), out)
        _line(
            True, "router", f"answers on its socket; served name {engine.get('served_name')}", out
        )
        try:
            result = await provider.embed([PING_TEXT], "passage")
        except (EmbeddingError, EgressBlocked, CallLogError) as exc:
            return _line(False, "embedder", f"{placement}: {exc}", out)
    return _line(
        True,
        "embedder",
        f"{result.embedder_id} on {result.placement}: {result.dimensions} dimensions,"
        f" {result.latency_ms} ms",
        out,
    )


def over_limit(chunks: Sequence["Chunk"], limit: int) -> list["Chunk"]:
    """The chunks whose embedded text is over ``limit`` tokens (a chunker would refuse them)."""
    return [chunk for chunk in chunks if chunk.n_tokens > limit]


def probe_length(settings: "Settings", ids: Sequence[str], out: TextIO) -> bool:
    """The chunks of the corpus as it will be after the edit of proposals ``ids``, in every
    variant the index build uses, counted as the build counts them (``RouterTokenCounter`` on
    the build placement); one ``FAIL`` line per chunk over the embedder's limit. Only the
    proposals' target procedures are chunked: the others are as they were when the indexes
    were built. Every target, also one the edit no longer changes: after a run stopped
    between the write and the marks, the clauses already stand there (review F4). Edits
    nothing: the post-edit text is in memory."""
    from hugin.provider import (  # noqa: PLC0415
        EgressBlocked,
        EmbeddingError,
        RegistryError,
        open_embedder,
    )
    from hugin.retrieval.index import VARIANTS, chunk_corpus  # noqa: PLC0415
    from hugin.retrieval.procedures import ProcedureError, load_procedures  # noqa: PLC0415
    from hugin.retrieval.proposals import (  # noqa: PLC0415
        PROPOSALS_DIR,
        EditRefusedError,
        ProposalError,
        load_proposals,
        plan_edits,
        procedures_after,
    )
    from hugin.retrieval.tokens import RouterTokenCounter  # noqa: PLC0415

    directory = settings.procedures_dir
    placement = settings.embed_build_placement
    try:
        files = load_proposals(directory / PROPOSALS_DIR)
        unknown = sorted(set(ids) - {f.proposal.id for f in files})
        if unknown:
            return _line(False, "length", f"no proposal {', '.join(unknown)}", out)
        plan = plan_edits([f for f in files if f.proposal.id in ids], directory)
        targets = {edit.code for edit in plan.edits}
        procedures = [
            p for p in procedures_after(plan, load_procedures(directory)) if p.code in targets
        ]
        provider = open_embedder(settings, placement=placement)
        limit = provider.max_input_tokens - 1  # the end-of-text token, as the chunkers count
        asyncio.run(provider.aclose())
        counter = RouterTokenCounter(lambda: open_embedder(settings, placement=placement))
        found: list[str] = []
        longest = n_chunks = 0
        for variant in VARIANTS:
            chunks = chunk_corpus(procedures, variant, counter, max_input_tokens=None)
            n_chunks += len(chunks)
            longest = max([longest, *(chunk.n_tokens for chunk in chunks)])
            found += [
                f"{', '.join(chunk.clause_ids) or chunk.doc_code} is {chunk.n_tokens} tokens"
                f" in {variant.name} (chunk {chunk.chunk_no} of {chunk.doc_code}),"
                f" over the limit of {limit}"
                for chunk in over_limit(chunks, limit)
            ]
    except (ProposalError, EditRefusedError, ProcedureError, RegistryError) as exc:
        return _line(False, "length", str(exc), out)
    except (EmbeddingError, EgressBlocked) as exc:
        return _line(False, "length", f"cannot count the tokens: {exc}", out)
    for text in found:
        _line(False, "length", text, out)
    if found:
        return False
    return _line(
        True,
        "length",
        f"{n_chunks} chunks of {len(VARIANTS)} variants in {len(procedures)} target"
        f" procedures after the edit, longest {longest} tokens, limit {limit}",
        out,
    )


def probe(out: TextIO, ids: Sequence[str] = ()) -> int:
    from pydantic import ValidationError  # noqa: PLC0415

    from hugin.core.egress import NetworkNotIsolatedError  # noqa: PLC0415
    from hugin.core.startup import startup  # noqa: PLC0415

    try:
        settings = startup()
    except (ValidationError, NetworkNotIsolatedError) as exc:
        # The class only: a settings error may quote a value.
        return int(not _line(False, "startup", type(exc).__name__, out))
    results = [probe_database(settings, out), asyncio.run(probe_embedder(settings, out))]
    if ids:
        results.append(probe_length(settings, ids, out))
    return 0 if all(results) else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hugin.retrieval.preflight")
    from hugin.__main__ import add_allow_evict, eviction_refused  # noqa: PLC0415

    add_allow_evict(parser)
    parser.add_argument(
        "--proposals",
        nargs="+",
        default=(),
        metavar="ID",
        help="also measure every chunk after the edit of these proposals",
    )
    args = parser.parse_args(argv)
    if eviction_refused("the preflight", args.allow_evict, sys.stderr):
        return 2
    return probe(sys.stdout, args.proposals)


if __name__ == "__main__":
    sys.exit(main())
