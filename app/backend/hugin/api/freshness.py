"""Whether a stored retrieval run is fresh enough for the explorer to serve (user decision D110,
2026-11-14: the API refuses to start without a fresh ``retrieval check`` result; the check stays
an explicit command and the API makes no embedder call of its own).

The check result the API takes is the agreement record of the run it serves: the retrieval
sheet runs the CPU/GPU agreement check (``hugin.retrieval.canary_check``) on every index it
searches before its first query, refuses to go on when one fails, and records each index's
result in ``manifest.json`` (``agreement``). So the record belongs to the very rankings the
explorer shows. A run is **fresh** when all of these hold:

1. **The record is there and passed**: every index of the run has exactly one agreement entry,
   passed, its lowest cosine at or above its level, checked on the run's query placement and
   built on the placement the run lists; no entry names an index the run does not list.
2. **The same embedder spec**: the active embedder's id, compatibility hash (what the passage
   vectors depend on), query placement, the served name of that placement and the query prefix
   (what the query vectors depend on) equal the run's. Read from the embedder registry, offline.
   Not compared: the registry entry's ``config_version``, which also covers the address and the
   timeouts (the jail's registry and the host's differ only there), and the router's engine
   arguments, which only a model call can read (the run records them as ``query_engine``).
3. **The same index ids**: the ready indexes of the active embedder in the store now are the
   run's indexes, no more and no fewer, each with the run's compatibility hash and corpus.
4. **The same inputs**: the key's SHA-256 and the procedures' corpus hash now equal the run's
   (the gold marks come from the key, the clause texts from the procedures).

Anything else makes the run stale, and the API refuses to start with every reason. The way to a
fresh run is a new retrieval sheet (it calls the embedder), which the API never starts itself.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final
from uuid import UUID

from hugin.api.run import RunManifest
from hugin.core.config import Settings
from hugin.provider import RegistryError, embedder_in_use
from hugin.provider.embed_contract import Placement
from hugin.provider.embed_registry import compat_hash

REFRESH_HINT: Final = (
    "a fresh run comes from a new retrieval sheet in the jail (python -m hugin retrieval-sheet"
    " CASE_ID --allow-evict: it calls the embedder, runs the agreement check before its queries"
    " and records it); then start the API on that run"
)


class StaleRunError(Exception):
    """The run is not fresh; ``problems`` holds every reason (ids and hashes, no case text)."""

    def __init__(self, run_id: str, problems: Sequence[str]) -> None:
        self.run_id = run_id
        self.problems = tuple(problems)
        listed = "".join(f"\n  - {problem}" for problem in self.problems)
        super().__init__(
            f"retrieval run {run_id} is not fresh, the API does not start:{listed}\n"
            f"  {REFRESH_HINT}"
        )


@dataclass(frozen=True, slots=True)
class EmbedderSpec:
    """What the vectors of a run depend on, as the configuration names it."""

    embedder_id: str
    compat_hash: str
    query_placement: Placement
    query_served_name: str
    query_prefix: str


@dataclass(frozen=True, slots=True)
class ReadyIndex:
    """A ready index of the store, as far as freshness looks at it."""

    index_id: UUID
    compat_hash: str
    corpus_sha256: str


@dataclass(frozen=True, slots=True)
class Expected:
    """What the run is compared with: the configuration, the store and the inputs now."""

    spec: EmbedderSpec
    ready: tuple[ReadyIndex, ...]
    key_sha256: str
    corpus_sha256: str


def active_spec(settings: Settings) -> EmbedderSpec:
    """The active embedder's spec at the query placement, from the registry (no model call)."""
    entry = embedder_in_use(settings)
    placement = settings.embed_query_placement
    where = entry.placements.get(placement)
    if where is None:
        raise RegistryError(f"embedder {entry.id} has no placement {placement}")
    return EmbedderSpec(
        embedder_id=entry.id,
        compat_hash=compat_hash(entry),
        query_placement=placement,
        query_served_name=where.served_name,
        query_prefix=entry.query_prefix,
    )


def freshness_problems(manifest: RunManifest, expected: Expected) -> list[str]:
    """Every reason the run is not fresh; empty when it is."""
    return [
        *_agreement_problems(manifest),
        *_spec_problems(manifest, expected.spec),
        *_index_problems(manifest, expected),
        *_input_problems(manifest, expected),
    ]


def require_fresh(manifest: RunManifest, expected: Expected) -> None:
    """``StaleRunError`` with every reason, unless the run is fresh."""
    if problems := freshness_problems(manifest, expected):
        raise StaleRunError(manifest.run_id, problems)


def _agreement_problems(manifest: RunManifest) -> list[str]:
    if not manifest.agreement:
        return ["no agreement check is recorded in the run"]
    problems = []
    placement = manifest.embedder.query_placement
    listed = {index.index_id for index in manifest.indexes}
    for index in manifest.indexes:
        name = f"index {index.index_id} ({index.variant})"
        entries = [entry for entry in manifest.agreement if entry.index_id == index.index_id]
        if len(entries) != 1:
            problems.append(f"{name}: {len(entries)} agreement entries, one expected")
            continue
        entry = entries[0]
        if not entry.passed or entry.min_cosine < entry.level:
            problems.append(
                f"{name}: the agreement check failed (lowest cosine {entry.min_cosine:.6f},"
                f" level {entry.level})"
            )
        if entry.check_placement != placement:
            problems.append(
                f"{name}: checked on {entry.check_placement}, the run queried on {placement}"
            )
        if entry.build_placement != index.build_placement:
            problems.append(
                f"{name}: the check names build placement {entry.build_placement},"
                f" the index {index.build_placement}"
            )
    problems.extend(
        f"an agreement entry for index {entry.index_id}, which the run does not list"
        for entry in manifest.agreement
        if entry.index_id not in listed
    )
    return problems


def _spec_problems(manifest: RunManifest, spec: EmbedderSpec) -> list[str]:
    run = manifest.embedder
    pairs = (
        ("embedder id", run.embedder_id, spec.embedder_id),
        ("compatibility hash", run.compat_hash, spec.compat_hash),
        ("query placement", run.query_placement, spec.query_placement),
        (
            "served name of the query placement",
            run.query_engine.served_name,
            spec.query_served_name,
        ),
        ("query prefix", run.query_prefix, spec.query_prefix),
    )
    return [
        f"embedder spec: the run's {what} is {_short(was)}, the configuration's {_short(now)}"
        for what, was, now in pairs
        if was != now
    ]


def _index_problems(manifest: RunManifest, expected: Expected) -> list[str]:
    problems = []
    ready = {index.index_id: index for index in expected.ready}
    for index in manifest.indexes:
        name = f"index {index.index_id} ({index.variant})"
        found = ready.get(index.index_id)
        if found is None:
            problems.append(f"{name}: not a ready index in the store now (retired or deleted)")
            continue
        if found.compat_hash != manifest.embedder.compat_hash:
            problems.append(f"{name}: the store holds it under another compatibility hash")
        if found.corpus_sha256 != manifest.corpus.sha256:
            problems.append(f"{name}: the store holds it under another corpus hash")
    run_ids = {index.index_id for index in manifest.indexes}
    problems.extend(
        f"the store has ready index {index.index_id}, which the run did not search"
        for index in expected.ready
        if index.index_id not in run_ids
    )
    return problems


def _input_problems(manifest: RunManifest, expected: Expected) -> list[str]:
    problems = []
    if manifest.case.key.sha256 != expected.key_sha256:
        problems.append(
            f"the key of {manifest.case.case_id} changed since the run"
            f" ({_short(manifest.case.key.sha256)} then, {_short(expected.key_sha256)} now)"
        )
    if manifest.corpus.sha256 != expected.corpus_sha256:
        problems.append(
            f"the procedures changed since the run ({_short(manifest.corpus.sha256)} then,"
            f" {_short(expected.corpus_sha256)} now)"
        )
    return problems


def _short(value: str) -> str:
    """A hash by its first 12 digits; another value as it is, quoted."""
    if len(value) == 64 and all(c in "0123456789abcdef" for c in value):  # noqa: PLR2004
        return value[:12]
    return repr(value) if len(value) <= 80 else repr(value[:77] + "...")  # noqa: PLR2004
