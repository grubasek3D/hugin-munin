"""The agreement check (design note ``tech/retrieval-v1.md`` section 4.6): do the query placement's
vectors agree with the vectors an index was built with?

An index build stores the vectors of the eight canaries (``hugin.retrieval.canaries``) from the
building placement (the GPU preset). The check embeds the same eight again with the embedder
it is given, normally on the query placement (the CPU preset), and compares, for each ready
index of the embedder:

- the cosine of each canary's two vectors; the index **passes** when the lowest of the eight
  is at least ``AGREEMENT_LEVEL``, and is **refused** below it;
- for each query canary, whether the nearest ``ORDER_TOP`` chunks of the index (exact scan)
  come back in the same order for the stored vector and the new one. Reported, not a
  refusal: two nearly equidistant chunks may swap on any change of arithmetic.

A canary whose text or prefix changed since the build (another hash of the string embedded)
cannot be compared: the check refuses that index, which must be rebuilt.

Where it runs: ``python -m hugin retrieval check``; the retrieval sheet before it embeds, and
the app at its start, for the active embedder (both call ``check_agreement`` and then
``require_agreement``). When both placements are the same (no GPU preset), it still catches a
changed binary, model file or thread count.

``AGREEMENT_LEVEL`` was set from the live measurement of 2026-11-13 (CPU preset against GPU
preset, Qwen3-Embedding-0.6B Q8_0, llama.cpp b10470, four indexes): ``MARGIN`` under
``MEASURED_WORST``. A new engine, model file or canary set needs a new measurement.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from hugin.provider import EmbeddingProvider, Placement
from hugin.retrieval.canaries import Canary, embed_canaries
from hugin.retrieval.search import check_embedder
from hugin.retrieval.store import (
    CanaryVector,
    IndexRow,
    IndexStore,
    RetrievalStoreError,
    Vector,
)

# The refusal level for the lowest canary cosine (section 4.6: a fixed margin under the worst
# value measured). Measured 2026-11-13 on the live router, Qwen3-Embedding-0.6B Q8_0, llama.cpp
# b10470-34af94cd9, GPU preset (build) against CPU preset (check), the eight canaries of
# testdata/retrieval/canaries.yaml, four indexes: cosines 0.999226 to 0.999670, the lowest
# canary 5 (a query); the same to six places on a second run and on all four indexes; GPU
# against GPU 1.000000. The level is MARGIN under the worst, rounded down to four places.
MEASURED_WORST: Final = 0.999226
MARGIN: Final = 0.0005
AGREEMENT_LEVEL: Final = 0.9987
# How many nearest chunks of each query canary are compared in order.
ORDER_TOP: Final = 3

type ChunkKey = tuple[str, int]


class AgreementError(RetrievalStoreError):
    """The check refused: an index below the level, without canary vectors, or with canaries
    whose text changed since its build. Names index ids, canary numbers and cosines only."""


@dataclass(frozen=True, slots=True)
class CanaryCosine:
    no: int
    kind: str
    cosine: float


@dataclass(frozen=True, slots=True)
class CanaryOrder:
    """The nearest chunks of one query canary, ``(doc_code, chunk_no)``, for the vector
    stored at the build and for the vector of the check."""

    no: int
    built: tuple[ChunkKey, ...]
    checked: tuple[ChunkKey, ...]

    @property
    def same(self) -> bool:
        return self.built == self.checked


@dataclass(frozen=True, slots=True)
class AgreementReport:
    """One index's comparison: the build's placement (``index.spec.placement``) against the
    check's (``placement``), at ``level``."""

    index: IndexRow
    placement: Placement
    level: float
    cosines: tuple[CanaryCosine, ...]
    orders: tuple[CanaryOrder, ...]

    @property
    def min_cosine(self) -> float:
        return min(canary.cosine for canary in self.cosines)

    @property
    def passed(self) -> bool:
        return self.min_cosine >= self.level

    @property
    def same_order(self) -> int:
        """How many query canaries have their nearest chunks in the same order."""
        return sum(order.same for order in self.orders)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """The cosine of two vectors of the same length (not assumed normalised)."""
    if len(a) != len(b):
        raise ValueError(f"vectors of {len(a)} and {len(b)} dimensions")
    dot = math.fsum(x * y for x, y in zip(a, b, strict=True))
    norms = math.sqrt(math.fsum(x * x for x in a)) * math.sqrt(math.fsum(y * y for y in b))
    if norms == 0:
        raise ValueError("a zero vector has no direction")
    return dot / norms


def compare(
    store: IndexStore,
    index: IndexRow,
    checked: Sequence[CanaryVector],
    canaries: Sequence[Canary],
    *,
    placement: Placement,
    level: float = AGREEMENT_LEVEL,
) -> AgreementReport:
    """Compare ``checked`` (the canaries' vectors from the check's embedder, of the index's
    configuration) with the vectors stored at the build of ``index``."""
    built = {vector.text_no: vector for vector in store.canaries(index.index_id)}
    if not built:
        raise AgreementError(f"index {index.index_id} has no canary vectors: rebuild it")
    now = {vector.text_no: vector for vector in checked}
    if changed := sorted(
        no for no in built.keys() | now.keys() if no not in built or no not in now
    ) + sorted(
        no for no in built.keys() & now.keys() if built[no].text_sha256 != now[no].text_sha256
    ):
        numbers = ", ".join(str(no) for no in changed)
        raise AgreementError(
            f"index {index.index_id}: canaries {numbers} are not the texts it was built with"
            " (text or prefix changed, or a canary more or less): rebuild it"
        )
    kinds = {canary.number: canary.kind for canary in canaries}
    cosines = tuple(
        CanaryCosine(no, kinds.get(no, "?"), cosine(built[no].vector, now[no].vector))
        for no in sorted(built)
    )
    orders = tuple(
        CanaryOrder(
            no,
            _nearest(store, index, built[no].vector),
            _nearest(store, index, now[no].vector),
        )
        for no in sorted(built)
        if kinds.get(no) == "query"
    )
    return AgreementReport(index, placement, level, cosines, orders)


def _nearest(store: IndexStore, index: IndexRow, vector: Vector) -> tuple[ChunkKey, ...]:
    hits = store.search(
        index, vector, compat_hash=index.spec.compat_hash, k=ORDER_TOP, mode="exact"
    )
    return tuple((hit.doc_code, hit.chunk_no) for hit in hits)


async def check_agreement(
    store: IndexStore,
    embedder: EmbeddingProvider,
    canaries: Sequence[Canary],
    *,
    indexes: Sequence[IndexRow] | None = None,
    level: float = AGREEMENT_LEVEL,
) -> list[AgreementReport]:
    """Embed the canaries once with ``embedder`` and compare them with each of ``indexes``
    (by default every ready index of the embedder). Refuses (``AgreementError``) when there
    is no such index; ``IndexMismatchError`` for an index of another configuration, before
    any model call."""
    if indexes is None:
        indexes = store.list_indexes(embedder_id=embedder.embedder_id, state="ready")
    if not indexes:
        raise AgreementError(f"no ready index of embedder {embedder.embedder_id!r} to check")
    for index in indexes:
        check_embedder(index, embedder)
    checked = await embed_canaries(embedder, canaries)
    return [
        compare(store, index, checked, canaries, placement=embedder.placement, level=level)
        for index in indexes
    ]


def require_agreement(reports: Sequence[AgreementReport]) -> None:
    """Refuse (``AgreementError``) when any index is below its level."""
    if failed := [report for report in reports if not report.passed]:
        detail = "; ".join(
            f"index {report.index.index_id} at {report.min_cosine:.6f}" for report in failed
        )
        raise AgreementError(
            f"the {failed[0].placement} placement does not agree with the build (lowest canary"
            f" cosine under {failed[0].level}): {detail}"
        )
