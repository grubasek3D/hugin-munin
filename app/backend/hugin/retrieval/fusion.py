"""Reciprocal rank fusion (package 1.9; Cormack, Clarke and Büttcher, SIGIR 2009).

A chunk's fused score is the sum, over the rankings that hold it, of ``1 / (k + rank)``
(``rank`` from 1); a ranking that does not hold it adds nothing. ``k = 60``, the paper's value
and the usual default, not tuned here. Only ranks count, so a cosine distance and a BM25
score never meet on one scale.

Scores are exact fractions: with floats, two sums that are equal as numbers (``1/66 + 1/99``
and ``1/72 + 1/88``) can differ in the last bit, and the tie rule below would then not decide.
Equal scores go by document code, then chunk number, the store's order for equal distances.
"""

from collections.abc import Sequence
from fractions import Fraction
from typing import Final

from hugin.retrieval.lexical import ChunkKey

RRF_K: Final = 60


class FusionError(ValueError):
    """Rankings that cannot be fused. Names a chunk key or a count, never a text."""


def rrf(
    rankings: Sequence[Sequence[ChunkKey]], *, k: int = RRF_K
) -> list[tuple[ChunkKey, Fraction]]:
    """Every chunk of any ranking with its fused score, best first; see the module's text.

    Each ranking is best first and holds a chunk at most once; ``k`` is 0 or more.
    """
    if k < 0:
        raise FusionError("k is 0 or more")
    fused: dict[ChunkKey, Fraction] = {}
    for ranking in rankings:
        if len(set(ranking)) != len(ranking):
            raise FusionError("a ranking holds a chunk twice")
        for rank, key in enumerate(ranking, start=1):
            fused[key] = fused.get(key, Fraction(0)) + Fraction(1, k + rank)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))
