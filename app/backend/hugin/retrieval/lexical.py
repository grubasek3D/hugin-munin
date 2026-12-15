"""BM25 over the chunks of one index (package 1.9, the lexical side of hybrid retrieval).

Pure and in memory: no network, no store, no new dependency. The sheet builds one ``Bm25Index``
per searched index from the texts its chunks were embedded from, so the lexical and the dense
ranking rank the same units. Postgres full-text search was the other option the embedder
research named; it is not used because it would send the query text to Postgres, and a query
is case-derived: its text goes to the embedder and the call log only
(``.ai/rules/persistence.md``). Postgres has no Polish text search configuration either.

**Tokens** (``tokens``, recorded as ``LexicalConfig.tokenizer``): the text is NFKC-normalised
and case-folded, then cut into runs of letters and digits (``[^\\W_]+``: Unicode letters,
Polish diacritics included, and digits; everything else separates). A word of letters only
that is longer than ``prefix`` characters is cut to its first ``prefix`` (6 by default): a
crude, dependency-free stand-in for a Polish stemmer. What that does, stated as the tests pin
it:

- inflected forms that share their first six letters match (``zakażenie``, ``zakażenia``,
  ``zakażeniem``; ``saturacja``, ``saturacji``);
- forms that differ within the first six letters do not (``ocena``, ``oceny``: short words
  are kept whole, so their endings still differ; stem alternations such as ``ręka``,
  ``ręce``);
- unrelated words that share six letters do match (``informacja``, ``informatyk``);
- diacritics are kept: ``zakazenie`` typed without them does not match ``zakażenie``;
- tokens with a digit are kept whole (``spo2``, ``08``, ``38``): numbers and codes are not
  cut. ``SpO₂`` becomes ``spo2`` (NFKC), ``ST-PR-08.2.3`` becomes ``st``, ``pr``, ``08``,
  ``2``, ``3``, ``38,5`` becomes ``38`` and ``5``.

No stop-word list: the inverse document frequency gives frequent words a small weight.

**Score** (Okapi BM25, the form Lucene uses): for each query token ``t``, repeats counted,
``idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))`` with ``idf(t) =
ln(1 + (N - df + 0.5) / (df + 0.5))`` (never negative), ``tf`` the count of ``t`` in the
chunk, ``dl`` the chunk's token count, ``avgdl`` the mean over the index, ``N`` its chunks,
``df`` the chunks holding ``t``. ``k1 = 1.2``, ``b = 0.75``, the usual defaults, not tuned.

**Ranking** (``rank``): only chunks that share at least one token with the query are ranked
(their score is above 0); best first; equal scores by document code, then chunk number, the
store's order for equal distances. A query with no token, or none the index holds, ranks
nothing.

Nothing here logs or raises with a text: a query's text is read and dropped.
"""

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Final

type ChunkKey = tuple[str, int]

DEFAULT_PREFIX: Final = 6
DEFAULT_K1: Final = 1.2
DEFAULT_B: Final = 0.75
_WORD: Final = re.compile(r"[^\W_]+")


class LexicalError(ValueError):
    """A lexical index or configuration that cannot be used. Names counts, never a text."""


@dataclass(frozen=True, slots=True)
class LexicalConfig:
    """The tokenizer's prefix length (None: whole words) and BM25's ``k1`` and ``b``."""

    prefix: int | None = DEFAULT_PREFIX
    k1: float = DEFAULT_K1
    b: float = DEFAULT_B

    def __post_init__(self) -> None:
        if self.prefix is not None and self.prefix < 1:
            raise LexicalError("the prefix length is at least 1, or None for whole words")
        if not (math.isfinite(self.k1) and self.k1 >= 0):
            raise LexicalError("k1 is a finite number, 0 or more")
        if not (math.isfinite(self.b) and 0 <= self.b <= 1):
            raise LexicalError("b is 0 to 1")

    @property
    def tokenizer(self) -> str:
        """The tokenizer's name and version, as manifests record it."""
        cut = "whole" if self.prefix is None else f"prefix{self.prefix}"
        return f"nfkc-casefold-words-{cut}-v1"

    def as_dict(self) -> dict[str, object]:
        return {"tokenizer": self.tokenizer, "prefix": self.prefix, "k1": self.k1, "b": self.b}


def tokens(text: str, *, prefix: int | None = DEFAULT_PREFIX) -> list[str]:
    """The tokens of ``text``; see the module's docstring."""
    words = _WORD.findall(unicodedata.normalize("NFKC", text).casefold())
    if prefix is None:
        return words
    return [word[:prefix] if word.isalpha() else word for word in words]


class Bm25Index:
    """BM25 over ``documents``, each a key and its text, in the order given.

    Keys must be distinct; at least one document. A document with no token is kept: it counts
    in ``N`` and ``avgdl`` and is never ranked.
    """

    def __init__(
        self, documents: Iterable[tuple[ChunkKey, str]], config: LexicalConfig | None = None
    ) -> None:
        self.config = config or LexicalConfig()
        self._tf: dict[ChunkKey, Counter[str]] = {}
        self._length: dict[ChunkKey, int] = {}
        for key, text in documents:
            if key in self._tf:
                raise LexicalError(f"chunk {key[0]}/{key[1]} is given twice")
            words = tokens(text, prefix=self.config.prefix)
            self._tf[key] = Counter(words)
            self._length[key] = len(words)
        if not self._tf:
            raise LexicalError("no document to index")
        self.n = len(self._tf)
        self.avgdl = sum(self._length.values()) / self.n
        df: Counter[str] = Counter()
        for counts in self._tf.values():
            df.update(counts.keys())
        self._idf = {
            term: math.log(1 + (self.n - count + 0.5) / (count + 0.5)) for term, count in df.items()
        }
        self._postings: dict[str, list[ChunkKey]] = {}
        for key, counts in self._tf.items():
            for term in counts:
                self._postings.setdefault(term, []).append(key)

    @property
    def keys(self) -> tuple[ChunkKey, ...]:
        return tuple(self._tf)

    def idf(self, term: str) -> float:
        """The inverse document frequency of an already tokenised ``term`` (0 if absent)."""
        return self._idf.get(term, 0.0)

    def scores(self, query: str) -> dict[ChunkKey, float]:
        """The BM25 score of every chunk that shares a token with ``query``."""
        k1, b = self.config.k1, self.config.b
        # A term is in some chunk's postings only if that chunk has a token, so avgdl > 0 here.
        avgdl = self.avgdl
        found: dict[ChunkKey, float] = {}
        for term in tokens(query, prefix=self.config.prefix):
            idf = self._idf.get(term)
            if idf is None:
                continue
            for key in self._postings[term]:
                tf = self._tf[key][term]
                norm = k1 * (1 - b + b * self._length[key] / avgdl)
                found[key] = found.get(key, 0.0) + idf * tf * (k1 + 1) / (tf + norm)
        return found

    def rank(self, query: str) -> list[tuple[ChunkKey, float]]:
        """The chunks that share a token with ``query``, best first; ties by key."""
        return ranked(self.scores(query))


def ranked(scores: Mapping[ChunkKey, float]) -> list[tuple[ChunkKey, float]]:
    """``scores`` best first, equal scores by document code and chunk number."""
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
