"""The chunk both chunkers return (design note ``tech/retrieval-v1.md`` section 6)."""

from dataclasses import dataclass

from hugin.retrieval.tokens import TokenCounter


class ChunkError(ValueError):
    """A chunk that cannot be made: a text over the embedder's limit, an atom too big."""


@dataclass(frozen=True, slots=True)
class Chunk:
    """One embedded unit.

    ``text`` is the verbatim slice ``[char_start, char_end)`` of the normalised file text;
    ``embed_text`` is what is embedded, before the adapter's prefix; ``n_tokens`` counts
    ``embed_text`` with the embedder's tokenizer, special tokens not included.
    """

    doc_code: str
    chunk_no: int
    char_start: int
    char_end: int
    text: str
    embed_text: str
    clause_ids: tuple[str, ...]
    n_tokens: int


def checked_counts(
    counter: TokenCounter, texts: list[str], limit: int | None, what: str
) -> list[int]:
    """Count each text; refuse (never cut) one over ``limit``."""
    counts = counter.count(texts)
    if len(counts) != len(texts):
        raise ChunkError(f"token counter returned {len(counts)} counts for {len(texts)} texts")
    if limit is not None:
        for text_no, n in enumerate(counts):
            if n > limit:
                raise ChunkError(f"{what} {text_no} has {n} tokens, over the limit of {limit}")
    return counts
