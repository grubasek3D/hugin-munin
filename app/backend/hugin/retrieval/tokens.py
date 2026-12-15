"""Token counting for the chunkers.

A ``TokenCounter`` counts tokens of the embedder's own tokenizer, without special tokens
(``/tokenize`` of the embedder's server, design note ``tech/retrieval-v1.md`` section 6.2). The
protocol is synchronous and batched: the chunkers are pure functions of their inputs and
the counter. Counts must be positive for any non-empty text. ``RouterTokenCounter`` is the
real one (one model call per distinct text); ``WhitespaceCounter`` is the test double.
"""

import asyncio
from collections.abc import Callable, Sequence
from contextlib import aclosing
from typing import Protocol

from hugin.provider import EmbeddingProvider, ModelCallError


class TokenCounter(Protocol):
    def count(self, texts: Sequence[str]) -> list[int]:
        """The number of tokens of each text, one entry per input, in order."""
        ...


class WhitespaceCounter:
    """Test double: a token is a whitespace-separated word, ``per_word`` tokens each.

    Additive over words by construction, as the chunker assumes for the real tokenizers.
    """

    def __init__(self, per_word: int = 1) -> None:
        if per_word < 1:
            raise ValueError("per_word must be at least 1")
        self._per_word = per_word
        self.calls = 0

    def count(self, texts: Sequence[str]) -> list[int]:
        self.calls += 1
        return [len(t.split()) * self._per_word for t in texts]


class RouterTokenCounter:
    """The embedder's own tokenizer through the model router: ``/tokenize`` with the
    embedder's served name in the JSON body (design note ``tech/retrieval-v1.md`` sections 3.2 and
    6.2), through the embedding provider's count path. Every count is a model call in the
    call log, with its id; no special tokens are added.

    ``open_embedder`` makes the provider, for instance
    ``lambda: open_embedder(settings, placement=settings.embed_build_placement)``; count on
    the placement that will embed, so the router does not switch models in between.

    The chunkers are synchronous and the provider is async: each ``count`` runs its calls on
    an event loop of its own (``asyncio.run``), with a provider opened for it and closed
    after, because an ``httpx`` client must not outlive its loop. ``count`` therefore refuses
    to run on a thread whose event loop is running (it would block that loop); from async
    code, call the chunkers through ``asyncio.to_thread``. The model lock is shared by every
    loop and thread of the process, so these calls never overlap another model call.

    One text is one call, and a text counted once is not counted again: the fixed chunker
    counts every word of the corpus, and words repeat. ``call_ids`` lists every count call
    made, in order, failed ones included, so a build's record can point at each of them.
    """

    def __init__(self, open_embedder: Callable[[], EmbeddingProvider]) -> None:
        self._open = open_embedder
        self._counts: dict[str, int] = {}
        self._call_ids: list[str] = []

    @property
    def call_ids(self) -> tuple[str, ...]:
        return tuple(self._call_ids)

    def count(self, texts: Sequence[str]) -> list[int]:
        """The number of tokens of each text, one entry per input, in order. Raises
        ``EmbeddingError``, ``EgressBlocked`` or ``CallLogError`` as the provider does, and
        ``RuntimeError`` on a thread with a running event loop."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "RouterTokenCounter.count blocks: call it from a thread with no running event "
                "loop (from async code, through asyncio.to_thread)"
            )
        missing = [text for text in dict.fromkeys(texts) if text not in self._counts]
        if missing:
            asyncio.run(self._count(missing))
        return [self._counts[text] for text in texts]

    async def _count(self, texts: list[str]) -> None:
        async with aclosing(self._open()) as provider:
            for text in texts:
                try:
                    counted = await provider.count_tokens(text)
                except ModelCallError as exc:
                    self._call_ids.extend(exc.call_ids)
                    raise
                self._call_ids.append(counted.call_id)
                self._counts[text] = counted.tokens
