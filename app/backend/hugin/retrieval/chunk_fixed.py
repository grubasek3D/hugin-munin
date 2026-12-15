"""The fixed-token chunker (design note ``tech/retrieval-v1.md`` section 6.2).

Unit of input: the body of one document (from its ``# `` heading, headings included), never
across two documents. The count is not offset-aware, so the chunker measures atoms: the
whitespace-separated words of the body, each counted once with its leading space. Windows
hold at most ``size`` tokens and overlap the previous one by at most ``overlap`` tokens,
start and end at atom boundaries, and the last window is right-aligned to end at the end of
the body, so no stub shorter than the overlap exists. Each finished window is counted as a
whole and that count is stored.
"""

import re
from itertools import accumulate

from hugin.retrieval.chunks import Chunk, ChunkError, checked_counts
from hugin.retrieval.procedures import Procedure
from hugin.retrieval.tokens import TokenCounter

_ATOM = re.compile(r"\S+")
_BATCH = 256


def fixed_chunks(
    procedure: Procedure,
    counter: TokenCounter,
    *,
    size: int,
    overlap: int,
    max_input_tokens: int | None = 512,
    special_tokens: int = 1,
) -> list[Chunk]:
    """Windows of ``size`` tokens with ``overlap`` tokens; ``chunk_no`` counts from 0."""
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("need size >= 1 and 0 <= overlap < size")
    limit = None if max_input_tokens is None else max_input_tokens - special_tokens
    if limit is not None and size > limit:
        raise ValueError(f"size {size} is over the embedder limit {limit}")
    text = procedure.text
    atoms = [
        (m.start(), m.end()) for m in _ATOM.finditer(text, procedure.body_start, procedure.body_end)
    ]
    weights = _atom_tokens(counter, [" " + text[s:e] for s, e in atoms])
    for (s, e), w in zip(atoms, weights, strict=True):
        if w > size:
            raise ChunkError(f"{procedure.code}: word at {s}-{e} has {w} tokens, over size {size}")
    cum = [0, *accumulate(weights)]
    windows = _windows(cum, size, overlap)

    spans = [(atoms[a][0], atoms[b - 1][1]) for a, b in windows]
    texts = [text[s:e] for s, e in spans]
    counts = checked_counts(counter, texts, limit, f"{procedure.code} window")
    return [
        Chunk(
            doc_code=procedure.code,
            chunk_no=no,
            char_start=s,
            char_end=e,
            text=texts[no],
            embed_text=texts[no],
            clause_ids=tuple(
                c.id for c in procedure.clauses if c.char_start < e and s < c.char_end
            ),
            n_tokens=counts[no],
        )
        for no, (s, e) in enumerate(spans)
    ]


def _atom_tokens(counter: TokenCounter, pieces: list[str]) -> list[int]:
    out: list[int] = []
    for i in range(0, len(pieces), _BATCH):
        out.extend(checked_counts(counter, pieces[i : i + _BATCH], None, "atom batch"))
    return out


def _windows(cum: list[int], size: int, overlap: int) -> list[tuple[int, int]]:
    """Atom ranges ``[a, b)`` from the cumulative token counts ``cum`` (``cum[0] == 0``)."""
    n = len(cum) - 1
    windows: list[tuple[int, int]] = []
    a = 0
    while True:
        if cum[n] - cum[a] <= size:
            # The rest fits: right-align to the end, as far back as ``size`` allows.
            a = next(i for i in range(a + 1) if cum[n] - cum[i] <= size)
            windows.append((a, n))
            return windows
        b = max(i for i in range(a + 1, n + 1) if cum[i] - cum[a] <= size)
        windows.append((a, b))
        # Next start: the first atom after ``a`` that keeps at most ``overlap`` tokens.
        a = next(i for i in range(a + 1, b + 1) if cum[b] - cum[i] <= overlap)
