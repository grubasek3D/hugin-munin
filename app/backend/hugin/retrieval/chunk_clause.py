"""The clause chunker (design note ``tech/retrieval-v1.md`` section 6.1): one chunk per clause."""

from typing import Literal

from hugin.retrieval.chunks import Chunk, checked_counts
from hugin.retrieval.procedures import Procedure
from hugin.retrieval.tokens import TokenCounter

type Context = Literal["title_section", "none"]


def clause_chunks(
    procedure: Procedure,
    counter: TokenCounter,
    *,
    context: Context = "title_section",
    max_input_tokens: int | None = 512,
    special_tokens: int = 1,
) -> list[Chunk]:
    """One chunk per clause, in file order; ``chunk_no`` counts from 0.

    ``text`` is the paragraph verbatim with its number. ``embed_text`` is
    ``<title>\\n<section heading>\\n<clause without its number>`` for ``context =
    "title_section"``, or the bare clause without its number for ``"none"`` (the ablation).
    A chunk over ``max_input_tokens - special_tokens`` is a ``ChunkError``, never cut.
    """
    embed_texts = []
    for clause in procedure.clauses:
        if context == "title_section":
            embed_texts.append(f"{procedure.title}\n{clause.section_heading}\n{clause.body}")
        else:
            embed_texts.append(clause.body)
    limit = None if max_input_tokens is None else max_input_tokens - special_tokens
    counts = checked_counts(counter, embed_texts, limit, f"{procedure.code} clause")
    return [
        Chunk(
            doc_code=procedure.code,
            chunk_no=no,
            char_start=clause.char_start,
            char_end=clause.char_end,
            text=clause.text,
            embed_text=embed_texts[no],
            clause_ids=(clause.id,),
            n_tokens=counts[no],
        )
        for no, clause in enumerate(procedure.clauses)
    ]
