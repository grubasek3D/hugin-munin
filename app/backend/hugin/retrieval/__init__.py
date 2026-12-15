"""Retrieval (package 1.6, design note ``tech/retrieval-v1.md``): procedures, chunkers, metrics.

- ``procedures``: the strict parser of ``testdata/procedures/ST-*.md`` into clauses with spans;
- ``chunks``: the ``Chunk`` model shared by both chunkers;
- ``chunk_clause``, ``chunk_fixed``: one chunk per clause; fixed-token windows;
- ``tokens``: the ``TokenCounter`` protocol, a fake for tests, the router-backed counter;
- ``metrics``: recall@k, MRR@k, the hit rule and the clause-level view (pure).

Everything here is a pure function of its inputs; nothing opens a network connection,
except ``RouterTokenCounter``, which counts through the embedding provider (a model call).

Not imported here, because they load ``psycopg`` through the store: ``store`` (Postgres),
``canaries`` (the agreement canaries), ``index`` (builds and re-index), ``search``
(``Retriever``), ``canary_check`` (the CPU/GPU agreement check), ``sheet`` and
``sheet_report`` (the retrieval sheet's runner and report) and ``commands`` (``python -m hugin
retrieval ...`` and ``retrieval-sheet``). ``queries`` (the sheet's queries and gold views)
reads the answer key through ``hugin.eval``. Import them by their module path.
"""

from hugin.retrieval.chunk_clause import clause_chunks
from hugin.retrieval.chunk_fixed import fixed_chunks
from hugin.retrieval.chunks import Chunk, ChunkError
from hugin.retrieval.procedures import (
    Clause,
    Procedure,
    ProcedureError,
    Section,
    load_procedures,
    parse_procedure,
)
from hugin.retrieval.tokens import RouterTokenCounter, TokenCounter, WhitespaceCounter

__all__ = [
    "Chunk",
    "ChunkError",
    "Clause",
    "Procedure",
    "ProcedureError",
    "RouterTokenCounter",
    "Section",
    "TokenCounter",
    "WhitespaceCounter",
    "clause_chunks",
    "fixed_chunks",
    "load_procedures",
    "parse_procedure",
]
