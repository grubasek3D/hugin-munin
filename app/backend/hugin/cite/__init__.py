"""The citation checker (package 1.5, citation-checker-v1): every stored quote stands in its
source, code point for code point, on the text the loader gives today.

- ``checker``: span checks 1 to 5 and ``check_spans``, for any list of owned spans (the
  answer key of a case, read by the eval harness); checks 6 to 10 and ``check_stored``, for a
  case model ingest stored and the record of its run (``owned_spans`` lists its spans);
- ``report``: what a check returns and prints, codes, ids and counts only.

Pure functions over loaded objects: no I/O, nothing logged. The ``check-citations`` command
(``hugin.__main__``) reads the case, the stored case model and the run record, and prints the
report; ingest runs ``check_stored`` before its write (``hugin.ingest.run``).
"""

from hugin.cite.checker import (
    GridShape,
    OwnedSpan,
    SpanRole,
    check_spans,
    check_stored,
    grid_shape,
    owned_spans,
    version_notices,
)
from hugin.cite.report import (
    SPAN_CODES,
    STORED_CODES,
    CitationReport,
    FailureCode,
    InputName,
    InputResult,
    Notice,
    SpanCode,
    SpanFailure,
    StoredCode,
)

__all__ = [
    "SPAN_CODES",
    "STORED_CODES",
    "CitationReport",
    "FailureCode",
    "GridShape",
    "InputName",
    "InputResult",
    "Notice",
    "OwnedSpan",
    "SpanCode",
    "SpanFailure",
    "SpanRole",
    "StoredCode",
    "check_spans",
    "check_stored",
    "grid_shape",
    "owned_spans",
    "version_notices",
]
