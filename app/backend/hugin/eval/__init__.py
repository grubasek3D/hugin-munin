"""Evaluation against a case's answer key (design note ``tech/retrieval-v1.md`` section 7.5).

- ``key``: the reader of ``testdata/cases/<case-id>/key/key.yaml`` (key format 2), for what the
  retrieval sheet and score sheet v1 need.
- ``score``, ``score_sheet``: score sheet v1 (package 1.8), what a stored case model found of
  its key; the pure part and the command ``python -m hugin score-sheet`` with its files.
  Import them by their module path: they load the ingest stack.

The case loader never opens ``key/`` (V14): a key that leaked into the input would make every
score meaningless. This package is the only code that reads a key, and nothing on the
assistant's path imports it.
"""

from hugin.eval.key import (
    CaseKey,
    KeyCitation,
    KeyDefect,
    KeyDeviation,
    KeyExtra,
    KeyFact,
    KeyReadError,
    key_path,
    read_key,
)

__all__ = [
    "CaseKey",
    "KeyCitation",
    "KeyDefect",
    "KeyDeviation",
    "KeyExtra",
    "KeyFact",
    "KeyReadError",
    "key_path",
    "read_key",
]
