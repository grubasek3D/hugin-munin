"""Ingest (package 1.4, design note ``tech/ingest-v1.md``): a case in, a case model out.

- ``answer``: the answer schema the model fills for one document (``DocumentFacts``, and
  ``CorrectedFacts`` for the correction call), the resolution of its references to spans of
  the source (``DocumentResolver``), the per-fact checks, the time rules, the failure codes
  and the correction message (step 5); ``RESOLVER`` names its version (``ingest-resolve-v3``:
  step IN11, and the correction round's identity rule).
- ``values``: IN11 (b), the value check of a statement's numbers against its citations.
- ``prompts``, ``budget``, ``document``: what the model reads, the context budget and the
  splitting, one document through the model (step 6).
- ``merge``: the same-event groups, their links and the chronology (step 7).
- ``run``, ``record``: the run, a case in and a case model stored, and its run record; the
  commands ``ingest`` and ``case-delete`` are in ``hugin.__main__`` (step 8).

Only ``answer`` is re-exported here; import the other modules by name.
"""

from hugin.ingest.answer import (
    CORRECTION_HEAD,
    DROP_CODES,
    FACT_CODES,
    MAX_FACTS,
    MAX_REFS,
    REASONS,
    REF_CODES,
    RESOLVER,
    TIME_CODES,
    VALUE_CODES,
    AnswerFact,
    CorrectedFact,
    CorrectedFacts,
    DocumentFacts,
    DocumentResolution,
    DocumentResolver,
    DropCode,
    FactCode,
    FactResolution,
    Provenance,
    ProvenanceKind,
    Ref,
    RefCode,
    RefFailure,
    Tally,
    TimeCode,
    TimeFailure,
    When,
    correction_message,
    fact_id,
)

__all__ = [
    "CORRECTION_HEAD",
    "DROP_CODES",
    "FACT_CODES",
    "MAX_FACTS",
    "MAX_REFS",
    "REASONS",
    "REF_CODES",
    "RESOLVER",
    "TIME_CODES",
    "VALUE_CODES",
    "AnswerFact",
    "CorrectedFact",
    "CorrectedFacts",
    "DocumentFacts",
    "DocumentResolution",
    "DocumentResolver",
    "DropCode",
    "FactCode",
    "FactResolution",
    "Provenance",
    "ProvenanceKind",
    "Ref",
    "RefCode",
    "RefFailure",
    "Tally",
    "TimeCode",
    "TimeFailure",
    "When",
    "correction_message",
    "fact_id",
]
