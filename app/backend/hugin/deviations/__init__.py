"""Candidate deviations (package 1.7, design note ``tech/candidates-v1.md``).

Stage 1: the clause typing (step A1) and the code checks over it (step A3).

- ``typing_format``: the file format, ``typing_format: 1`` (§2.1, §3): the event catalogue and
  one entry per clause, as frozen models, with the allowed sets taken from the case model and
  the grid parser.
- ``typing_loader``: ``load_typing`` and ``parse_typing`` check a file against the procedure
  corpus and return a ``ClauseTyping``; refusals name codes and ids, never text; untyped
  clauses are returned with a reason, not refused.
- ``review_table``: ``render_review_table``, the Markdown table the user reviews.
- ``wording``: the per-language word lists (negation, judgement stems, person words) and the
  lexical check of the tool's own words (§3, §5.4, §10).
- ``times``: times as the checks compare them (``When``, ``Minutes``), on the real time line.
- ``events``: the event matcher (§3): selectors, stems, the negation guard, linked facts as one
  occurrence; ``EventMatch`` is the seam for stage 2's tags.
- ``checks``: one check per clause kind (§4) and the episodes; structured items, no text.
- ``grid_adapters``: the grid kind over the parser's findings.
- ``statements``: the Polish templates of §6 and the screen of the typing's words.
- ``report``: what a run reports for the run record (§7), ids and counts only.
- ``propose``: ``propose_candidates``, the checks over one case model, through the gate.

The command, the run record and the store's append join in steps A4 and A5. Plain functions;
no orchestration library (decision 16).
"""

from hugin.deviations.events import CaseIndex, EventMatch, Occurrence, Occurrences
from hugin.deviations.propose import (
    COMPONENT,
    ChecksInputError,
    Proposal,
    StatementError,
    deviation_id,
    propose_candidates,
)
from hugin.deviations.report import (
    CandidateReport,
    ChecksReport,
    ClauseReport,
    EventReport,
    GridSourceReport,
)
from hugin.deviations.review_table import render_review_table
from hugin.deviations.statements import label_problems
from hugin.deviations.typing_format import (
    DEFAULT_HORIZON_MINUTES,
    FACT_KINDS,
    FACT_STATUSES,
    GRID_FINDINGS,
    MAX_MINUTES,
    TYPING_FILENAME,
    TYPING_FORMAT,
    ClauseEntry,
    Event,
    FactSelector,
    FrequencyBand,
    FrequencyEntry,
    GridEntry,
    IntervalEntry,
    NeedsReadingEntry,
    NotCheckableEntry,
    ObservationSelector,
    OrderEntry,
    PresenceEntry,
    ThresholdEntry,
    TypingFile,
    fold,
)
from hugin.deviations.typing_loader import (
    ClauseTyping,
    Refusal,
    RefusalCode,
    TypingError,
    UntypedReason,
    clause_text_sha256,
    load_typing,
    parse_typing,
)

__all__ = [
    "COMPONENT",
    "DEFAULT_HORIZON_MINUTES",
    "FACT_KINDS",
    "FACT_STATUSES",
    "GRID_FINDINGS",
    "MAX_MINUTES",
    "TYPING_FILENAME",
    "TYPING_FORMAT",
    "CandidateReport",
    "CaseIndex",
    "ChecksInputError",
    "ChecksReport",
    "ClauseEntry",
    "ClauseReport",
    "ClauseTyping",
    "Event",
    "EventMatch",
    "EventReport",
    "FactSelector",
    "FrequencyBand",
    "FrequencyEntry",
    "GridEntry",
    "GridSourceReport",
    "IntervalEntry",
    "NeedsReadingEntry",
    "NotCheckableEntry",
    "ObservationSelector",
    "Occurrence",
    "Occurrences",
    "OrderEntry",
    "PresenceEntry",
    "Proposal",
    "Refusal",
    "RefusalCode",
    "StatementError",
    "ThresholdEntry",
    "TypingError",
    "TypingFile",
    "UntypedReason",
    "clause_text_sha256",
    "deviation_id",
    "fold",
    "label_problems",
    "load_typing",
    "parse_typing",
    "propose_candidates",
    "render_review_table",
]
