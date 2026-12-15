"""Ingest step 6: one document through the model (design note ``tech/ingest-v1.md`` §5, §6, §10;
§16 decisions 3, 6 and 8 of the step's brief: validate-or-retry for the shape, one
correction call for the rest, the budget counted on the rendering).

For each part of the document's plan (``hugin.ingest.budget``), in order:

1. **The document call** through the provider: the system message, the document block and
   the task (``hugin.ingest.prompts``), the answer schema ``DocumentFacts`` forced by the
   server and kept by the provider's validate-or-retry (``SCHEMA_RETRIES``, 2). The part is
   counted right before the call; a count that the plan made with the same text is reused.
2. **Resolve** every fact with W5's ``DocumentResolver``: field rules, V13, references and
   times (§4, §5.2).
3. **One correction call** when something failed (§5.3), in the same conversation: the
   answer as the model gave it, then ``correction_message``, answered as ``CorrectedFacts``.
   Its prompt is counted too; it may answer with what is left of the window, up to the
   document call's ``max_tokens``, and is skipped (``no_room``) below
   ``CORRECTION_MIN_TOKENS``. A correction call that fails (any ``LLMError``) leaves the first
   resolution as it was: its good facts stay, the failing ones are finalised by the outcome
   rules (a failed reference or time is dropped, a fact without a resolved reference or with
   a broken field rule is not stored). The skip and its reason are recorded. A corrected
   fact that is another fact (``hugin.ingest.answer.refusal``) is refused the same way: its
   first version stays and is finalised by those rules; refusals are counted and logged.
4. **After each call** the server's ``prompt_tokens`` is compared with the count (§6); a
   difference beyond the honesty margin is recorded and logged.

**Truncation** (§6): a document call cut by ``max_tokens`` (``LLMError`` ``truncated``) runs its
part again in two halves, at most ``MAX_HALVINGS`` (2) times, so a part becomes at most four;
a part that is one grid table, or one group of it, is halved between its lines
(``ingest-split-v2``); a part still truncated then, or one that cannot be halved (a single
line), fails the document.

**A document fails** (``DocumentFailure``) when a line or a table does not fit (``too_large``),
when a part stays truncated, or when a count or a document call raises ``LLMError`` (no
schema-valid answer after the retries, a transport or server error). The outcome then holds
the parts read so far and every call id; what happens to the case is the run's (user,
2026-10-27: nothing is stored). ``EgressBlocked`` and a call-log failure are not caught: they
stop the run.

**Call ids** (user decision P10): the outcome lists every model call made for the document in
the order made, the counts (``tokenize``, from the budget) and every attempt of each chat
call, failed ones included (``LLMError.call_ids``), so the run's record names each call.

The facts of the parts are concatenated in order (parts do not overlap, §7.1) and numbered
``f.<prefix>.<nnn>`` (§8). The outcome keeps the model's answers in memory for the case
model; its ``repr`` and the log lines hold ids, numbers and codes only.
"""

import logging
from collections import Counter, deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Final, Literal, Self

from hugin.case.manifest import Source
from hugin.case.model import Fact
from hugin.case.values import ProducedBy
from hugin.grid.render import GridRendering
from hugin.grid.result import GridResult
from hugin.ingest.answer import (
    CorrectedFacts,
    DocumentFacts,
    DocumentResolution,
    DocumentResolver,
    FactResolution,
    Tally,
    correction_message,
    fact_id,
)
from hugin.ingest.budget import (
    MESSAGE_MARGIN,
    SCHEMA_WORDS,
    Budget,
    Count,
    TooLargeError,
    halve,
    split,
    within_honesty,
)
from hugin.ingest.prompts import DocumentText, Piece, correction_messages, document_messages
from hugin.provider import ChatMessage, ChatRequest, ChatResponse, LLMError, LLMErrorKind

logger = logging.getLogger(__name__)

TEMPERATURE: Final = 0.3  # the probe's (ingest-v1 §12)
SCHEMA_RETRIES: Final = 2
MAX_HALVINGS: Final = 2
CORRECTION_MIN_TOKENS: Final = 1024

type FailureCode = Literal["too_large"] | LLMErrorKind
type CorrectionSkip = Literal["no_room"] | LLMErrorKind


@dataclass(frozen=True, slots=True)
class Document:
    """A source ready to be read: what the model reads and how its answer is resolved."""

    text: DocumentText
    resolver: DocumentResolver

    @classmethod
    def prose(cls, source: Source, timezone: str) -> Self:
        return cls(DocumentText.prose(source), DocumentResolver.prose(source, timezone))

    @classmethod
    def grid(
        cls, source: Source, result: GridResult, rendering: GridRendering, timezone: str
    ) -> Self:
        return cls(
            DocumentText.grid_of(source, rendering),
            DocumentResolver.grid(source, result, rendering, timezone),
        )

    @property
    def source_id(self) -> str:
        return self.text.source_id


@dataclass(frozen=True, slots=True)
class CallRecord:
    """One chat request for the run record: call ids (the attempts of validate-or-retry, in
    order), the prompt tokens counted before it (the texts, without margins) and whether that
    was an estimate, the answer limit, the server's usage over all attempts, the latency.
    ``honest``: the usage agrees with the count; None when not compared (an estimate, several
    attempts, no usage)."""

    call_ids: tuple[str, ...]
    counted: int
    estimated: bool
    max_tokens: int
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_ms: int
    honest: bool | None


@dataclass(frozen=True, slots=True)
class PartOutcome:
    """One part read: its place (``index`` of ``total`` when it was sent; the source lines;
    how often it was halved), its tokens, its calls, and the final resolution of its facts.
    ``correction_skipped`` says why a correction that was due was not made."""

    index: int
    total: int
    first_line: int
    last_line: int
    halvings: int
    tokens: Count
    call: CallRecord
    resolution: DocumentResolution
    correction: CallRecord | None = None
    correction_skipped: CorrectionSkip | None = None


@dataclass(frozen=True, slots=True)
class DocumentFailure:
    """Why a document gave no facts. ``part``: the part being read (none before the plan);
    ``call_id``: the failed call, when there was one (its earlier attempts stand before it in
    ``DocumentOutcome.call_ids``); for ``too_large``, ``what`` and the source lines."""

    code: FailureCode
    stage: Literal["plan", "count", "document"]
    part: int | None = None
    call_id: str | None = None
    what: Literal["line", "table"] | None = None
    first_line: int | None = None
    last_line: int | None = None


@dataclass(frozen=True, slots=True)
class DocumentOutcome:
    """A document read, or failed. ``call_ids``: every model call made for it, in the order
    made: its counts (``tokenize``) and its chat calls, every attempt, the truncated and
    failed ones included. A count the run's budget kept from an earlier document is not made
    again, so it is listed only there."""

    source_id: str
    rendering: str
    parts: tuple[PartOutcome, ...]
    call_ids: tuple[str, ...]
    failure: DocumentFailure | None = None
    truncations: int = 0

    @property
    def ok(self) -> bool:
        return self.failure is None

    @property
    def kept(self) -> tuple[tuple[str, FactResolution], ...]:
        """The facts to store, with their ids, in extraction order over the parts; none when
        the document failed."""
        if not self.ok:
            return ()
        facts = [resolution for part in self.parts for resolution in part.resolution.kept]
        return tuple(
            (fact_id(self.source_id, number), resolution)
            for number, resolution in enumerate(facts, start=1)
        )

    def facts(self, produced_by: ProducedBy) -> tuple[Fact, ...]:
        """The case-model facts, new proposals (§8)."""
        return tuple(resolution.to_fact(fid, produced_by) for fid, resolution in self.kept)

    def tally(self) -> Tally:
        """The parts' tallies, summed."""
        return sum_tallies(part.resolution.tally() for part in self.parts)


async def read_document(document: Document, budget: Budget) -> DocumentOutcome:
    """Read one document through ``budget.provider`` (§5, §6). Never raises for a document
    that fails; see ``DocumentOutcome.failure``."""
    return await _Reader(document, budget).run()


class _Reader:
    def __init__(self, document: Document, budget: Budget) -> None:
        self.document = document
        self.text = document.text
        self.budget = budget
        self.provider = budget.provider
        self.parts: list[PartOutcome] = []
        self.calls: list[str] = []
        self.truncations = 0
        # The budget's count calls up to here belong to earlier documents of the run.
        self._counts_taken = len(budget.call_ids)

    def _add_calls(self, chat_ids: Iterable[str] = ()) -> None:
        """Add the calls made since the last time, in the order made: the budget's counts,
        which come before the chat call they budget, then that call's ``chat_ids``."""
        counts = self.budget.call_ids
        self.calls.extend(counts[self._counts_taken :])
        self._counts_taken = len(counts)
        self.calls.extend(chat_ids)

    def outcome(self, failure: DocumentFailure | None = None) -> DocumentOutcome:
        self._add_calls()
        return DocumentOutcome(
            source_id=self.text.source_id,
            rendering=self.text.rendering,
            parts=tuple(self.parts),
            call_ids=tuple(self.calls),
            failure=failure,
            truncations=self.truncations,
        )

    def failed(self, failure: DocumentFailure) -> DocumentOutcome:
        logger.warning(
            "ingest %s: document failed, %s at %s (part %s, call %s)",
            self.text.source_id,
            failure.code,
            failure.stage,
            failure.part,
            failure.call_id,
        )
        return self.outcome(failure)

    async def run(self) -> DocumentOutcome:
        text, budget = self.text, self.budget
        try:
            fixed = await budget.fixed(grid=text.grid)
            room = budget.room(fixed)
            plan = await budget.plan(text, room)
        except TooLargeError as exc:
            return self.failed(_too_large(exc, None))
        except LLMError as exc:
            return self.failed(DocumentFailure(exc.kind, "count", call_id=exc.call_id))
        queue: deque[tuple[Piece, int]] = deque((piece, 0) for piece in plan)
        while queue:
            failure = await self._next(queue, fixed, room)
            if failure is not None:
                return self.failed(failure)
        return self.outcome()

    async def _next(
        self, queue: deque[tuple[Piece, int]], fixed: Count, room: int
    ) -> DocumentFailure | None:
        """Read the first part of the queue; cut it, or halve it after a truncation, by
        putting its pieces back at the front."""
        piece, halvings = queue.popleft()
        index = len(self.parts) + 1
        total = index + len(queue)
        prepared = await self._prepare(queue, piece, halvings, (index, total), room)
        if not isinstance(prepared, tuple):
            return prepared
        body, tokens = prepared
        messages = document_messages(body, grid=self.text.grid)
        request = ChatRequest(
            messages=messages,
            response_schema=DocumentFacts,
            max_tokens=self.budget.max_tokens,
            temperature=TEMPERATURE,
            max_retries=SCHEMA_RETRIES,
        )
        try:
            response = await self.provider.complete(request)
        except LLMError as exc:
            return self._failed_call(queue, exc, piece, halvings, (index, total))
        self._add_calls(response.call_ids)
        call = self._record(response, fixed + tokens, self.budget.max_tokens, index)
        first = self.document.resolver.resolve(response.parsed_as(DocumentFacts))
        final, correction, skipped = await self._correct(messages, response, first, tokens)
        first_line, last_line = self.text.source_lines(piece)
        self.parts.append(
            PartOutcome(
                index=index,
                total=total,
                first_line=first_line,
                last_line=last_line,
                halvings=halvings,
                tokens=tokens,
                call=call,
                resolution=final,
                correction=correction,
                correction_skipped=skipped,
            )
        )
        return None

    async def _prepare(
        self,
        queue: deque[tuple[Piece, int]],
        piece: Piece,
        halvings: int,
        place: tuple[int, int],
        room: int,
    ) -> tuple[str, Count] | DocumentFailure | None:
        """The part's block and its count, right before the call; None when the part no
        longer fits (renumbered after a halving) and its pieces went back on the queue."""
        index, total = place
        text, budget = self.text, self.budget
        try:
            ratio = await budget.overflow(text, piece, index, total, room)
            if ratio is not None:
                pieces = split(text, piece, room, ratio)
                queue.extendleft((p, halvings) for p in reversed(pieces))
                return None
            body = text.part(piece, index, total)
            return body, await budget.count(body)
        except TooLargeError as exc:
            return _too_large(exc, index)
        except LLMError as exc:
            return DocumentFailure(exc.kind, "count", index, exc.call_id)

    def _failed_call(
        self,
        queue: deque[tuple[Piece, int]],
        exc: LLMError,
        piece: Piece,
        halvings: int,
        place: tuple[int, int],
    ) -> DocumentFailure | None:
        """A document call that raised: a truncated part goes back as two halves while it
        may; anything else fails the document."""
        index, total = place
        self._add_calls(exc.call_ids)
        if exc.kind != "truncated":
            return DocumentFailure(exc.kind, "document", index, exc.call_id)
        self.truncations += 1
        halves = halve(self.text, piece, tables=True) if halvings < MAX_HALVINGS else None
        if halves is None:
            return DocumentFailure("truncated", "document", index, exc.call_id)
        logger.info(
            "ingest %s: part %d of %d truncated, read again in two halves",
            self.text.source_id,
            index,
            total,
        )
        queue.extendleft((half, halvings + 1) for half in reversed(halves))
        return None

    async def _correct(
        self,
        messages: tuple[ChatMessage, ...],
        response: ChatResponse,
        first: DocumentResolution,
        tokens: Count,
    ) -> tuple[DocumentResolution, CallRecord | None, CorrectionSkip | None]:
        """The one correction call (§5.3), when anything failed."""
        message = correction_message(first)
        if message is None:
            return first, None, None
        budget = self.budget
        try:
            fixed = await budget.fixed(grid=self.text.grid, schema=CorrectedFacts)
            added = await budget.count(f"{response.text}\n\n{message}")
        except LLMError as exc:
            return first, None, exc.kind
        counted = fixed + tokens + added
        room = budget.window - counted.tokens - SCHEMA_WORDS - MESSAGE_MARGIN * 4
        max_tokens = min(budget.max_tokens, room)
        index = len(self.parts) + 1
        if max_tokens < CORRECTION_MIN_TOKENS:
            logger.info("ingest %s: part %d, no room for a correction", self.text.source_id, index)
            return first, None, "no_room"
        request = ChatRequest(
            messages=correction_messages(messages, response.text, message),
            response_schema=CorrectedFacts,
            max_tokens=max_tokens,
            temperature=TEMPERATURE,
            max_retries=SCHEMA_RETRIES,
        )
        try:
            corrected = await self.provider.complete(request)
        except LLMError as exc:
            self._add_calls(exc.call_ids)
            logger.warning(
                "ingest %s: part %d, correction call failed (%s, call %s)",
                self.text.source_id,
                index,
                exc.kind,
                exc.call_id,
            )
            return first, None, exc.kind
        self._add_calls(corrected.call_ids)
        record = self._record(corrected, counted, max_tokens, index)
        final = self.document.resolver.correct(first, corrected.parsed_as(CorrectedFacts))
        if final.refused:
            logger.info(
                "ingest %s: part %d, %d corrected facts refused as other facts (call %s)",
                self.text.source_id,
                index,
                len(final.refused),
                corrected.call_id,
            )
        return final, record, None

    def _record(
        self, response: ChatResponse, counted: Count, max_tokens: int, index: int
    ) -> CallRecord:
        used = response.prompt_tokens
        compared = not counted.estimated and len(response.call_ids) == 1 and used is not None
        honest = within_honesty(counted.tokens, used) if compared and used is not None else None
        if honest is False:
            logger.warning(
                "ingest %s: part %d, the server counted %s prompt tokens, ingest %d (call %s)",
                self.text.source_id,
                index,
                used,
                counted.tokens,
                response.call_id,
            )
        return CallRecord(
            call_ids=response.call_ids,
            counted=counted.tokens,
            estimated=counted.estimated,
            max_tokens=max_tokens,
            prompt_tokens=used,
            completion_tokens=response.completion_tokens,
            latency_ms=response.latency_ms,
            honest=honest,
        )


def _too_large(exc: TooLargeError, part: int | None) -> DocumentFailure:
    return DocumentFailure(
        "too_large", "plan", part, what=exc.what, first_line=exc.first, last_line=exc.last
    )


def sum_tallies(tallies: Iterable[Tally]) -> Tally:
    """Counts of several resolutions added up (the parts of one document)."""
    items = list(tallies)

    def added(name: str) -> Mapping[str, int]:
        total: Counter[str] = Counter()
        for tally in items:
            total.update(getattr(tally, name))
        return dict(sorted(total.items()))

    return Tally(
        facts=sum(t.facts for t in items),
        kept=sum(t.kept for t in items),
        facts_dropped=added("facts_dropped"),
        references_dropped=added("references_dropped"),
        times_dropped=added("times_dropped"),
        lines_corrected=sum(t.lines_corrected for t in items),
        quotes_ignored=sum(t.quotes_ignored for t in items),
        corrections_ignored=sum(t.corrections_ignored for t in items),
        times_replaced=added("times_replaced"),
        quotes_located=sum(t.quotes_located for t in items),
        quotes_unlocated=added("quotes_unlocated"),
        values_checked=sum(t.values_checked for t in items),
        units_unchecked=sum(t.units_unchecked for t in items),
        corrections_refused=added("corrections_refused"),
    )
