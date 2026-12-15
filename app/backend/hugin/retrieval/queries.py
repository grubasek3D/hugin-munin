"""The retrieval sheet's queries and their gold clauses (design note ``tech/retrieval-v1.md`` 7.1).

A query provider is one function that returns ``SheetQuery`` items; swapping the source of the
queries (the statements of facts extracted by ingest, matched to the key by package 1.8) is
one more such function. Two exist:

- ``key_queries``: the answer key's statements. Set ``fact``: each fact with ``clause_refs``,
  gold any of them. Set ``deviation``: each planted deviation; strict gold its ``clause_id``,
  lenient gold that clause or any of ``also_acceptable``. The key's statements were written by
  the case author, who also wrote the procedures, so their wording overlaps the clauses more
  than a pipeline's would: the oracle caveat, the numbers are an upper bound.
- ``paraphrase_queries``: ``testdata/retrieval/paraphrases.yaml``, written from the procedures
  alone by another model than the case author (decision 2026-10-27). Its hard negatives name a
  near clause (``confusable_with``) that must not outrank the gold.

Gold views (``gold_of``): ``strict``; ``lenient`` (deviations only, ``LENIENT_SETS``);
``no_st_pr_09``, the strict gold without the clauses of ``ST-PR-09`` (the documentation
procedure; decision 2026-10-27: the sheet reports with and without it). A query left without
gold in a view is not scored in it. The corpus and the ranking stay as they are.

A query text is case-derived (``data-handling.md``): it goes to the embedder, and so to the
call log, and nowhere else. ``SheetQuery`` keeps it out of its ``repr``; reports name a query
by its id (``f.017``, ``dev.03``, ``p-01``).
"""

import os
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from hugin.eval.key import CaseKey

type QuerySet = Literal["fact", "deviation", "paraphrase"]
type GoldView = Literal["strict", "lenient", "no_st_pr_09"]

QUERY_SETS: Final[tuple[QuerySet, ...]] = ("fact", "deviation", "paraphrase")
GOLD_VIEWS: Final[tuple[GoldView, ...]] = ("strict", "lenient", "no_st_pr_09")
# Only deviations have clauses that are also acceptable; elsewhere lenient is strict.
LENIENT_SETS: Final[frozenset[QuerySet]] = frozenset({"deviation"})
EXCLUDED_PROCEDURE: Final = "ST-PR-09"
# The paraphrase file is a few kilobytes; the cap stops a runaway file.
MAX_PARAPHRASE_BYTES: Final = 256 * 1024


class QueryError(ValueError):
    """The queries cannot be built. Names a file, a query id or a clause id, never a text."""


@dataclass(frozen=True, slots=True)
class SheetQuery:
    """One query: its id, set, kind (a fact's kind, a deviation's category, ``paraphrase`` or
    ``hard_negative``), gold clause ids, and the text to embed (never shown)."""

    id: str
    query_set: QuerySet
    kind: str
    gold: tuple[str, ...]
    text: str = field(repr=False)
    lenient: tuple[str, ...] = ()
    confusable_with: str | None = None

    def __post_init__(self) -> None:
        if not self.gold:
            raise QueryError(f"{self.id}: no gold clause")
        if not self.lenient:
            object.__setattr__(self, "lenient", self.gold)
        if not set(self.gold) <= set(self.lenient):
            raise QueryError(f"{self.id}: the lenient gold must hold the strict gold")


def views_of(query_set: QuerySet) -> tuple[GoldView, ...]:
    """The gold views a set is scored in."""
    if query_set in LENIENT_SETS:
        return GOLD_VIEWS
    return tuple(view for view in GOLD_VIEWS if view != "lenient")


def gold_of(query: SheetQuery, view: GoldView) -> tuple[str, ...]:
    """The query's gold clause ids in ``view``; empty when the view leaves it unscored."""
    match view:
        case "strict":
            return query.gold
        case "lenient":
            return query.lenient
        case "no_st_pr_09":
            prefix = f"{EXCLUDED_PROCEDURE}."
            return tuple(clause for clause in query.gold if not clause.startswith(prefix))


# --- Providers -------------------------------------------------------------------------------


def key_queries(key: CaseKey) -> list[SheetQuery]:
    """The ``fact`` set (facts with ``clause_refs``) then the ``deviation`` set, in key order."""
    facts = [
        SheetQuery(
            id=fact.id,
            query_set="fact",
            kind=fact.kind,
            gold=fact.clause_refs,
            text=fact.statement_pl,
        )
        for fact in key.facts
        if fact.clause_refs
    ]
    deviations = [
        SheetQuery(
            id=deviation.id,
            query_set="deviation",
            kind=deviation.category,
            gold=(deviation.clause_id,),
            lenient=_unique((deviation.clause_id, *deviation.also_acceptable)),
            text=deviation.statement_pl,
        )
        for deviation in key.deviations
    ]
    return facts + deviations


class _Paraphrase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    id: str = Field(pattern=r"^[pn]-\d+$")
    kind: Literal["paraphrase", "hard_negative"]
    text: str = Field(min_length=1, repr=False)
    gold: tuple[str, ...] = Field(min_length=1)
    confusable_with: str | None = None


class _ParaphraseFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    queries: tuple[_Paraphrase, ...] = Field(min_length=1)


def paraphrase_queries(path: Path) -> list[SheetQuery]:
    """The ``paraphrase`` set, in file order. A hard negative must name ``confusable_with``,
    a paraphrase must not."""
    name = path.name
    raw = _read_small(path, MAX_PARAPHRASE_BYTES)
    try:
        data = yaml.safe_load(raw.decode("utf-8"))
        parsed = _ParaphraseFile.model_validate(data)
    except (UnicodeDecodeError, yaml.YAMLError, RecursionError) as exc:
        raise QueryError(f"{name}: not UTF-8 YAML ({type(exc).__name__})") from exc
    except ValidationError as exc:
        where = "; ".join(
            f"{'.'.join(str(part)[:32] for part in error['loc'])}: {error['msg'][:120]}"
            for error in exc.errors(include_input=False, include_url=False)
        )
        raise QueryError(f"{name}: {where}") from exc
    queries = []
    for item in parsed.queries:
        if (item.kind == "hard_negative") != (item.confusable_with is not None):
            raise QueryError(f"{name}: {item.id}: confusable_with is for hard negatives only")
        queries.append(
            SheetQuery(
                id=item.id,
                query_set="paraphrase",
                kind=item.kind,
                gold=_unique(item.gold),
                text=item.text,
                confusable_with=item.confusable_with,
            )
        )
    return queries


def check_gold(queries: Sequence[SheetQuery], clause_ids: Mapping[str, object]) -> None:
    """Refuse repeated query ids and any gold or confusable clause the corpus does not have
    (``clause_ids``: the parsed procedures' clauses by id)."""
    seen: set[str] = set()
    for query in queries:
        if query.id in seen:
            raise QueryError(f"query id {query.id} repeats")
        seen.add(query.id)
        named = [*query.lenient, *([query.confusable_with] if query.confusable_with else [])]
        if missing := [clause for clause in named if clause not in clause_ids]:
            raise QueryError(f"{query.id}: clause {missing[0]} is not in the procedures")
        if query.confusable_with in query.lenient:
            raise QueryError(f"{query.id}: the confusable clause is also gold")


def _unique(ids: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(ids))


def _read_small(path: Path, limit: int) -> bytes:
    """A regular file of at most ``limit`` bytes, opened without following a symbolic link."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as exc:
        raise QueryError(f"{path.name}: {exc.strerror or 'cannot be opened'}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise QueryError(f"{path.name}: not a regular file")
        parts: list[bytes] = []
        size = 0
        while part := os.read(fd, 64 * 1024):
            size += len(part)
            if size > limit:
                raise QueryError(f"{path.name}: larger than {limit} bytes")
            parts.append(part)
    finally:
        os.close(fd)
    return b"".join(parts)
