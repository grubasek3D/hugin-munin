"""Candidate 1: plain Python, the synthesis's shape D.1.

One row per session in ``probe_session`` and an append-only ``probe_event`` beside it,
both made by ``migrations/plain.sql``. A step is ``async (state, llm) -> Outcome``; its result,
its events and the move to the next step are one transaction. ``waiting`` is an ordinary
status, so any process can resume a session; a step whose result was not committed runs
again after a crash (at least once). State is JSONB read back into our own pydantic types:
no type is ever chosen from stored data.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Final, Literal

import probe_db
import scenario
from psycopg import AsyncConnection
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict

NAME: Final = "plain"
LIBRARY_MODULES: Final = ("psycopg", "pydantic")
DISTRIBUTIONS: Final = ("psycopg", "psycopg-binary", "pydantic")
READERS: Final = ("ours",)

type Status = Literal["running", "waiting", "done", "failed"]


class Why(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    question: str
    answer: str


class FiveWhyState(BaseModel):
    """Read back as this type; no type is named in the row."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    whys: tuple[Why, ...] = ()
    question: str | None = None
    missing: tuple[str, ...] = ()
    last_check: dict[str, Any] | None = None
    probe_slot: tuple[str, ...] = ()
    asked: int = 0


@dataclass(frozen=True, slots=True)
class Outcome:
    state: FiveWhyState
    step: str
    status: Status = "running"
    events: tuple[tuple[str, dict[str, Any]], ...] = ()


class StaleSessionError(Exception):
    """Another process moved the session on, or the answer is for an old question."""


def _whys(s: FiveWhyState) -> list[dict[str, str]]:
    return [w.model_dump() for w in s.whys]


async def ask(s: FiveWhyState, llm: scenario.ModelPort) -> Outcome:
    q = await scenario.ask_step(llm, _whys(s), list(s.missing))
    return Outcome(
        s.model_copy(update={"question": q, "asked": s.asked + 1}),
        step="check",
        status="waiting",
        events=(("question", {"text": q}),),
    )


async def check(s: FiveWhyState, llm: scenario.ModelPort) -> Outcome:
    scenario.note_types(list(s.probe_slot), s.last_check)
    verdict = await scenario.check_step(llm, _whys(s))
    missing = tuple(verdict["missing"])
    return Outcome(
        s.model_copy(update={"missing": missing, "last_check": verdict}),
        step="ask" if missing else "end",
        status="running" if missing else "done",
        events=(("check", {"missing": list(missing)}),),
    )


STEPS: Final[dict[str, Callable[[FiveWhyState, scenario.ModelPort], Awaitable[Outcome]]]] = {
    "ask": ask,
    "check": check,
}

_CREATE: Final = (
    "insert into probe_session (id, status, step, state) values (%s, 'running', 'ask', %s)"
)
_LOAD: Final = "select status, step, state, version from probe_session where id = %s"
_LOCK: Final = "select status, step, state, version from probe_session where id = %s for update"
_MOVE: Final = (
    "update probe_session set status = %s, step = %s, state = %s,"
    " version = version + 1, updated_at = now() where id = %s and version = %s"
)
_EVENT: Final = (
    "insert into probe_event (session_id, seq, kind, payload)"
    " select %s, coalesce(max(seq), 0) + 1, %s, %s from probe_event where session_id = %s"
)
_EVENTS: Final = "select kind, count(*) from probe_event where session_id = %s group by kind"


class Engine:
    def __init__(self, conn: AsyncConnection[Any], llm: scenario.ModelPort) -> None:
        self.conn = conn
        self.llm = llm

    async def _row(self, sid: str) -> tuple[Status, str, Any, int]:
        row = await (await self.conn.execute(_LOAD, (sid,))).fetchone()
        if row is None:
            raise StaleSessionError(sid)
        return row[0], row[1], row[2], row[3]

    async def advance(self, sid: str) -> dict[str, Any]:
        """Run steps until the session waits for the user or ends. Safe after a restart."""
        while True:
            status, step, raw, version = await self._row(sid)
            if status != "running":
                return scenario.outcome(status, FiveWhyState.model_validate(raw).question)
            state = FiveWhyState.model_validate(raw)
            out = await STEPS[step](state, self.llm)  # outside a transaction
            async with self.conn.transaction():  # result, events and move: all or none
                cur = await self.conn.execute(
                    _MOVE,
                    (out.status, out.step, Jsonb(out.state.model_dump(mode="json")), sid, version),
                )
                if cur.rowcount != 1:
                    raise StaleSessionError(sid)
                for kind, payload in out.events:
                    await self.conn.execute(_EVENT, (sid, kind, Jsonb(payload), sid))

    async def start(self, sid: str) -> dict[str, Any]:
        first = FiveWhyState.model_validate(scenario.initial_state())
        await self.conn.execute(_CREATE, (sid, Jsonb(first.model_dump(mode="json"))))
        return await self.advance(sid)

    async def answer(self, sid: str, text: str) -> dict[str, Any]:
        _, _, _, shown = await self._row(sid)  # the version the user's screen showed
        async with self.conn.transaction():
            row = await (await self.conn.execute(_LOCK, (sid,))).fetchone()
            if row is None:
                raise StaleSessionError(sid)
            status, step, raw, current = row
            if status != "waiting" or current != shown:  # a double submit or an old question
                raise StaleSessionError(sid)
            s = FiveWhyState.model_validate(raw)
            scenario.record_answer(s.question, text)
            s = s.model_copy(
                update={
                    "question": None,
                    "whys": (*s.whys, Why(question=s.question or "", answer=text)),
                }
            )
            await self.conn.execute(
                _MOVE, ("running", step, Jsonb(s.model_dump(mode="json")), sid, current)
            )
            await self.conn.execute(_EVENT, (sid, "answer", Jsonb({"text": text}), sid))
        return await self.advance(sid)

    async def resume(self, sid: str) -> dict[str, Any]:
        """At start-up: finish the step a crash interrupted (recover() of D.1, one session)."""
        return await self.advance(sid)

    async def inspect(self, sid: str) -> dict[str, Any]:
        status, step, raw, version = await self._row(sid)
        s = FiveWhyState.model_validate(raw)
        rows = await (await self.conn.execute(_EVENTS, (sid,))).fetchall()
        return {
            "status": status,
            "next": step,
            "question": s.question,
            "whys": _whys(s),
            "asked": s.asked,
            "version": version,
            "events": dict(rows),
        }


@asynccontextmanager
async def engine(env: scenario.EngineEnv) -> AsyncIterator[Engine]:
    conn = await probe_db.connect(env.db, NAME, env.allow)
    try:
        yield Engine(conn, env.llm)
    finally:
        await conn.close()
