"""Candidate 2: Burr (apache-burr 0.43.0), the synthesis's shape D.2.

Plain async actions that call our own client, bound with ``.bind(llm=...)``; a pause is
``halt_before=["collect_answer"]``; a session resumes in any process through
``initialize_from(..., resume_at_next_action=True)``. State goes through a persister we
write over psycopg 3 into ``probe_burr_step`` (``migrations/burr.sql``): Burr saves after
every action, our role may only insert and select, and ``initialize()`` runs no DDL.

Two readers, for the state read-back probe:

- ``ours`` (D.2): the row holds ``State.get_all()`` as plain JSON and is read back as
  ``State(raw)``, so Burr never deserialises it;
- ``burr-serde``: what Burr's own persisters do (``b_asyncpg``, ``postgresql``): save
  ``state.serialize()``, load ``State.deserialize(raw)``, which dispatches on
  ``__burr_serde__`` tags.

No tracker is attached (nothing written to ``~/.burr``), and only ``when()`` and
``default`` conditions are used (``Condition.expr`` runs ``eval``).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Final

import probe_db
import scenario
from burr.core import Application, ApplicationBuilder, State, action, default, when
from burr.core.persistence import AsyncBaseStatePersister, PersistedStateData
from psycopg import AsyncConnection
from psycopg.types.json import Jsonb

NAME: Final = "burr"
LIBRARY_MODULES: Final = ("burr.core", "burr.core.persistence", "psycopg")
DISTRIBUTIONS: Final = ("apache-burr", "psycopg", "pydantic")
READERS: Final = ("ours", "burr-serde")

_SAVE: Final = (
    "insert into probe_burr_step (partition_key, app_id, sequence_id, position, status, state)"
    " values (%s, %s, %s, %s, %s, %s)"
)
_LAST: Final = (
    "select position, state, sequence_id, status, created_at from probe_burr_step"
    " where partition_key = %s and app_id = %s order by sequence_id desc, created_at desc"
    " limit 1"
)
_IDS: Final = "select distinct app_id from probe_burr_step where partition_key = %s"
PARTITION: Final = "synthetic-probe"


class PgPersister(AsyncBaseStatePersister):  # type: ignore[misc]
    """Burr state in our table, over our connection."""

    def __init__(self, conn: AsyncConnection[Any], reader: str) -> None:
        self.conn = conn
        self.reader = reader

    async def initialize(self) -> None:  # our migration owns the DDL
        return None

    async def is_initialized(self) -> bool:
        return True

    async def list_app_ids(self, partition_key: str, **kwargs: Any) -> list[str]:
        rows = await (await self.conn.execute(_IDS, (partition_key,))).fetchall()
        return [r[0] for r in rows]

    async def save(
        self,
        partition_key: str | None,
        app_id: str,
        sequence_id: int,
        position: str,
        state: State,
        status: str,
        **kwargs: Any,
    ) -> None:
        payload = state.serialize() if self.reader == "burr-serde" else state.get_all()
        await self.conn.execute(
            _SAVE, (partition_key, app_id, sequence_id, position, status, Jsonb(payload))
        )
        scenario.context().trace.event("persisted", position=position, sequence_id=sequence_id)

    async def load(
        self,
        partition_key: str,
        app_id: str | None,
        sequence_id: int | None = None,
        **kwargs: Any,
    ) -> PersistedStateData | None:
        row = await (await self.conn.execute(_LAST, (partition_key, app_id))).fetchone()
        if row is None:
            return None
        position, raw, seq, status, created = row
        state = State.deserialize(raw) if self.reader == "burr-serde" else State(raw)
        return {
            "partition_key": partition_key,
            "app_id": app_id or "",
            "sequence_id": seq,
            "position": position,
            "state": state,
            "created_at": created.isoformat(),
            "status": status,
        }


@action(reads=["whys", "missing", "asked"], writes=["question", "asked"])
async def ask(state: State, llm: scenario.ModelPort) -> State:
    q = await scenario.ask_step(llm, list(state["whys"]), list(state["missing"]))
    return state.update(question=q, asked=state["asked"] + 1)


@action(reads=["question"], writes=["whys", "question"])
async def collect_answer(state: State, answer: str) -> State:  # `answer` arrives via inputs=
    scenario.record_answer(state["question"], answer)
    return state.append(whys={"question": state["question"], "answer": answer}).update(
        question=None
    )


@action(reads=["whys", "probe_slot", "last_check"], writes=["missing", "last_check", "complete"])
async def check(state: State, llm: scenario.ModelPort) -> State:
    scenario.note_types(state["probe_slot"], state["last_check"])
    verdict = await scenario.check_step(llm, list(state["whys"]))
    return state.update(
        missing=verdict["missing"], last_check=verdict, complete=not verdict["missing"]
    )


@action(reads=[], writes=[])
async def done(state: State) -> State:
    return state


_HALT: Final = {"halt_before": ["collect_answer"], "halt_after": ["done"]}


class Engine:
    def __init__(self, conn: AsyncConnection[Any], env: scenario.EngineEnv) -> None:
        self.conn = conn
        self.env = env

    async def _app(self, sid: str) -> Application:
        persister = PgPersister(self.conn, self.env.reader)
        llm = self.env.llm
        return await (
            ApplicationBuilder()
            .with_actions(
                ask=ask.bind(llm=llm),
                collect_answer=collect_answer,
                check=check.bind(llm=llm),
                done=done,
            )
            .with_transitions(
                ("ask", "collect_answer"),
                ("collect_answer", "check"),
                ("check", "done", when(complete=True)),
                ("check", "ask", default),
            )
            .with_identifiers(partition_key=PARTITION, app_id=sid)
            .initialize_from(
                persister,
                resume_at_next_action=True,
                default_state={**scenario.initial_state(), "complete": False},
                default_entrypoint="ask",
            )
            .with_state_persister(persister)  # saves after every action
            .abuild()
        )

    @staticmethod
    def _where(app: Application) -> dict[str, Any]:
        nxt = app.get_next_action()
        if nxt is None:
            return scenario.outcome("done", None)
        if nxt.name == "collect_answer":
            return scenario.outcome("waiting", app.state["question"])
        return scenario.outcome("running", None)

    async def start(self, sid: str) -> dict[str, Any]:
        app = await self._app(sid)
        await app.arun(**_HALT)
        return self._where(app)

    async def answer(self, sid: str, text: str) -> dict[str, Any]:
        app = await self._app(sid)
        nxt = app.get_next_action()
        if nxt is None or nxt.name != "collect_answer":
            raise RuntimeError(f"session {sid} is not waiting for an answer")
        # The first action always runs (collect_answer with the answer); Burr then halts
        # before the next collect_answer, that is, after the next question has been asked.
        await app.arun(**_HALT, inputs={"answer": text})
        return self._where(app)

    async def resume(self, sid: str) -> dict[str, Any]:
        app = await self._app(sid)
        nxt = app.get_next_action()
        if nxt is not None and nxt.name not in ("collect_answer", "done"):
            await app.arun(**_HALT)
        return self._where(app)

    async def inspect(self, sid: str) -> dict[str, Any]:
        app = await self._app(sid)
        state = app.state
        where = self._where(app)
        return {
            **where,
            "next": getattr(app.get_next_action(), "name", None),
            "whys": list(state["whys"]),
            "asked": state["asked"],
            "sequence_id": app.sequence_id,
        }


@asynccontextmanager
async def engine(env: scenario.EngineEnv) -> AsyncIterator[Engine]:
    conn = await probe_db.connect(env.db, NAME, env.allow)
    try:
        yield Engine(conn, env)
    finally:
        await conn.close()
