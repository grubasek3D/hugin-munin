"""Candidate 3: LlamaIndex Workflows (llama-index-workflows 2.26.1), shape D.3 made durable.

Steps are async methods of a ``Workflow`` typed by event classes; model calls sit in steps of
their own (``wait_for_event`` would replay a step's code up to the waiter). A pause is the
documented one: on ``Asked`` (an ``InputRequiredEvent``) snapshot ``ctx.to_dict()`` into our
table, then ``cancel_run()``; resume with ``Context.from_dict`` and ``send_event``. To
survive a crash the run is snapshotted as it goes, the library's documented checkpoint loop
(``stream_events(expose_internal=True)`` and ``StepStateChanged``): there is no built-in
checkpointer. Rows go to ``probe_snapshot`` (``migrations/llamaindex.sql``, insert and
select only). ``timeout=None``: the default 45 s counts across resumes since 2.25.

Two readers, for the state read-back probe: ``allowlist``, the D.3 shape, a
``JsonSerializer(allowed_types=[...])`` passed to the workflow, ``to_dict`` and
``from_dict``; ``default``, ``JsonSerializer()``, which resolves any class named in the
data by import.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Final

import probe_db
import scenario
from psycopg import AsyncConnection
from psycopg.types.json import Jsonb
from workflows import Context, Workflow, step
from workflows.context.serializers import JsonSerializer
from workflows.events import (
    Event,
    HumanResponseEvent,
    InputRequiredEvent,
    StartEvent,
    StepState,
    StepStateChanged,
    StopEvent,
)
from workflows.handler import WorkflowHandler

NAME: Final = "llamaindex"
LIBRARY_MODULES: Final = ("workflows", "workflows.context.serializers", "psycopg")
DISTRIBUTIONS: Final = (
    "llama-index-workflows",
    "llama-index-instrumentation",
    "pydantic",
    "psycopg",
)
READERS: Final = ("allowlist", "default")


class Asked(InputRequiredEvent):
    question: str


class Answered(HumanResponseEvent):
    answer: str


class Checked(Event):
    missing: list[str]


def serializer(reader: str) -> JsonSerializer:
    if reader == "default":
        return JsonSerializer()
    # Only these classes are rebuilt from a name; the default imports any name in the data.
    return JsonSerializer(allowed_types=[Asked, Answered, Checked])


class FiveWhy(Workflow):
    def __init__(self, llm: scenario.ModelPort, serde: JsonSerializer) -> None:
        super().__init__(timeout=None, serializer=serde)
        self.llm = llm

    @step
    async def begin(self, ctx: Context, ev: StartEvent) -> Checked:
        for key, value in scenario.initial_state().items():
            await ctx.store.set(key, value)
        return Checked(missing=["start"])

    @step
    async def ask(self, ctx: Context, ev: Checked) -> Asked | StopEvent:
        whys = await ctx.store.get("whys")
        if not ev.missing:
            await ctx.store.set("status", "done")
            return StopEvent(result=whys)
        q = await scenario.ask_step(self.llm, whys, ev.missing)
        await ctx.store.set("question", q)
        await ctx.store.set("asked", int(await ctx.store.get("asked", default=0)) + 1)
        return Asked(question=q)

    @step
    async def check(self, ctx: Context, ev: Answered) -> Checked:
        # A step caught mid-way by a snapshot is rewound and runs again from the top, but
        # what it wrote to the store stays: so it reads first and writes only at its end.
        question = await ctx.store.get("question")
        scenario.record_answer(question, ev.answer)
        whys = [*await ctx.store.get("whys"), {"question": question, "answer": ev.answer}]
        scenario.note_types(
            await ctx.store.get("probe_slot", default=None),
            await ctx.store.get("last_check", default=None),
        )
        verdict = await scenario.check_step(self.llm, whys)
        await ctx.store.set("whys", whys)
        await ctx.store.set("question", None)
        await ctx.store.set("last_check", verdict)
        await ctx.store.set("missing", verdict["missing"])
        return Checked(missing=verdict["missing"])


_SAVE: Final = (
    "insert into probe_snapshot (session_id, seq, status, snapshot)"
    " values (%s, coalesce((select max(seq) from probe_snapshot where session_id = %s), 0) + 1,"
    " %s, %s)"
)
_LAST: Final = (
    "select seq, status, snapshot from probe_snapshot where session_id = %s"
    " order by seq desc limit 1"
)


class Engine:
    def __init__(self, conn: AsyncConnection[Any], env: scenario.EngineEnv) -> None:
        self.conn = conn
        self.serde = serializer(env.reader)
        self.wf = FiveWhy(env.llm, self.serde)

    async def _save(self, sid: str, status: str, handler: WorkflowHandler) -> None:
        snap = handler.ctx.to_dict(serializer=self.serde)
        await self.conn.execute(_SAVE, (sid, sid, status, Jsonb(snap)))
        scenario.context().trace.event("persisted", status=status)

    async def _until_pause(self, sid: str, handler: WorkflowHandler) -> dict[str, Any]:
        """The checkpoint loop: a snapshot whenever a step starts or finishes, and at the
        pause, before the run is cancelled."""
        async for ev in handler.stream_events(expose_internal=True):
            if isinstance(ev, Asked):
                await self._save(sid, "waiting", handler)
                await handler.cancel_run()
                return scenario.outcome("waiting", ev.question)
            if isinstance(ev, StepStateChanged) and ev.step_state in (
                StepState.RUNNING,
                StepState.NOT_RUNNING,
            ):
                await self._save(sid, "running", handler)
        await handler
        await self._save(sid, "done", handler)
        return scenario.outcome("done", None)

    async def _restore(self, sid: str) -> tuple[str, Context]:
        row = await (await self.conn.execute(_LAST, (sid,))).fetchone()
        if row is None:
            raise RuntimeError(f"no snapshot of session {sid}")
        _, status, snap = row
        return status, Context.from_dict(self.wf, snap, serializer=self.serde)

    async def start(self, sid: str) -> dict[str, Any]:
        return await self._until_pause(sid, self.wf.run())

    async def answer(self, sid: str, text: str) -> dict[str, Any]:
        status, ctx = await self._restore(sid)
        if status != "waiting":
            raise RuntimeError(f"session {sid} is {status}, not waiting for an answer")
        handler = self.wf.run(ctx=ctx)
        await handler.send_event(Answered(answer=text))
        return await self._until_pause(sid, handler)

    async def resume(self, sid: str) -> dict[str, Any]:
        """After a crash: rerun from the last snapshot (a step caught mid-way runs again)."""
        row = await (await self.conn.execute(_LAST, (sid,))).fetchone()
        if row is None or row[1] != "running":
            return scenario.outcome(row[1] if row else "missing", None)
        _, ctx = await self._restore(sid)
        return await self._until_pause(sid, self.wf.run(ctx=ctx))

    async def inspect(self, sid: str) -> dict[str, Any]:
        status, ctx = await self._restore(sid)
        store = ctx.store
        return {
            "status": status,
            "question": await store.get("question", default=None),
            "whys": await store.get("whys", default=[]),
            "asked": await store.get("asked", default=0),
        }


@asynccontextmanager
async def engine(env: scenario.EngineEnv) -> AsyncIterator[Engine]:
    conn = await probe_db.connect(env.db, NAME, env.allow)
    try:
        yield Engine(conn, env)
    finally:
        await conn.close()
