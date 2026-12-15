"""Candidate 4: LangGraph 1.2.22 with langgraph-checkpoint-postgres 3.2.1, done properly.

A ``StateGraph`` over a ``TypedDict`` of plain JSON values; the nodes are plain async
functions that call our own client. The model calls and the pause sit in separate nodes
(``ask`` -> ``wait_user`` -> ``check``), because a node re-runs from its first line on
resume; the loop back is a conditional edge, as the docs advise, not a ``while`` around
``interrupt()``. ``AsyncPostgresSaver`` gets our connection (autocommit, no prepared
statements, dict rows, as ``from_conn_string`` builds it) as role ``hugin_probe_langgraph``,
over the four tables our migration made (``migrations/langgraph.sql``, the DDL of
``MIGRATIONS[0..9]`` with ``CONCURRENTLY`` dropped); ``setup()`` is never called and the role
has no right to run DDL or to read ``checkpoint_migrations``. Every run uses
``durability="sync"``: a step's checkpoint is written before the next step starts, so a
``kill -9`` loses at most the step in flight.

Hardened as the synthesis's corrections say (``hardened`` in the engine's environment):
``LANGGRAPH_STRICT_MSGPACK=true`` and the four LangSmith tracing variables pinned to
``false`` before any import (``probe_main`` does it), then ``langsmith.configure(
enabled=False)``. The readers of the state read-back probe: ``strict`` (that setting) and
``default`` (the variable unset: the permissive reader).
"""

from __future__ import annotations

import dataclasses
import importlib.metadata
import inspect
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any, Final, TypedDict, get_args

import probe_db
import scenario
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.event_hooks import register_serde_event_listener
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from psycopg.rows import dict_row

NAME: Final = "langgraph"
LIBRARY_MODULES: Final = (
    "langgraph.graph",
    "langgraph.types",
    "langgraph.checkpoint.postgres.aio",
    "psycopg",
)
DISTRIBUTIONS: Final = (
    "langgraph",
    "langgraph-checkpoint",
    "langgraph-checkpoint-postgres",
    "langgraph-prebuilt",
    "langgraph-sdk",
    "langchain-core",
    "langsmith",
    "psycopg",
    "psycopg-pool",
)
READERS: Final = ("strict", "default")
DURABILITY: Final = "sync"


class FiveWhyState(TypedDict):
    whys: list[dict[str, str]]
    question: str | None
    missing: list[str]
    last_check: dict[str, Any] | None
    probe_slot: list[str]
    asked: int


type Node = Callable[[Any], Awaitable[dict[str, Any]]]


def own_nodes(llm: scenario.ModelPort) -> tuple[Node, Node]:
    """The model-calling nodes: our client, no LangChain model object."""

    async def ask(s: FiveWhyState) -> dict[str, Any]:
        q = await scenario.ask_step(llm, s["whys"], s["missing"])
        return {"question": q, "asked": s["asked"] + 1}

    async def check(s: FiveWhyState) -> dict[str, Any]:
        scenario.note_types(s["probe_slot"], s["last_check"])
        verdict = await scenario.check_step(llm, s["whys"])
        return {"missing": verdict["missing"], "last_check": verdict}

    return ask, check


async def wait_user(s: dict[str, Any]) -> dict[str, Any]:
    """Only the pause: no side effect before ``interrupt()``, which re-runs on resume."""
    scenario.context().trace.event("step_start", step="wait_user")
    answer = interrupt({"question": s["question"]})
    scenario.record_answer(s["question"], answer)
    return {"whys": [*s["whys"], {"question": s["question"], "answer": answer}], "question": None}


def route(s: dict[str, Any]) -> str:
    return "ask" if s["missing"] else END


def build_graph(state_type: type, ask: Node, check: Node, wait: Node = wait_user) -> StateGraph:
    b = StateGraph(state_type)
    b.add_node("ask", ask)
    b.add_node("wait_user", wait)
    b.add_node("check", check)
    b.add_edge(START, "ask")
    b.add_edge("ask", "wait_user")
    b.add_edge("wait_user", "check")
    b.add_conditional_edges("check", route, ["ask", END])
    return b


def _question(pending: Any) -> str | None:
    value = getattr(pending, "value", None)
    return value.get("question") if isinstance(value, dict) else None


def harden_tracing() -> None:
    """The code switch, which wins over every environment variable (langsmith 0.14.17)."""
    import langsmith  # noqa: PLC0415 (imported where it is switched off)

    langsmith.configure(enabled=False)


class Engine:
    def __init__(self, graph: Any, first_state: dict[str, Any]) -> None:
        self.graph = graph
        self.first_state = first_state

    @staticmethod
    def _cfg(sid: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": sid}}

    async def _run(self, sid: str, payload: Any) -> dict[str, Any]:
        out = await self.graph.ainvoke(payload, self._cfg(sid), durability=DURABILITY, version="v2")
        interrupts = tuple(getattr(out, "interrupts", ()))
        scenario.context().trace.event(
            "langgraph_output",
            output_type=type(out).__name__,
            interrupts=[
                {"type": type(i).__name__, "id": getattr(i, "id", None)} for i in interrupts
            ],
        )
        if interrupts:
            return scenario.outcome("waiting", _question(interrupts[0]))
        return await self._where(sid)

    async def _where(self, sid: str) -> dict[str, Any]:
        st = await self.graph.aget_state(self._cfg(sid))
        if st.interrupts:
            return scenario.outcome("waiting", _question(st.interrupts[0]))
        if st.next:
            return scenario.outcome("running", None)
        return scenario.outcome("done", None)

    async def start(self, sid: str) -> dict[str, Any]:
        return await self._run(sid, self.first_state)

    async def answer(self, sid: str, text: str) -> dict[str, Any]:
        return await self._run(sid, Command(resume=text))

    async def resume(self, sid: str) -> dict[str, Any]:
        """After a crash: continue the pending task of the last checkpoint."""
        where = await self._where(sid)
        if where["status"] != "running":
            return where
        return await self._run(sid, None)

    async def inspect(self, sid: str) -> dict[str, Any]:
        st = await self.graph.aget_state(self._cfg(sid))
        values = dict(st.values)
        where = await self._where(sid)
        return {
            **where,
            "next": list(st.next),
            "whys": values.get("whys", []),
            "asked": values.get("asked", 0),
            "messages": len(values.get("messages", [])),
        }


def record_serde_events() -> None:
    """The checkpoint reader's own events (blocked or allowed unregistered types)."""
    trace = scenario.context().trace
    register_serde_event_listener(lambda ev: trace.event("serde_event", **dict(ev)))


@asynccontextmanager
async def open_saver(env: scenario.EngineEnv, who: str) -> AsyncIterator[AsyncPostgresSaver]:
    conn = await probe_db.connect(env.db, who, env.allow, prepare_threshold=0, row_factory=dict_row)
    try:
        yield AsyncPostgresSaver(conn)  # our connection; setup() is never called
    finally:
        await conn.close()


@asynccontextmanager
async def engine(env: scenario.EngineEnv) -> AsyncIterator[Engine]:
    if env.hardened:
        harden_tracing()
    record_serde_events()
    ask, check = own_nodes(env.llm)
    async with open_saver(env, NAME) as saver:
        graph = build_graph(FiveWhyState, ask, check).compile(checkpointer=saver)
        yield Engine(graph, scenario.initial_state())


def api_surface() -> dict[str, Any]:
    """The interrupt and resume API of the installed release, as recorded evidence."""
    from langgraph import errors, types  # noqa: PLC0415
    from langgraph.graph.state import CompiledStateGraph  # noqa: PLC0415

    def fields(cls: Any) -> list[str]:
        if dataclasses.is_dataclass(cls):
            return [f.name for f in dataclasses.fields(cls)]
        return sorted(getattr(cls, "__annotations__", {}))

    versions = {}
    for dist in DISTRIBUTIONS:
        try:
            versions[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            versions[dist] = None
    return {
        "versions": versions,
        "interrupt": str(inspect.signature(types.interrupt)),
        "Command": fields(types.Command),
        "Interrupt": fields(types.Interrupt),
        "GraphOutput": fields(getattr(types, "GraphOutput", object)),
        "ainvoke": str(inspect.signature(CompiledStateGraph.ainvoke)),
        "durability": list(get_args(getattr(types, "Durability", None)) or ()),
        "UnknownInterruptError": hasattr(errors, "UnknownInterruptError"),
        "strict_msgpack": _strict_msgpack(),
    }


def _strict_msgpack() -> bool | None:
    try:
        from langgraph.checkpoint.serde import _msgpack  # noqa: PLC0415
    except ImportError:
        return None
    return bool(_msgpack.STRICT_MSGPACK_ENABLED)
