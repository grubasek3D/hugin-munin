"""Candidate 5: LangChain's idiomatic path, as a team that "uses LangChain" writes it.

``init_chat_model(..., model_provider="openai")`` (``langchain`` with ``langchain-openai``'s
``ChatOpenAI``) pointed at the local router, ``ChatPromptTemplate`` piped into
``with_structured_output``, the conversation kept as LangChain messages
(``add_messages``), and a token count of the messages before the completeness check, as a
context-budget guard would do. LangChain 1.x has no persistence or pause of its own: its
agents compile to LangGraph graphs and its documentation keeps short-term memory and
human-in-the-loop in LangGraph's checkpointer. So the flow, the pause and the Postgres
checkpointer are candidate 4's (``cand_langgraph``), on this candidate's own schema and role;
only the model-calling nodes change. They still run the shared steps of ``scenario``, through
a port that turns a step's request into a LangChain chain call.

The router is reached through its unix socket: ``http_async_client`` with an httpx
transport on the socket, ``base_url`` ``http://localhost/v1`` (the host is never resolved;
the app's provider does the same). A request hook records what the OpenAI client sends
beside the model call (header names and the platform values), never the key.
"""

from __future__ import annotations

import importlib.metadata
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any, Final, TypedDict

import cand_langgraph
import httpx
import scenario
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph.message import add_messages
from pydantic import BaseModel

NAME: Final = "langchain"
LIBRARY_MODULES: Final = (
    "langchain.chat_models",
    "langchain_openai",
    "langchain_core.prompts",
    *cand_langgraph.LIBRARY_MODULES,
)
DISTRIBUTIONS: Final = (
    "langchain",
    "langchain-openai",
    "openai",
    "tiktoken",
    *cand_langgraph.DISTRIBUTIONS,
)
READERS: Final = cand_langgraph.READERS
# Header values worth seeing; every other header is recorded by name only.
_SHOWN_HEADERS: Final = ("user-agent", "x-stainless-")


class NextQuestion(BaseModel):
    text: str


class Completeness(BaseModel):
    missing: list[str]


class FiveWhyChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    whys: list[dict[str, str]]
    question: str | None
    missing: list[str]
    last_check: dict[str, Any] | None
    probe_slot: list[str]
    asked: int


def _template(system: str) -> ChatPromptTemplate:
    escaped = system.replace("{", "{{").replace("}", "}}")
    return ChatPromptTemplate.from_messages([("system", escaped), ("user", "{context}")])


class LangChainPort:
    """``scenario.ModelPort`` over LangChain chains: prompt template | structured output."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.chains = {
            "next": (NextQuestion, model.with_structured_output(NextQuestion)),
            "completeness": (Completeness, model.with_structured_output(Completeness)),
        }

    async def complete_json(
        self, messages: list[dict[str, str]], schema: dict[str, Any], name: str
    ) -> dict[str, Any]:
        trace = scenario.context().trace
        trace.event("model_call", name=name, client="langchain")
        _, structured = self.chains[name]
        chain = _template(messages[0]["content"]) | structured
        out = await chain.ainvoke({"context": messages[-1]["content"]})
        trace.event("model_reply", name=name, output_type=type(out).__name__)
        result: dict[str, Any] = out.model_dump() if isinstance(out, BaseModel) else dict(out)
        return result


def chat_model(env: scenario.EngineEnv) -> Any:
    trace = scenario.context().trace

    async def on_request(request: httpx.Request) -> None:
        shown = {
            k: v[:80]
            for k, v in request.headers.items()
            if k.lower().startswith(_SHOWN_HEADERS) and k.lower() != "authorization"
        }
        trace.event(
            "request_headers",
            url_path=request.url.path,
            names=sorted(k.lower() for k in request.headers),
            shown=shown,
        )

    client = httpx.AsyncClient(
        transport=httpx.AsyncHTTPTransport(uds=env.model["socket"]),
        event_hooks={"request": [on_request]},
        timeout=900.0,
    )
    return init_chat_model(
        env.model["served_name"],
        model_provider="openai",
        base_url="http://localhost/v1",
        api_key=env.model.get("key") or "not-needed",
        temperature=0,
        http_async_client=client,
    )


def nodes(model: Any) -> tuple[cand_langgraph.Node, cand_langgraph.Node]:
    port = LangChainPort(model)

    async def ask(s: FiveWhyChatState) -> dict[str, Any]:
        q = await scenario.ask_step(port, s["whys"], s["missing"])
        return {"question": q, "asked": s["asked"] + 1, "messages": [AIMessage(content=q)]}

    async def check(s: FiveWhyChatState) -> dict[str, Any]:
        scenario.note_types(s["probe_slot"], s["last_check"])
        trace = scenario.context().trace
        try:  # the context-budget guard a team puts before a call
            trace.event("token_count", tokens=model.get_num_tokens_from_messages(s["messages"]))
        except Exception as exc:
            trace.event("token_count_failed", error=type(exc).__name__, detail=str(exc)[:240])
        verdict = await scenario.check_step(port, s["whys"])
        return {"missing": verdict["missing"], "last_check": verdict}

    return ask, check


async def wait_user(s: dict[str, Any]) -> dict[str, Any]:
    """Candidate 4's pause node, with the answer kept as a LangChain message as well."""
    update = await cand_langgraph.wait_user(s)
    answer = update["whys"][-1]["answer"]
    return {**update, "messages": [HumanMessage(content=answer)]}


@asynccontextmanager
async def engine(env: scenario.EngineEnv) -> AsyncIterator[cand_langgraph.Engine]:
    if env.hardened:
        cand_langgraph.harden_tracing()
    cand_langgraph.record_serde_events()
    ask, check = nodes(chat_model(env))
    async with cand_langgraph.open_saver(env, NAME) as saver:
        builder = cand_langgraph.build_graph(FiveWhyChatState, ask, check, wait=wait_user)
        graph = builder.compile(checkpointer=saver)
        first = {**scenario.initial_state(), "messages": [HumanMessage(content=scenario.CASE)]}
        yield cand_langgraph.Engine(graph, first)


def api_surface() -> dict[str, Any]:
    surface = cand_langgraph.api_surface()
    for dist in ("langchain", "langchain-openai", "openai", "tiktoken"):
        try:
            surface["versions"][dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            surface["versions"][dist] = None
    return surface
