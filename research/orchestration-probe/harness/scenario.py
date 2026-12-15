"""The one scenario every candidate runs (user decision D162, 2026-11-15).

A 5 Why question-and-answer loop on a synthetic prompt: ask a question, wait for a human
answer, check completeness, loop back while something is missing. Two pauses per session.
Each step is an async plain function that calls our own model client; the candidates'
modules only wrap these functions in their library's terms, so the library is the only
thing that differs between runs.

The model really answers (through the router's socket), but the flow follows a scripted
verdict, the same for every candidate and every model: after the first answer one gap,
after the second none. The model's own verdict is recorded beside it. This module imports
nothing but the standard library.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

# Synthetic, not a case: no clinical record, no person. The marker makes it findable.
CASE: Final = (
    "Synthetic probe prompt, not a case (orchestration probe, marker ORCH-PROBE-CANARY-7Q2X)."
    " In a fictional ward a routine blood test result reached the physician four hours late."
)
ANSWERS: Final = (
    "The courier collected the sample late because of a shift change.",
    "The shift handover checklist does not list pending samples.",
)
SCRIPTED_QUESTIONS: Final = (
    "Why did the result reach the physician late?",
    "Why was the sample collected late?",
)
# The verdict that drives the flow, by the number of answers so far.
SCRIPTED_MISSING: Final[dict[int, tuple[str, ...]]] = {
    1: ("why the collection was late",),
    2: (),
}
# Two slots in every candidate's state, written at the start and never changed by the flow.
# The state read-back probe (tools/orchestrate.py, harness/probe_forge.py) replaces them in
# the stored row with the library's own type tags.
SENTINELS: Final = ("PROBE-SLOT-A", "PROBE-SLOT-B")

NEXT_QUESTION_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
    "additionalProperties": False,
}
COMPLETENESS_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {"missing": {"type": "array", "items": {"type": "string"}}},
    "required": ["missing"],
    "additionalProperties": False,
}

_SYSTEM_ASK: Final = (
    "You guide a quality officer through a 5 Why analysis of a synthetic training scenario."
    ' Ask exactly one short next \'why\' question. Answer as JSON: {"text": "..."}.'
)
_SYSTEM_CHECK: Final = (
    "You check a 5 Why analysis of a synthetic training scenario for completeness. List what"
    ' is still missing, or nothing. Answer as JSON: {"missing": ["..."]}.'
)


def initial_state() -> dict[str, Any]:
    """The state a session starts with, as plain JSON values."""
    return {
        "whys": [],
        "question": None,
        "missing": ["start"],
        "last_check": None,
        "probe_slot": list(SENTINELS),
        "asked": 0,
    }


def ask_messages(whys: list[dict[str, str]], missing: list[str]) -> list[dict[str, str]]:
    lines = [f"Scenario: {CASE}"]
    lines += [f"Q: {w['question']}\nA: {w['answer']}" for w in whys]
    if missing and missing != ["start"]:
        lines.append("Still missing: " + "; ".join(missing))
    return [
        {"role": "system", "content": _SYSTEM_ASK},
        {"role": "user", "content": "\n".join(lines)},
    ]


def check_messages(whys: list[dict[str, str]]) -> list[dict[str, str]]:
    lines = [f"Scenario: {CASE}"]
    lines += [f"Q: {w['question']}\nA: {w['answer']}" for w in whys]
    return [
        {"role": "system", "content": _SYSTEM_CHECK},
        {"role": "user", "content": "\n".join(lines)},
    ]


def content_tags(note: str) -> list[dict[str, Any]]:
    """The in-band type tags of Burr's and LlamaIndex's JSON readers, as plain dicts.

    They name a harmless class of ``probe_canary``. In the content probe they arrive as part
    of a model's structured output, the way text from a case document or a prompt-injected
    model would; no write access to the database is involved.
    """
    return [
        {
            "__burr_serde__": "pydantic",
            "__pydantic_class": "probe_canary.CanaryModel",
            "note": note,
        },
        {
            "__is_pydantic": True,
            "qualified_name": "probe_canary.CanaryModel",
            "value": {"note": note},
        },
    ]


# --- What the process is doing, for the evidence ------------------------------------------


class Trace:
    """Step and model events of this process, one JSON line each, flushed at once so that a
    process killed with SIGKILL still leaves everything up to the kill."""

    def __init__(self, path: Path | None) -> None:
        self._path = path
        self._file = path.open("a", encoding="utf-8") if path is not None else None

    def event(self, kind: str, **fields: Any) -> None:
        if self._file is None:
            return
        record = {"t": round(time.time(), 6), "kind": kind, **fields}
        self._file.write(json.dumps(record, default=str) + "\n")
        self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


@dataclass(slots=True)
class ProbeContext:
    """What a step needs to know about the run it is part of."""

    proc_dir: Path
    trace: Trace
    stall_step: str | None = None
    stall_seconds: float = 600.0
    inject_content: bool = False


_CONTEXT: ProbeContext | None = None


def configure(context: ProbeContext) -> None:
    global _CONTEXT  # noqa: PLW0603 (one context per process, set once by probe_main)
    _CONTEXT = context


def context() -> ProbeContext:
    if _CONTEXT is None:
        raise RuntimeError("scenario.configure() was not called")
    return _CONTEXT


class ModelPort(Protocol):
    """Our own model client (harness/probe_client.py): JSON in, JSON out."""

    async def complete_json(
        self, messages: list[dict[str, str]], schema: dict[str, Any], name: str
    ) -> dict[str, Any]: ...


@dataclass(slots=True)
class EngineEnv:
    """What a candidate's engine is built from.

    ``reader`` picks how stored state is read back (``ours``, ``burr-serde``, ``allowlist``,
    ``default``, ``strict``; each candidate lists its own in ``READERS``). ``hardened`` is
    true unless a tracing probe wants to see the library's own behaviour. ``model`` carries
    the router's socket, the served model name and the key, for the LangChain wrapper.
    """

    db: dict[str, Any]
    allow: Any
    llm: ModelPort
    reader: str
    hardened: bool
    model: dict[str, Any]


def outcome(status: str, question: str | None) -> dict[str, Any]:
    """What start, answer and resume return: where the session stands now."""
    return {"status": status, "question": question}


async def ask_step(llm: ModelPort, whys: list[dict[str, str]], missing: list[str]) -> str:
    """The ask step: one model call, the next question."""
    ctx = context()
    n = len(whys) + 1
    ctx.trace.event("step_start", step="ask", n=n)
    reply = await llm.complete_json(ask_messages(whys, missing), NEXT_QUESTION_SCHEMA, "next")
    text = str(reply.get("text") or "").strip() or SCRIPTED_QUESTIONS[min(n, 2) - 1]
    question = f"Q{n}: {text}"
    ctx.trace.event("step_end", step="ask", n=n, question=question)
    return question


async def check_step(llm: ModelPort, whys: list[dict[str, str]]) -> dict[str, Any]:
    """The completeness check: one model call; the flow follows the scripted verdict."""
    ctx = context()
    n = len(whys)
    ctx.trace.event("step_start", step="check", answers=n)
    reply = await llm.complete_json(check_messages(whys), COMPLETENESS_SCHEMA, "completeness")
    verdict: dict[str, Any] = {
        "missing": list(SCRIPTED_MISSING.get(n, ())),
        "model_missing": [str(m) for m in reply.get("missing", [])][:10],
    }
    if ctx.inject_content:
        verdict["evidence"] = content_tags("content")
    await stall_point("check")
    ctx.trace.event("step_end", step="check", answers=n, missing=verdict["missing"])
    return verdict


async def stall_point(step: str) -> None:
    """Where the crash probe kills the process: the step's model call has returned, its
    result is not stored yet. Writes ``stall.json`` and sleeps; the orchestrator sees the
    file and sends SIGKILL."""
    ctx = context()
    if ctx.stall_step != step:
        return
    marker = {"pid": os.getpid(), "step": step, "t": time.time()}
    (ctx.proc_dir / "stall.json").write_text(json.dumps(marker), encoding="utf-8")
    ctx.trace.event("stall", step=step)
    await asyncio.sleep(ctx.stall_seconds)
    ctx.trace.event("stall_not_killed", step=step)


def note_types(slots: Any, last_check: Any) -> None:
    """What the state read back holds where tags could have been planted: the Python types of
    the two slots and of the stored check's ``evidence`` items. A ``str`` or ``dict`` there
    means data; a ``CanaryModel`` or ``CanaryData`` means a reader built an object by name."""

    def kinds(value: Any) -> list[str] | str:
        if isinstance(value, (list, tuple)):
            return [type(v).__name__ for v in value]
        return type(value).__name__

    evidence = last_check.get("evidence") if isinstance(last_check, dict) else None
    context().trace.event("read_back", slots=kinds(slots), evidence=kinds(evidence))


def record_answer(question: str | None, answer: str) -> None:
    context().trace.event("answer", question=question, answer=answer)
