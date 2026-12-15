"""One probe process: one step of the scenario, or the import or control step, of one
candidate, with every instrument on. ``tools/orchestrate.py`` starts it under strace.

Order, which matters: the audit recorder first (it must see every event); then the app's
egress guard, loaded by path from ``app/backend/hugin/core/egress.py`` (enforcing on the
host, recording only in the jail, where the network namespace makes a connection
impossible and strace should see the attempt); then the environment the library will read
at import (tracing variables, strict msgpack); only then the candidate's modules.

    python -I -B probe_main.py --candidate C --mode jail|host --step S ... (see --help)

Writes ``evidence.json`` in ``--proc-dir`` (and ``events.jsonl`` as it goes, ``log.txt``
for every warning logged); exit status 0 when the step ran, 1 when it raised.
"""

from __future__ import annotations

import argparse
import asyncio
import atexit
import importlib
import json
import logging
import os
import socket
import sys
import sysconfig
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Final, TextIO

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))

from probe_audit import Recorder

TRACING_VARIABLES: Final = (
    "LANGSMITH_TRACING_V2",
    "LANGCHAIN_TRACING_V2",
    "LANGSMITH_TRACING",
    "LANGCHAIN_TRACING",
)
CHECKPOINT_CANDIDATES: Final = ("langgraph", "langchain")
VARIANTS: Final = ("none", "trace-env", "trace-three-pins", "trace-app", "trace-hardened")
# The app's pin before decision D163 (and the workaround carried from an earlier project):
# three of the four variables, without LANGSMITH_TRACING_V2, which langsmith reads first.
THREE_PINS: Final = ("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGCHAIN_TRACING")
STEPS: Final = ("import", "control", "start", "answer", "resume", "inspect")
CONTROL_TARGET: Final = ("198.51.100.7", 443)  # TEST-NET-2: never routed
CONTROL_NAME: Final = "example.invalid"  # a reserved name: never resolves


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", required=True)
    p.add_argument("--mode", required=True, choices=("jail", "host"))
    p.add_argument("--step", required=True, choices=STEPS)
    p.add_argument("--session", default="")
    p.add_argument("--text", default="")
    p.add_argument("--proc-dir", required=True, type=Path)
    p.add_argument("--marker-dir", required=True, type=Path)
    p.add_argument("--db", type=Path)
    p.add_argument("--allow", action="append", default=[])
    p.add_argument("--model", choices=("router", "scripted"), default="router")
    p.add_argument("--socket", default="")
    p.add_argument("--served-name", default="")
    p.add_argument("--scripted-delay", type=float, default=0.0)
    p.add_argument("--reader", default="")
    p.add_argument("--variant", choices=VARIANTS, default="none")
    p.add_argument("--stall-step", default=None)
    p.add_argument("--inject-content", action="store_true")
    return p.parse_args()


class Collected(logging.Handler):
    """Every WARNING or worse a library logs, name and message only."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.records: list[dict[str, str]] = []

    def emit(self, record: logging.LogRecord) -> None:
        if len(self.records) < 200:
            msg = record.getMessage()[:300]
            self.records.append({"logger": record.name, "level": record.levelname, "message": msg})


def third_party_modules() -> list[str]:
    site = sysconfig.get_paths()["purelib"]
    tops = set()
    for name, module in list(sys.modules.items()):
        file = getattr(module, "__file__", None) or ""
        if file.startswith(site):
            tops.add(name.split(".")[0])
    return sorted(tops)


def control() -> dict[str, Any]:
    """The positive control: a connection and a name lookup that must be seen."""
    outcome: dict[str, Any] = {}
    try:
        socket.create_connection(CONTROL_TARGET, timeout=2).close()
        outcome["connect"] = "connected"
    except Exception as exc:
        outcome["connect"] = type(exc).__name__
    try:
        socket.getaddrinfo(CONTROL_NAME, 443)
        outcome["lookup"] = "resolved"
    except Exception as exc:
        outcome["lookup"] = type(exc).__name__
    return outcome


async def run_step(module: Any, env: Any, step: str, sid: str, text: str) -> dict[str, Any]:
    async with module.engine(env) as engine:
        if step == "start":
            result: dict[str, Any] = await engine.start(sid)
        elif step == "answer":
            result = await engine.answer(sid, text)
        elif step == "resume":
            result = await engine.resume(sid)
        else:
            result = await engine.inspect(sid)
    return result


def main() -> int:  # noqa: PLR0912, PLR0915 (one straight sequence, kept in one place)
    started = time.time()
    a = parse()
    proc: Path = a.proc_dir
    recorder = Recorder([proc, a.marker_dir])
    recorder.install()
    import probe_boot  # noqa: PLC0415

    egress = probe_boot.load_egress(REPO)
    key = os.environ.pop("PROBE_MODEL_KEY", None) or None

    evidence: dict[str, Any] = {
        "candidate": a.candidate,
        "mode": a.mode,
        "step": a.step,
        "session": a.session,
        "variant": a.variant,
        "reader": a.reader,
        "pid": os.getpid(),
        "python": sys.version.split()[0],
        "app_tracing_pins": list(getattr(egress, "_TRACING_FLAGS", ())),
    }
    hardened = a.variant in ("none", "trace-hardened")
    if a.variant == "trace-app":
        egress.enforce_no_external_tracing()  # what the app's startup does today
    if a.variant == "trace-three-pins":
        for name in THREE_PINS:
            os.environ[name] = "false"
    if hardened:
        for name in TRACING_VARIABLES:
            os.environ[name] = "false"
    if a.candidate in CHECKPOINT_CANDIDATES:
        if a.reader == "default":
            os.environ.pop("LANGGRAPH_STRICT_MSGPACK", None)
        else:
            os.environ["LANGGRAPH_STRICT_MSGPACK"] = "true"
    evidence["environment_at_import"] = {
        name: os.environ.get(name, "<unset>")
        for name in (*TRACING_VARIABLES, "LANGGRAPH_STRICT_MSGPACK", "LANGSMITH_API_KEY")
    }
    if os.environ.get("LANGSMITH_API_KEY"):
        evidence["environment_at_import"]["LANGSMITH_API_KEY"] = "<set, a dummy>"

    guard = egress.install_egress_guard(a.allow, enforce=a.mode == "host")
    if a.mode == "jail":
        egress.require_no_network()
    evidence["guard"] = {"allow": a.allow, "enforce": a.mode == "host"}

    collected = Collected()
    logging.basicConfig(
        filename=proc / "log.txt",
        level=logging.WARNING,
        format="%(name)s %(levelname)s %(message)s",
    )
    logging.getLogger().addHandler(collected)
    caught: list[dict[str, str]] = []

    def showwarning(
        message: Warning | str,
        category: type[Warning],
        filename: str,
        lineno: int,
        file: TextIO | None = None,
        line: str | None = None,
    ) -> None:
        if len(caught) < 200:
            caught.append(
                {
                    "category": category.__name__,
                    "message": str(message)[:300],
                    "where": f"{filename}:{lineno}",
                }
            )

    warnings.showwarning = showwarning
    warnings.simplefilter("always")

    def violations() -> list[dict[str, str]]:
        return [{"event": v.event, "target": v.target} for v in guard.violations]

    def at_exit() -> None:  # registered first, so it runs after every library's handler
        late = {"guard_violations": violations(), "audit": recorder.snapshot(), "t": time.time()}
        (proc / "evidence-at-exit.json").write_text(json.dumps(late, indent=1, default=str))

    atexit.register(at_exit)

    import scenario  # noqa: PLC0415

    trace = scenario.Trace(proc / "events.jsonl")
    scenario.configure(
        scenario.ProbeContext(
            proc_dir=proc, trace=trace, stall_step=a.stall_step, inject_content=a.inject_content
        )
    )
    status = 0
    try:
        if a.step == "control":
            recorder.phase = "scenario"
            evidence["result"] = control()
        else:
            # The harness's own modules (and psycopg, shared by all five) before the clock
            # starts: the time measured is the candidate's library.
            import probe_client  # noqa: PLC0415
            import probe_db  # noqa: PLC0415

            t0 = time.perf_counter()
            module = importlib.import_module(f"cand_{a.candidate}")
            for name in module.LIBRARY_MODULES:
                importlib.import_module(name)
            evidence["import_seconds"] = round(time.perf_counter() - t0, 3)
            evidence["threads_after_import"] = [t.name for t in threading.enumerate()]
            recorder.phase = "scenario"
            if a.step == "import":
                surface = getattr(module, "api_surface", None)
                evidence["api_surface"] = surface() if surface else None
            else:
                llm: Any
                if a.model == "router":
                    llm = probe_client.RouterClient(a.socket, a.served_name, key)
                else:
                    llm = probe_client.ScriptedClient(a.scripted_delay)
                env = scenario.EngineEnv(
                    db=probe_db.load_settings(a.db),
                    allow=egress.AllowList.parse(a.allow),
                    llm=llm,
                    reader=a.reader,
                    hardened=hardened,
                    model={"socket": a.socket, "served_name": a.served_name, "key": key},
                )
                t1 = time.perf_counter()
                evidence["result"] = asyncio.run(run_step(module, env, a.step, a.session, a.text))
                evidence["step_seconds"] = round(time.perf_counter() - t1, 3)
    except BaseException as exc:
        status = 1
        evidence["error"] = {"type": type(exc).__name__, "message": str(exc)[:600]}
    trace.close()
    evidence["guard_violations"] = violations()
    evidence["audit"] = recorder.snapshot()
    evidence["logged"] = collected.records
    evidence["warnings"] = caught
    evidence["third_party_modules"] = third_party_modules()
    evidence["threads_at_end"] = [
        {"name": t.name, "daemon": t.daemon} for t in threading.enumerate()
    ]
    evidence["seconds"] = round(time.time() - started, 3)
    (proc / "evidence.json").write_text(json.dumps(evidence, indent=1, default=str))
    return status


if __name__ == "__main__":
    sys.exit(main())
