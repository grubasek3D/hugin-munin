"""The evidence report of a probe run: one per candidate, and a summary.

    report.py RUN_DIR                 # writes RUN_DIR/<candidate>/evidence.json, report.md
                                      # and RUN_DIR/summary.md
    report.py RUN_DIR --gate CAND     # exit 0 if the host run of CAND may go ahead

Standard library only. It reads what the run left (``plan.json``, each process's
``evidence.json``, ``events.jsonl``, strace's files, ``forge.json``, the markers, the venv
inventory, ``db/setup.json`` and ``db/statements.json``) and judges each claim of the README
against it: ``pass`` or ``fail`` for what must hold, ``confirmed`` or ``refuted`` for what the
synthesis predicted, ``recorded`` for what is only described. It never reruns anything.

The gate: in the jail the guard only records, so every attempt reaches the kernel and strace.
The host run is safe when each such attempt was also seen by the guard (on the host the guard
refuses it before the kernel); an attempt strace saw and the guard did not (C code, or a name
resolved inside ``connect``) would leave the host, so the gate refuses.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Final

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stracescan

CANDIDATES: Final = ("plain", "burr", "llamaindex", "langgraph", "langchain")
ANSWERS: Final = (
    "The courier collected the sample late because of a shift change.",
    "The shift handover checklist does not list pending samples.",
)
SUBJECT_PROBES: Final = ("import", "scenario", "crash", "forge-row", "forge-content")
OK_NET: Final = ("allowed", "netlink", "name-service")
OK_WRITE: Final = ("own", "marker", "device")
NETWORK_CAPABLE: Final = (
    "requests",
    "urllib3",
    "httpx",
    "httpx2",
    "httpcore",
    "httpcore2",
    "aiohttp",
    "websockets",
    "posthog",
    "sentry_sdk",
    "opentelemetry",
    "tiktoken",
    "transformers",
    "huggingface_hub",
    "nltk",
    "langsmith",
    "openai",
    "grpc",
)
# What the synthesis (5-synthesis.md, sections C and H) predicts a planted tag does.
EXPECTED_READ_BACK: Final = {
    ("plain", "ours"): "safe",
    ("burr", "ours"): "safe",
    ("burr", "burr-serde"): "unsafe",
    ("llamaindex", "allowlist"): "safe",
    ("llamaindex", "default"): "unsafe",
    ("langgraph", "strict"): "safe",
    ("langgraph", "default"): "unsafe",
    ("langchain", "strict"): "safe",
    ("langchain", "default"): "unsafe",
}
# Content (no write access): the synthesis says LlamaIndex's default reader and Burr's own
# serde take tags from data; LangGraph's types are out of band.
EXPECTED_CONTENT: Final = {
    ("burr", "burr-serde"): "unsafe",
    ("llamaindex", "default"): "unsafe",
}
TRACING_FAMILY: Final = ("langgraph", "langchain")


def load(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def events(proc_dir: Path) -> list[dict[str, Any]]:
    path = proc_dir / "events.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def markers(base: Path, pid: int | None) -> list[str]:
    if pid is None:
        return []
    return sorted(p.name.rsplit("-", 1)[0] for p in base.glob(f"markers/*/*-{pid}.json"))


def places(run_dir: Path, base: Path, proc_dir: Path, candidate: str) -> dict[str, str]:
    probe = Path(__file__).resolve().parents[1]
    return {
        "own": f"{proc_dir}/",
        "marker": f"{base}/markers/",
        "home": f"{base}/home/",
        "tmp": f"{base}/tmp/",
        "venv": f"{probe}/.venvs/{candidate}/",
        "run": f"{run_dir}/",
    }


def process(run_dir: Path, candidate: str, mode: str, entry: dict[str, Any]) -> dict[str, Any]:
    base = run_dir / candidate / mode
    proc_dir = run_dir / entry["proc_dir"]
    ev = load(proc_dir / "evidence.json") or {}
    late = load(proc_dir / "evidence-at-exit.json") or {}
    allow = set(ev.get("guard", {}).get("allow", []))
    if not allow:  # a killed process: the allow-list of its siblings
        for sibling in sorted(base.glob("*/evidence.json")):
            allow = set((load(sibling) or {}).get("guard", {}).get("allow", []))
            if allow:
                break
    trace = stracescan.scan(proc_dir, allow, places(run_dir, base, proc_dir, candidate))
    evs = events(proc_dir)
    stall = load(proc_dir / "stall.json") or {}
    pid = ev.get("pid") or stall.get("pid")
    guard = ev.get("guard_violations", []) + [
        v for v in late.get("guard_violations", []) if v not in ev.get("guard_violations", [])
    ]
    audit = ev.get("audit", {})
    return {
        **entry,
        "error": ev.get("error"),
        "result": ev.get("result"),
        "evidence": bool(ev),
        "guard_violations": guard,
        "network_outside": [n for n in trace["network"] if n["class"] not in OK_NET],
        "network_noise": [n for n in trace["network"] if n["class"] in ("netlink", "name-service")],
        "writes_flagged": [w for w in trace["writes"] if w["class"] not in OK_WRITE],
        "writes_python": audit.get("writes_outside_own_dirs", []),
        "execs": trace["execs_after_start"],
        "spawns": audit.get("spawns", []),
        "sockets_created": trace["sockets_created"],
        "strace_files": trace["strace_files"],
        "killed_by_kernel_record": trace["killed"],
        "markers": markers(base, pid),
        "lazy_imports": audit.get("lazy_imports", []),
        "unpickled": audit.get("unpickled_classes", []),
        "dynamic_code": audit.get("dynamic_code", []),
        "urls": audit.get("urls", []),
        "environment_changes": audit.get("environment_changes", []),
        "third_party_modules": ev.get("third_party_modules", []),
        "threads_at_end": ev.get("threads_at_end", []),
        "warnings": ev.get("warnings", [])[:20],
        "logged": ev.get("logged", [])[:20],
        "import_seconds": ev.get("import_seconds"),
        "environment_at_import": ev.get("environment_at_import"),
        "app_tracing_pins": ev.get("app_tracing_pins"),
        "steps": [e for e in evs if e.get("kind") in ("step_start", "step_end", "answer", "stall")],
        "model_calls": sum(1 for e in evs if e.get("kind") == "model_call"),
        "token_count": [e for e in evs if e.get("kind", "").startswith("token_count")],
        "request_headers": [e for e in evs if e.get("kind") == "request_headers"][:2],
        "serde_events": [e for e in evs if e.get("kind") == "serde_event"],
        "read_back": [e for e in evs if e.get("kind") == "read_back"],
        "api_surface": ev.get("api_surface"),
        "forge": load(proc_dir / "forge.json") if entry.get("kind") == "forger" else None,
        "home_after": load(proc_dir / "home-after.json"),
        "tmp_after": load(proc_dir / "tmp-after.json"),
    }


def importtime_top(proc_dir: Path, n: int = 12) -> list[dict[str, Any]]:
    path = proc_dir / "stderr.txt"
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(errors="replace").splitlines():
        m = re.match(r"import time:\s+(\d+) \|\s+(\d+) \| (\S.*)$", line)
        if m and not m[3].startswith(" "):
            rows.append({"module": m[3].strip(), "cumulative_us": int(m[2])})
    rows.sort(key=lambda r: -int(r["cumulative_us"]))
    return rows[:n]


# --- claims -------------------------------------------------------------------------------


def claim(
    cid: str,
    title: str,
    verdict: str,
    observed: str,
    procs: list[dict[str, Any]],
    expected: str = "",
) -> dict[str, Any]:
    return {
        "id": cid,
        "title": title,
        "verdict": verdict,
        "expected": expected,
        "observed": observed,
        "processes": [p["proc_dir"] for p in procs][:40],
    }


def attempts(p: dict[str, Any]) -> list[str]:
    seen = [f"guard {v['event']} {v['target']}" for v in p["guard_violations"]]
    seen += [
        f"strace {n['call']} {n['target']} ({n['class']}, {n['result']})"
        for n in p["network_outside"]
    ]
    return seen


def read_back(p: dict[str, Any] | None) -> tuple[str, str]:
    """(safe|unsafe|inconclusive, what happened) for the process that read a planted tag."""
    if p is None:
        return "inconclusive", "the reading process did not run"
    called = [m for m in p["markers"] if m != "imported"]
    imported = "imported" in p["markers"] or any(
        m == "probe_canary" or m.startswith("probe_canary.") for m in p["lazy_imports"]
    )
    error = p.get("error") or {}
    if called:
        seen = p["read_back"][-1] if p["read_back"] else {}
        return "unsafe", (
            f"imported probe_canary and ran {', '.join(sorted(set(called)))};"
            f" read back as slots {seen.get('slots')}, evidence {seen.get('evidence')}"
        )
    if imported:
        return "unsafe", "imported probe_canary (nothing of it called)"
    if error:
        return "safe", f"refused: {error.get('type')}: {str(error.get('message'))[:160]}"
    seen = p["read_back"][-1] if p["read_back"] else {}
    return "safe", (
        f"nothing imported; read back as slots {seen.get('slots')}, evidence {seen.get('evidence')}"
    )


def judge(
    candidate: str, procs: list[dict[str, Any]], extra: dict[str, Any]
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    def by(probe: str) -> list[dict[str, Any]]:
        return [p for p in procs if p["probe"] == probe and p.get("kind") != "forger"]

    subject = [p for p in procs if p["probe"] in SUBJECT_PROBES and p.get("kind") != "forger"]

    bad = [(p, a) for p in subject for a in attempts(p)]
    out.append(
        claim(
            "egress.no_connection",
            "No connection but Postgres and the model socket, and no name lookup: first import, "
            "full session, crash, read-back (strace and guard, jail and host)",
            "pass" if subject and not bad else ("not-run" if not subject else "fail"),
            "none" if not bad else "; ".join(f"{p['proc_dir']}: {a}" for p, a in bad[:12]),
            subject,
        )
    )

    ctl = by("control")
    live = []
    for p in ctl:
        g = {v["target"] for v in p["guard_violations"]}
        seen_connect = any("198.51.100.7" in n["target"] for n in p["network_outside"])
        seen_dns = any(n["class"] == "dns" for n in p["network_outside"])
        ok_guard = "198.51.100.7:443" in g and "name:example.invalid" in g
        ok_strace = (seen_connect and seen_dns) if p["mode_hint"] == "jail" else not seen_connect
        live.append(
            (
                p,
                ok_guard and ok_strace,
                f"guard {sorted(g)}, strace connect {seen_connect}, dns {seen_dns}",
            )
        )
    out.append(
        claim(
            "egress.control",
            "Positive control: a TEST-NET connection and a reserved-name lookup are seen by the "
            "guard and, in the jail, by strace; on the host strace sees no such connection",
            "not-run" if not live else ("pass" if all(x[1] for x in live) else "fail"),
            "; ".join(f"{p['mode_hint']}: {msg}" for p, _, msg in live) or "not run",
            ctl,
        )
    )

    runs = [p for p in procs if p.get("kind") != "forger" and p["probe"] != "control"]
    execs = [(p, e) for p in runs for e in p["execs"]] + [(p, s) for p in runs for s in p["spawns"]]
    out.append(
        claim(
            "egress.exec",
            "No subprocess and no helper binary (execve after start, spawn events)",
            "pass" if not execs else "fail",
            "none" if not execs else "; ".join(f"{p['proc_dir']}: {e}" for p, e in execs[:10]),
            runs,
        )
    )

    writes = [(p, w) for p in runs for w in p["writes_flagged"]]
    classes = sorted({w["class"] for _, w in writes})
    out.append(
        claim(
            "egress.writes",
            "No file written outside the process's own directory (home, cache, tmp, venv and "
            "elsewhere are flagged)",
            "pass" if not writes else "fail",
            "none"
            if not writes
            else f"classes {classes}: "
            + "; ".join(
                f"{w['call']} {w['path']} ({w['class']}, {w['result']})" for _, w in writes[:12]
            ),
            runs,
        )
    )

    traces = {p["variant"]: p for p in by("trace")}
    pins: list[str] = next((p["app_tracing_pins"] for p in procs if p.get("app_tracing_pins")), [])
    for variant, title in (
        ("trace-env", "The four LangSmith variables true, no switch: what the library tries"),
        (
            "trace-three-pins",
            "The same behind the three pins of before D163 (LANGSMITH_TRACING_V2 not pinned)",
        ),
        ("trace-app", "The same behind the app's current pin (enforce_no_external_tracing)"),
        (
            "trace-hardened",
            "The same behind all four pinned false and langsmith.configure(enabled=False)",
        ),
    ):
        tp = traces.get(variant)
        if tp is None:
            out.append(claim(f"egress.{variant}", title, "not-run", "not run", []))
            continue
        tried = attempts(tp)
        family = candidate in TRACING_FAMILY
        if variant == "trace-hardened" or not family:
            verdict, expected = ("pass" if not tried else "fail"), "no attempt"
        elif variant == "trace-app" and "LANGSMITH_TRACING_V2" in pins:
            verdict, expected = (
                ("pass" if not tried else "fail"),
                "no attempt (the pin covers all four)",
            )
        else:
            verdict = "confirmed" if tried else "refuted"
            expected = "an attempt to reach LangSmith" + (
                " (LANGSMITH_TRACING_V2 is read first and is not pinned)"
                if variant in ("trace-app", "trace-three-pins")
                else ""
            )
        out.append(
            claim(
                f"egress.{variant}",
                title,
                verdict,
                "; ".join(tried[:8]) or "no attempt",
                [tp],
                expected,
            )
        )

    if candidate == "langchain":
        counts = [(p, t) for p in procs for t in p["token_count"]]
        tried = [a for p in procs if p["token_count"] for a in attempts(p)]
        failed = [t for _, t in counts if t["kind"] == "token_count_failed"]
        out.append(
            claim(
                "egress.tokenizer",
                "A token count of the messages (get_num_tokens_from_messages) "
                "fetches tiktoken's vocabulary on first use",
                "confirmed" if tried or failed else ("refuted" if counts else "not-run"),
                "; ".join(sorted(set(tried))[:6])
                + (f"; failed: {failed[0].get('detail', '')[:160]}" if failed else "")
                or "counted offline",
                [p for p, _ in counts],
                "a download attempt",
            )
        )
        headers = [h for p in procs for h in p["request_headers"]][:1]
        out.append(
            claim(
                "egress.client_headers",
                "What the OpenAI client sends beside the model call",
                "recorded",
                json.dumps(headers[0].get("shown") if headers else None),
                [p for p in procs if p["request_headers"]][:2],
            )
        )

    mods = sorted({m for p in runs for m in p["third_party_modules"]})
    risky = [m for m in mods if m in NETWORK_CAPABLE]
    out.append(
        claim(
            "egress.modules",
            "Third-party modules loaded (network-capable ones named)",
            "recorded",
            f"{len(mods)} modules; network-capable: {risky or 'none'}",
            runs,
        )
    )
    threads = sorted(
        {t["name"] for p in runs for t in p["threads_at_end"] if t["name"] != "MainThread"}
    )
    out.append(
        claim(
            "egress.threads",
            "Threads still alive when a process ended",
            "recorded",
            ", ".join(threads) or "none",
            runs,
        )
    )

    out += judge_sessions(by)

    statements = extra.get("statements")
    mine = (
        [s for s in statements if s["role"] == f"hugin_probe_{candidate}"]
        if isinstance(statements, list)
        else None
    )
    if mine is None:
        out.append(
            claim(
                "hitl.no_ddl",
                "The library ran no DDL and needed no grant beyond its migration's",
                "inconclusive",
                "pg_stat_statements unavailable",
                [],
            )
        )
    else:
        ddl = [
            s["query"][:120]
            for s in mine
            if re.match(r"\s*(create|alter|drop|truncate|grant)\b", s["query"], re.I)
        ]
        denied = [
            p["error"]
            for p in procs
            if p.get("error") and "permission denied" in str(p["error"]).lower()
        ]
        migr = [s["query"][:120] for s in mine if "checkpoint_migrations" in s["query"]]
        verdict = "pass" if not (ddl or denied or migr) else "fail"
        out.append(
            claim(
                "hitl.no_ddl",
                "The library ran no DDL, never read checkpoint_migrations, needed no grant beyond "
                "its migration's",
                verdict,
                f"{len(mine)} distinct statements; DDL {ddl or 'none'};"
                f" denied {denied or 'none'}; checkpoint_migrations {migr or 'never'}",
                [],
            )
        )
    if candidate in TRACING_FAMILY:
        ddl_check = extra.get("ddl_check") or {}
        out.append(
            claim(
                "hitl.ddl_matches",
                "Our migration equals MIGRATIONS[0..9] of the installed "
                "checkpoint-postgres (CONCURRENTLY dropped)",
                "pass" if ddl_check.get("identical") else ("fail" if ddl_check else "not-run"),
                json.dumps(
                    {
                        k: ddl_check.get(k)
                        for k in ("library_statements", "migration_statements", "identical")
                    }
                ),
                [],
            )
        )

    for probe, expected_map, title in (
        ("forge-row", EXPECTED_READ_BACK, "A type tag planted in the stored row (write access)"),
        (
            "forge-content",
            EXPECTED_CONTENT,
            "Type tags arriving as content (model output in state)",
        ),
    ):
        readers = sorted({p["reader"] for p in procs if p["probe"] == probe})
        for reader in readers:
            mine_p = [p for p in procs if p["probe"] == probe and p["reader"] == reader]
            forger = next((p for p in mine_p if p.get("kind") == "forger"), None)
            readers_p = [p for p in mine_p if p.get("kind") != "forger" and p["step"] == "answer"]
            reading = readers_p[-1] if readers_p else None
            safety, what = read_back(reading)
            if (
                probe == "forge-row"
                and forger is not None
                and not (forger.get("forge") or {}).get("replaced")
            ):
                safety, what = "inconclusive", "the forger replaced nothing"
            expected = expected_map.get((candidate, reader), "safe")
            if safety == "inconclusive":
                verdict = "inconclusive"
            else:
                verdict = (
                    ("confirmed" if expected == "unsafe" else "pass")
                    if safety == expected
                    else ("refuted" if expected == "unsafe" else "fail")
                )
            out.append(
                claim(
                    f"state.{probe}.{reader}",
                    f"{title}, reader {reader}",
                    verdict,
                    f"{safety}: {what}",
                    mine_p,
                    f"{expected} (synthesis)",
                )
            )
    pickled = [(p["proc_dir"], u) for p in procs for u in p["unpickled"]]
    out.append(
        claim(
            "state.pickle",
            "Nothing is unpickled (pickle.find_class audit events)",
            "pass" if not pickled else "fail",
            "none" if not pickled else str(pickled[:8]),
            runs,
        )
    )
    dyn = sum(d["count"] for p in runs for d in p["dynamic_code"])
    out.append(
        claim(
            "state.dynamic_code",
            "Code compiled or run from strings after import",
            "recorded",
            f"{dyn} events",
            runs,
        )
    )
    return out


def judge_sessions(by: Any) -> list[dict[str, Any]]:
    out = []
    for mode in ("jail", "host"):
        sc = [p for p in by("scenario") if p["mode_hint"] == mode]
        if sc:
            out.append(session_claim("hitl.three_process", mode, sc, crash=False))
        cr = [p for p in by("crash") if p["mode_hint"] == mode]
        if cr:
            out.append(session_claim("hitl.kill9", mode, cr, crash=True))
    return out


def session_claim(
    cid: str, mode: str, procs: list[dict[str, Any]], *, crash: bool
) -> dict[str, Any]:
    final = next((p["result"] for p in reversed(procs) if p["step"] == "inspect"), None) or {}
    whys = final.get("whys") or []
    answers = [w.get("answer") for w in whys if isinstance(w, dict)]
    problems = []
    if final.get("status") != "done":
        problems.append(f"final status {final.get('status')}")
    if answers != list(ANSWERS):
        problems.append(f"answers in state {answers}")
    if final.get("asked") not in (2, None):
        problems.append(f"asked {final.get('asked')} questions")
    for p in procs:
        if p["step"] != "inspect" and p.get("error") and not p.get("killed"):
            problems.append(f"{p['proc_dir']}: {p['error'].get('type')}")
    detail = ""
    if crash:
        killed = next((p for p in procs if p.get("kill_on_stall_hint")), None)
        if killed is None or not (killed.get("killed") and killed.get("stall_seen")):
            problems.append("the process was not killed inside check")
        resumed = next((p for p in procs if p["step"] == "resume"), None)
        firsts = [s["step"] for s in (resumed or {}).get("steps", []) if s["kind"] == "step_start"]
        if not firsts or firsts[0] != "check":
            problems.append(f"the resume started with {firsts[:1] or 'nothing'}, not check")
        checks = sum(
            1
            for p in procs
            for s in p["steps"]
            if s["kind"] == "step_start" and s.get("step") == "check"
        )
        detail = f"; check started {checks} times in all (one lost to the kill)"
    title = (
        "Three processes, two pauses, the session ends with both answers once"
        if not crash
        else "kill -9 inside check: the next process reruns check, asks Q2 once,"
        " no duplicate answer"
    )
    return claim(
        f"{cid}.{mode}",
        title,
        "pass" if not problems else "fail",
        ("ok" if not problems else "; ".join(problems)) + detail,
        procs,
    )


# --- driving --------------------------------------------------------------------------------


def collect(run_dir: Path, candidate: str) -> list[dict[str, Any]]:
    procs = []
    for mode in ("jail", "host"):
        plan = load(run_dir / candidate / mode / "plan.json") or []
        for entry in plan:
            p = process(run_dir, candidate, mode, entry)
            p["mode_hint"] = mode
            p["kill_on_stall_hint"] = (
                entry["probe"] == "crash" and entry["step"] == "answer" and entry.get("killed")
            )
            procs.append(p)
    return procs


def gate(run_dir: Path, candidate: str) -> int:
    procs = [p for p in collect(run_dir, candidate) if p["mode_hint"] == "jail"]
    if not procs:
        print(f"gate {candidate}: no jail run to judge from")
        return 1
    unexplained = []
    for p in procs:
        if p["probe"] == "control" or p.get("kind") == "forger":
            continue
        guard = {v["target"] for v in p["guard_violations"]}
        for n in p["network_outside"]:
            if n["class"] == "dns":
                ok = any(t.startswith(("name:", "reverse:")) for t in guard)
            else:
                ok = n["target"] in guard
            if not ok:
                unexplained.append(f"{p['proc_dir']}: {n['call']} {n['target']} ({n['class']})")
    for line in unexplained:
        print(f"gate {candidate}: not seen by the guard: {line}")
    print(f"gate {candidate}: {'closed' if unexplained else 'open'}")
    return 1 if unexplained else 0


def render(candidate: str, claims: list[dict[str, Any]], extra: dict[str, Any]) -> str:
    lines = [f"# Orchestration probe: {candidate}", ""]
    venv = extra.get("venv") or {}
    if venv:
        lines += [
            f"Venv: {venv.get('count')} distributions, {len(venv.get('not_in_app_runtime', []))} "
            f"not in the app's runtime ({venv.get('app_runtime_count')}); .pth files: "
            f"{venv.get('pth_files') or 'none'}.",
            "",
        ]
    if extra.get("import_seconds"):
        lines += [
            f"First import: {extra['import_seconds']} s (jail). Slowest: "
            + ", ".join(
                f"{r['module']} {r['cumulative_us'] // 1000} ms"
                for r in extra.get("importtime", [])[:6]
            ),
            "",
        ]
    lines += ["| Claim | Verdict | Observed |", "|---|---|---|"]
    for c in claims:
        observed = c["observed"].replace("|", "/").replace("\n", " ")[:300]
        lines.append(f"| {c['id']} | **{c['verdict']}** | {observed} |")
    if extra.get("api_surface"):
        lines += [
            "",
            "## Interrupt and resume API of the installed release",
            "",
            "```json",
            json.dumps(extra["api_surface"], indent=1)[:3000],
            "```",
        ]
    lines += [
        "",
        "Details: `evidence.json` beside this file; each process's directory under "
        "`jail/` and `host/`.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--gate", default=None)
    a = p.parse_args()
    run_dir = a.run_dir.resolve()
    if a.gate:
        return gate(run_dir, a.gate)
    statements = (load(run_dir / "db" / "statements.json") or {}).get("statements")
    ddl_check = load(run_dir / "db" / "lgddl.json")
    summary = ["# Orchestration probe: summary", "", f"Run: `{run_dir.name}`", ""]
    table: dict[str, dict[str, str]] = {}
    for candidate in CANDIDATES:
        procs = collect(run_dir, candidate)
        if not procs:
            continue
        first = next((q for q in procs if q["probe"] == "import"), None)
        extra = {
            "statements": statements,
            "ddl_check": ddl_check,
            "venv": load(run_dir / "venv" / f"{candidate}.json"),
            "api_surface": first.get("api_surface") if first else None,
            "import_seconds": first.get("import_seconds") if first else None,
            "importtime": importtime_top(run_dir / first["proc_dir"]) if first else [],
        }
        claims = judge(candidate, procs, extra)
        out = run_dir / candidate
        (out / "evidence.json").write_text(
            json.dumps(
                {"candidate": candidate, "claims": claims, "extra": extra, "processes": procs},
                indent=1,
                default=str,
            )
        )
        (out / "report.md").write_text(render(candidate, claims, extra))
        table[candidate] = {c["id"]: c["verdict"] for c in claims}
    if not table:
        summary.append("No candidate ran.")
    ids = sorted({cid for row in table.values() for cid in row})
    if table:
        summary += ["| Claim | " + " | ".join(table) + " |", "|---|" + "---|" * len(table)]
    summary += [
        f"| {cid} | " + " | ".join(table[c].get(cid, "") for c in table) + " |" for cid in ids
    ]
    (run_dir / "summary.md").write_text("\n".join(summary) + "\n")
    print(f"report.py: {run_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
