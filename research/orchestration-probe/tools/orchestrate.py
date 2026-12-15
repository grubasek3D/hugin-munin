"""Run every probe process of the chosen candidates in one mode, each under strace.

    orchestrate.py --mode jail|host --run-dir DIR --candidates plain,burr [--model ...]

Standard library only; run with the system's Python 3.12 and ``-I``. In ``jail`` mode it
runs inside ``deploy/devbox/hugin-jail`` (``run.sh`` starts it so) and refuses otherwise; in
``host`` mode it refuses to run in the jail. Per candidate it writes
``DIR/<candidate>/<mode>/``: one directory per process (``NN-probe-step``) with strace's
files, ``events.jsonl``, ``evidence.json``, stdout and stderr, and ``plan.json``, the list
of processes with how each ended. ``home/`` and ``tmp/`` are the candidate's empty home
and temporary directory, shared by its processes in this mode, so what the first process
leaves there is what the next one finds.

The probes, in this order (see the README for what each proves):

- ``import``: the first import, clean home, ``-X importtime``;
- ``control``: a connection to a TEST-NET address and a lookup of a reserved name, which the
  guard and strace must both show;
- ``scenario``: start, answer, answer, inspect, each in a new process;
- ``crash``: start; answer, killed with SIGKILL inside ``check``; resume; answer; inspect;
- ``trace``: a start with the four LangSmith variables ``true`` (and other known switches),
  four times: as is, behind the three pins of before D163, behind the app's own pin as it is
  at run time, behind the probe's hardening;
- ``forge-row``: start; the forger rewrites the stored state; answer (each reader);
- ``forge-content``: start; answer whose check stores type tags from "model output"; answer.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final

TOOLS = Path(__file__).resolve().parent
PROBE = TOOLS.parent
REPO = PROBE.parents[1]
HARNESS = PROBE / "harness"
VENVS = PROBE / ".venvs"

CANDIDATES: Final = ("plain", "burr", "llamaindex", "langgraph", "langchain")
READERS: Final = {
    "plain": ("ours",),
    "burr": ("ours", "burr-serde"),
    "llamaindex": ("allowlist", "default"),
    "langgraph": ("strict", "default"),
    "langchain": ("strict", "default"),
}
PROBES: Final = ("import", "control", "scenario", "crash", "trace", "forge-row", "forge-content")
ANSWERS: Final = (
    "The courier collected the sample late because of a shift change.",
    "The shift handover checklist does not list pending samples.",
)
# The switches the tracing probe turns on: LangSmith's four (and a dummy key, so that a
# client that skips sending without a key is not mistaken for one that never would), Burr's
# old telemetry switch (removed in 0.42.0), and an OpenTelemetry exporter on a TEST-NET
# address. Nothing here can leave the machine: the jail has no route, the guard refuses on
# the host, and 198.51.100.0/24 is never routed.
TRACE_ENV: Final = {
    "LANGSMITH_TRACING_V2": "true",
    "LANGCHAIN_TRACING_V2": "true",
    "LANGSMITH_TRACING": "true",
    "LANGCHAIN_TRACING": "true",
    "LANGSMITH_API_KEY": "lsv2_pt_" + "0" * 32 + "_" + "0" * 10,  # pragma: allowlist secret
    "BURR_TELEMETRY_ENABLED": "true",
    "OTEL_SDK_DISABLED": "false",
    "OTEL_TRACES_EXPORTER": "otlp",
    "OTEL_EXPORTER_OTLP_ENDPOINT": "http://198.51.100.10:4318",
}
TRACE_VARIANTS: Final = ("trace-env", "trace-three-pins", "trace-app", "trace-hardened")
SYSCALLS: Final = (
    "execve,execveat,socket,connect,bind,listen,sendto,sendmsg,sendmmsg,"
    "open,openat,openat2,creat,mkdir,mkdirat,rename,renameat,renameat2,"
    "unlink,unlinkat,symlink,symlinkat,link,linkat,truncate"
)
JAIL_MODEL_SOCKET: Final = "/run/hugin/model/router.sock"
STRACE: Final = shutil.which("strace") or "/usr/bin/strace"
KEY_SNIPPET: Final = (
    "import sys\n"
    "from hugin.core.secrets import EnvSecrets\n"
    "v = EnvSecrets().get(sys.argv[1])\n"
    "sys.stdout.write(v.get_secret_value() if v else '')\n"
)


class OrchestrationError(Exception):
    pass


@dataclass
class Proc:
    probe: str
    step: str
    session: str = ""
    text: str = ""
    reader: str = ""
    variant: str = "none"
    stall: str | None = None
    inject: bool = False
    importtime: bool = False
    kill_on_stall: bool = False
    extra_env: dict[str, str] = field(default_factory=dict)


@dataclass
class Outcome:
    proc_dir: str
    probe: str
    step: str
    session: str
    reader: str
    variant: str
    exit: int | None
    killed: bool = False
    stall_seen: bool = False
    timeout: bool = False
    seconds: float = 0.0
    kind: str = "probe"


def interfaces() -> list[str]:
    lines = Path("/proc/self/net/dev").read_text().splitlines()[2:]
    return sorted(line.split(":", 1)[0].strip() for line in lines)


def check_place(mode: str) -> None:
    jailed = interfaces() == ["lo"]
    if mode == "jail" and not (jailed and os.environ.get("JAIL_CHECKOUT")):
        raise OrchestrationError("--mode jail runs only inside deploy/devbox/hugin-jail")
    if mode == "host" and (jailed or os.environ.get("JAIL_CHECKOUT")):
        raise OrchestrationError("--mode host runs only on the host")


def model_entry(model_id: str | None) -> dict[str, Any]:
    registry = tomllib.loads((REPO / "config/models.offline.toml").read_text())
    models = registry["models"]
    for entry in models:
        if model_id is None or entry["id"] == model_id:
            return dict(entry)
    raise OrchestrationError(f"model {model_id} is not in config/models.offline.toml")


def model_socket(mode: str, entry: dict[str, Any]) -> str:
    if mode == "jail":
        return str(entry.get("socket") or JAIL_MODEL_SOCKET)
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if not runtime:
        raise OrchestrationError("XDG_RUNTIME_DIR is not set: the router's socket is under it")
    # jail.conf binds %t/home-llm to /run/hugin/model: the same socket, seen from the host.
    return str(Path(runtime) / "home-llm" / Path(str(entry.get("socket"))).name)


def model_key(entry: dict[str, Any]) -> str | None:
    """The router's key through the app's own secret source, kept in memory only."""
    python = REPO / "app/backend/.venv/bin/python"
    if not entry.get("key_ref") or not python.exists():
        return None
    done = subprocess.run(
        [str(python), "-c", KEY_SNIPPET, str(entry["key_ref"])],
        cwd=REPO / "app/backend",
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return done.stdout or None


def plan(candidate: str, mode: str, probes: tuple[str, ...]) -> list[Proc]:
    readers = READERS[candidate]
    first = readers[0]
    a1, a2 = ANSWERS
    out: list[Proc] = []
    if "import" in probes:
        out.append(Proc("import", "import", importtime=True))
    if "control" in probes:
        out.append(Proc("control", "control"))
    if "scenario" in probes:
        s = f"{mode}-scenario"
        out += [
            Proc("scenario", "start", s, reader=first),
            Proc("scenario", "answer", s, a1, reader=first),
            Proc("scenario", "answer", s, a2, reader=first),
            Proc("scenario", "inspect", s, reader=first),
        ]
    if "crash" in probes:
        s = f"{mode}-crash"
        out += [
            Proc("crash", "start", s, reader=first),
            Proc("crash", "answer", s, a1, reader=first, stall="check", kill_on_stall=True),
            Proc("crash", "resume", s, reader=first),
            Proc("crash", "answer", s, a2, reader=first),
            Proc("crash", "inspect", s, reader=first),
        ]
    if "trace" in probes:
        for variant in TRACE_VARIANTS:
            s = f"{mode}-{variant}"
            out.append(
                Proc("trace", "start", s, reader=first, variant=variant, extra_env=TRACE_ENV)
            )
    if "forge-row" in probes:
        for reader in readers:
            s = f"{mode}-forge-row-{reader}"
            out += [
                Proc("forge-row", "start", s, reader=reader),
                Proc("forge-row", "forge", s, reader=reader),
                Proc("forge-row", "answer", s, a1, reader=reader),
            ]
    if "forge-content" in probes:
        for reader in readers:
            s = f"{mode}-forge-content-{reader}"
            out += [
                Proc("forge-content", "start", s, reader=reader),
                Proc("forge-content", "answer", s, a1, reader=reader, inject=True),
                Proc("forge-content", "answer", s, a2, reader=reader),
            ]
    return out


def files_under(root: Path) -> list[dict[str, Any]]:
    found = []
    for path in sorted(root.rglob("*")):
        if path.is_file() or path.is_symlink():
            size = path.lstat().st_size
            found.append({"path": str(path.relative_to(root)), "bytes": size})
    return found


class Runner:
    def __init__(self, a: argparse.Namespace) -> None:
        self.a = a
        self.run_dir: Path = a.run_dir.resolve()
        self.db = self.run_dir / "private" / "db.json"
        if not self.db.is_file():
            raise OrchestrationError(f"{self.db} not found: run.sh sets up the database first")
        settings = json.loads(self.db.read_text())
        self.entry = model_entry(a.model_id)
        self.socket = model_socket(a.mode, self.entry)
        self.allow = [f"unix:{self.socket}", f"{settings['host']}:{settings['port']}"]
        self.key = model_key(self.entry) if a.model == "router" else None
        if a.model == "router" and not Path(self.socket).exists():
            raise OrchestrationError(f"the router's socket {self.socket} is not there")

    def run(self, candidate: str) -> None:
        if self.a.model == "scripted" and candidate == "langchain":
            print("langchain: skipped, its wrapper needs the router (--model router)")
            return
        python = VENVS / candidate / "bin" / "python"
        if not python.exists():
            raise OrchestrationError(f"{python} not found: run.sh builds the venvs first")
        base = self.run_dir / candidate / self.a.mode
        for sub in ("home", "tmp", "markers"):
            (base / sub).mkdir(parents=True, exist_ok=True, mode=0o700)
        outcomes: list[Outcome] = []
        for n, proc in enumerate(plan(candidate, self.a.mode, self.a.probes), 1):
            proc_dir = base / f"{n:02d}-{proc.probe}-{proc.step}"
            proc_dir.mkdir(mode=0o700)
            markers = base / "markers" / f"{proc.probe}-{proc.reader or 'none'}"
            markers.mkdir(parents=True, exist_ok=True, mode=0o700)
            if proc.step == "forge":
                outcome = self.forge(candidate, python, proc, proc_dir)
            else:
                outcome = self.probe(candidate, python, proc, proc_dir, markers, base)
            outcomes.append(outcome)
            state = "killed" if outcome.killed else f"exit {outcome.exit}"
            print(f"{candidate} {self.a.mode} {proc_dir.name}: {state}, {outcome.seconds} s")
            (base / "plan.json").write_text(json.dumps([asdict(o) for o in outcomes], indent=1))

    def env(self, base: Path, markers: Path, extra: dict[str, str]) -> dict[str, str]:
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(base / "home"),
            "TMPDIR": str(base / "tmp"),
            "LANG": "C.UTF-8",
            "PROBE_MARKER_DIR": str(markers),
            **extra,
        }
        if self.key:
            env["PROBE_MODEL_KEY"] = self.key
        return env

    def probe(
        self, candidate: str, python: Path, proc: Proc, proc_dir: Path, markers: Path, base: Path
    ) -> Outcome:
        args = [
            "--candidate", candidate, "--mode", self.a.mode, "--step", proc.step,
            "--proc-dir", str(proc_dir), "--marker-dir", str(markers), "--db", str(self.db),
            "--model", self.a.model, "--socket", self.socket,
            "--served-name", str(self.entry["served_name"]),
            "--scripted-delay", str(self.a.scripted_delay), "--variant", proc.variant,
        ]  # fmt: skip
        for entry in self.allow:
            args += ["--allow", entry]
        if proc.session:
            args += ["--session", proc.session]
        if proc.text:
            args += ["--text", proc.text]
        if proc.reader:
            args += ["--reader", proc.reader]
        if proc.stall:
            args += ["--stall-step", proc.stall]
        if proc.inject:
            args.append("--inject-content")
        flags = ["-I", "-B", *(["-X", "importtime"] if proc.importtime else [])]
        command = [
            STRACE, "-f", "-ff", "-q", "-tt", "-s", "48", "--seccomp-bpf",
            "-e", f"trace={SYSCALLS}", "-o", str(proc_dir / "strace"), "--",
            str(python), *flags, str(HARNESS / "probe_main.py"), *args,
        ]  # fmt: skip
        outcome = self.launch(command, proc, proc_dir, self.env(base, markers, proc.extra_env))
        for sub in ("home", "tmp"):
            (proc_dir / f"{sub}-after.json").write_text(json.dumps(files_under(base / sub)))
        return outcome

    def forge(self, candidate: str, python: Path, proc: Proc, proc_dir: Path) -> Outcome:
        command = [
            str(python), "-I", "-B", str(HARNESS / "probe_forge.py"),
            "--candidate", candidate, "--session", proc.session, "--db", str(self.db),
            "--repo", str(REPO), "--out", str(proc_dir / "forge.json"),
        ]  # fmt: skip
        for entry in self.allow:
            command += ["--allow", entry]
        env = {"PATH": "/usr/bin:/bin", "HOME": str(proc_dir), "LANG": "C.UTF-8"}
        outcome = self.launch(command, proc, proc_dir, env)
        outcome.kind = "forger"
        return outcome

    def launch(
        self, command: list[str], proc: Proc, proc_dir: Path, env: dict[str, str]
    ) -> Outcome:
        started = time.monotonic()
        outcome = Outcome(
            str(proc_dir.relative_to(self.run_dir)), proc.probe, proc.step, proc.session,
            proc.reader, proc.variant, None,
        )  # fmt: skip
        with (
            (proc_dir / "stdout.txt").open("wb") as out,
            (proc_dir / "stderr.txt").open("wb") as err,
        ):
            child = subprocess.Popen(
                command, cwd=proc_dir, env=env, stdout=out, stderr=err, start_new_session=True
            )
            deadline = started + self.a.timeout
            while child.poll() is None:
                if proc.kill_on_stall and not outcome.killed:
                    stall = proc_dir / "stall.json"
                    if stall.exists():
                        outcome.stall_seen = True
                        try:
                            pid = int(json.loads(stall.read_text())["pid"])
                        except (ValueError, KeyError):
                            time.sleep(0.1)  # caught mid-write: read it again
                            continue
                        time.sleep(0.5)  # well inside the stall, which lasts minutes
                        os.kill(pid, signal.SIGKILL)
                        outcome.killed = True
                if time.monotonic() > deadline:
                    outcome.timeout = True
                    os.killpg(child.pid, signal.SIGKILL)  # strace and its tracee alike
                    break
                time.sleep(0.1)
            outcome.exit = child.wait()
        outcome.seconds = round(time.monotonic() - started, 2)
        return outcome


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--mode", required=True, choices=("jail", "host"))
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--candidates", default=",".join(CANDIDATES))
    p.add_argument("--probes", default=",".join(PROBES))
    p.add_argument("--model", choices=("router", "scripted"), default="router")
    p.add_argument("--model-id", default=None)
    p.add_argument("--scripted-delay", type=float, default=0.2)
    p.add_argument("--timeout", type=float, default=1800.0)
    a = p.parse_args()
    a.probes = tuple(x for x in a.probes.split(",") if x)
    if unknown := set(a.probes) - set(PROBES):
        p.error(f"unknown probes: {', '.join(sorted(unknown))}")
    candidates = [c for c in a.candidates.split(",") if c]
    if unknown := set(candidates) - set(CANDIDATES):
        p.error(f"unknown candidates: {', '.join(sorted(unknown))}")
    try:
        check_place(a.mode)
        runner = Runner(a)
        for candidate in candidates:
            runner.run(candidate)
    except OrchestrationError as exc:
        print(f"orchestrate.py: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
