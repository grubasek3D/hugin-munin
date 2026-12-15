# Orchestration probe (decision 16, empirical step)

**Status, 2026-12-15: built and not run.** The harness, its migrations and its self-test are in this directory, and the dependency wheels were fetched on 2026-11-15 (the list is a file under `var/fetch/` on the author's machine). No probe run has been made: there is no `var/orchestration-probe/runs/` directory, and no candidate has produced a result. The self-test of the harness (`tools/selftest.py`, below) and `ruff check` passed on 2026-12-15. Every table of claims below states what a run would show, not what one showed.

The desk research ranked plain Python first, Burr second and LangGraph fifth. That research is a design note of the author and is not published (decisions D143 and D161, [decisions.md](../../docs/decisions.md)). This probe checks the ranking by observation: five candidates run one scenario, and the probe records what each does to the network, the disk and the stored state. It also gives a working LangGraph implementation of the same scenario, done properly. The author decided on the probe on 2026-11-15.

The public repository starts from a fresh history, so a commit hash in this repository identifies the author's working repository. Paths under `var/` and `.venvs/` are created at run time and are not in the repository.

Five candidates run one scenario:

| # | Candidate | Shape | Module |
|---|---|---|---|
| 1 | plain Python | D.1: a session row, an event table, steps `async (state, llm) -> Outcome` | `harness/cand_plain.py` |
| 2 | Burr 0.43.0 | D.2: `@action`s, `halt_before`, our psycopg 3 persister | `harness/cand_burr.py` |
| 3 | LlamaIndex Workflows 2.26.1 | D.3: event steps, `to_dict()` into our table, the documented checkpoint loop | `harness/cand_llamaindex.py` |
| 4 | LangGraph 1.2.22 | `StateGraph`, `interrupt()`/`Command(resume=)`, `AsyncPostgresSaver` on our connection and our migration's tables, no `setup()`, `durability="sync"`, strict msgpack, tracing switched off | `harness/cand_langgraph.py` |
| 5 | LangChain's idiomatic path | `init_chat_model(model_provider="openai")` (`langchain-openai`), `ChatPromptTemplate` piped into `with_structured_output`, messages state, a token-budget count; candidate 4's graph and checkpointer underneath, because LangChain 1.x keeps persistence and pauses in LangGraph | `harness/cand_langchain.py` |

**The scenario** (`harness/scenario.py`). This is a 5 Why loop on a synthetic prompt, not a
case. The prompt carries the marker `ORCH-PROBE-CANARY-7Q2X`. The loop asks, pauses for a
human answer, checks completeness and loops back. Each step is an async plain function that
calls our own OpenAI-compatible client, `harness/probe_client.py`: one HTTP/1.1 POST over the
model router's unix socket, like the app's provider. The model really answers. The flow
follows a scripted verdict, the same for every candidate: one gap after the first answer,
none after the second. So every session pauses twice and the candidates stay comparable. The
model's own verdict is recorded beside the scripted one.

**Persistence.** Each candidate gets its own schema, `orch_probe_<candidate>`, in the
`hugin_poc` stack. The tables come from our migration, `migrations/<candidate>.sql`. The
candidate's login role, `hugin_probe_<candidate>`, gets only what its statements need: no
CREATE, no DDL, no superuser, the app role's logging settings. The probe never touches
`public`, `hugin_app` or the app's tables. `tools/dbadmin.py` applies the migrations. The
Supabase CLI never sees them, because they are not under `supabase/migrations/`.

## Why the code lives here and not under `var/`

`var/` is the one writable tree in the jail. Code or venvs kept there could be changed by a
jailed candidate. The host would then run the changed files with the network in the host
run, or in the next run. That is the hole the read-only jail closed (security audit F1). So
the harness lives in `research/orchestration-probe/`, read-only in the jail. The venvs live
in `.venvs/`, which is gitignored and also read-only in the jail. `run.sh` rebuilds them
from hashed wheels at every run. Under `var/` there is only data: the wheels, the run
evidence, and the candidates' home and temporary directories. The list that `run.sh`
trusts is the copy in `var/fetch/`, which is read-only in the jail.

## How to run it

Every command runs from the repository root, on the host. Each line is short enough to
paste.

```sh
scripts/fetch-orchestration-probe.sh --resolve-only
scripts/fetch-orchestration-probe.sh
research/orchestration-probe/run.sh --scripted --only plain
research/orchestration-probe/run.sh
research/orchestration-probe/run.sh --only langgraph
research/orchestration-probe/run.sh --drop
```

1. **Fetch** (networked). Start with `--resolve-only`: it resolves the sets,
   prints the files, and downloads nothing. The real run downloads wheels only, each checked
   against two SHA-256 values from the index (the simple index and the JSON API). Each wheel
   is then read as a zip, and nothing in it runs. The run writes
   `var/fetch/orchestration-probe-<UTC>.txt` and prints it for the author's review. A second
   fetch needs `--again`.
2. **Before a run.** The stack must be up (`scripts/supabase-up.sh`). For `--model router`,
   the default, the model router must be up too. `--scripted` tests the plumbing with no
   model. LangChain is skipped in that mode, because its wrapper needs the router.
3. **Run.** `run.sh` does the following, in order:
   - checks the wheels against the trusted list;
   - builds each venv in an empty network namespace, with `--no-index --require-hashes
     --no-deps` and wheels only;
   - writes each venv's inventory;
   - checks LangGraph's DDL;
   - sets up the database;
   - runs every probe in the jail;
   - gates the host run (below), then runs the probes on the host;
   - collects the statements each role sent and sets the roles to NOLOGIN;
   - writes the report.
4. **Read.** Open `var/orchestration-probe/runs/<UTC>/summary.md`, then
   `<candidate>/report.md`. The full records are in `<candidate>/evidence.json`, and each
   process has its own directory under `<candidate>/{jail,host}/`.

## The probes

Every probe process runs under `strace -f -ff`, which records `connect`, `send*`, `bind`,
`socket`, `execve`, and every open-for-write, `mkdir`, `rename`, `unlink`, `link` and
`symlink`. Inside the process, `harness/probe_audit.py` records Python's audit events, and
the app's own egress guard is loaded by path from `app/backend/hugin/core/egress.py`.

The two modes:

- **Jail** (`deploy/devbox/hugin-jail`): the network namespace makes a connection
  impossible. The guard only *records*, so that an attempt reaches the kernel and strace
  shows it.
- **Host**: no network namespace. The guard *enforces*, as the app's does, so an attempt is
  refused before the kernel.

A candidate runs on the host only after the gate (`tools/report.py --gate`) passes. The gate
requires that every attempt strace saw in the jail was also seen by the guard. Such an
attempt is refused in-process on the host. An attempt the guard cannot see would leave the
host, so it closes the gate: a C extension's own socket, or a name resolved inside
`connect`.

Not covered by the gate (noted 2026-12-13): the jail refuses every socket family but
`AF_UNIX`, `AF_INET` and `AF_NETLINK` (`deploy/devbox/jail.conf`; `AF_INET6` since
2026-12-13, user decision D200). An attempt in a refused family, an IPv6 connection among
them, ends at `socket` with `EAFNOSUPPORT`. strace records that call (`sockets_created`), but
there is no `connect` and no address, and the gate does not count it, so a C extension's own
IPv6 connection would pass the gate and be tried on the host. Counting a refused `socket` as
an attempt would close the gate also for a library that only checks for IPv6 at import, as
urllib3 does (`_has_ipv6("::1")`). Open for the author before the first host run.

Each candidate starts with an empty home and temporary directory in each mode. They are
shared by that candidate's processes, so a cache left by one process is found by the next.

| Probe | Processes | Shows |
|---|---|---|
| `import` | 1 | first import on a clean home, `-X importtime`, threads and writes at import, LangGraph's interrupt/resume API surface |
| `control` | 1 | a connection to `198.51.100.7:443` (TEST-NET-2) and a lookup of `example.invalid`: both instruments are live |
| `scenario` | start, answer, answer, inspect | three processes, two pauses, the session completes |
| `crash` | start, answer (SIGKILL inside `check`, after its model call), resume, answer, inspect | the next process reruns `check`, asks Q2 once, and stores no duplicate answer |
| `trace` | 4 × start | the four LangSmith variables `true` plus a dummy key, Burr's old switch, an OTLP exporter on TEST-NET: as is (`trace-env`), behind the three pins of before D163 (`trace-three-pins`), behind the app's pin as it is at run time (`trace-app`), behind the probe's hardening (`trace-hardened`) |
| `forge-row` | start, forger, answer (per reader) | `hugin_probe_forger` rewrites the stored state, replacing two sentinels with each library's own type tags. The tags point at `harness/probe_canary.py`, whose only effect is a marker file. The next process resumes. Did the reader import it or call it? |
| `forge-content` | start, answer (tags inside the stored check, as model output), answer (per reader) | the same, with no database write: can content become a type tag? |

The readers are the ways each library can read state back. Plain Python has `ours`. Burr has
`ours` (D.2, plain JSON) and `burr-serde` (what Burr's own persisters do). LlamaIndex has
`allowlist` (D.3, `JsonSerializer(allowed_types=...)`) and `default`. LangGraph and LangChain
have `strict` (`LANGGRAPH_STRICT_MSGPACK=true`) and `default`.

## Claims, and what pass or fail looks like

Verdicts:

- `pass` / `fail`: what must hold.
- `confirmed` / `refuted`: what the synthesis predicted.
- `recorded`: description only.
- `inconclusive`: the probe could not tell, for example when the forger found no sentinel.

### Section F, "why not LangGraph"

| F | Claim of the synthesis | Probe evidence | Pass / confirmed when | Fail / refuted when |
|---|---|---|---|---|
| 1 | LangGraph works: plain async nodes, our connection, our migration's tables, no `setup()` | `hitl.three_process.*`, `hitl.kill9.*`, `hitl.no_ddl`, `hitl.ddl_matches` (langgraph) | all pass; `pg_stat_statements` shows no DDL and no read of `checkpoint_migrations` (the role has no grant on it) | a session does not complete, a resume repeats an answer, or a permission error or DDL statement shows up |
| 2 | Its mandatory dependencies install LangSmith's tracing client, which switches on from any of four variables; the pin carried from an earlier project (three variables) missed `LANGSMITH_TRACING_V2` | venv inventory (`langsmith` present); `egress.trace-env`, `egress.trace-three-pins`, `egress.trace-app`, `egress.trace-hardened` | `trace-env` and `trace-three-pins` **confirmed**: the guard and strace show an attempt to resolve or reach LangSmith; `trace-app` **pass** once D163's fix is in `egress.py` (each process records the pins it found), **confirmed** before; `trace-hardened` **pass**: none | no attempt in `trace-env` or `trace-three-pins` (refuted). An attempt in `trace-hardened`, or in `trace-app` with all four pinned, is a fail: the switch does not hold |
| 3 | The checkpoint reader rebuilds objects from module and class names; the allow-list is opt-in | `state.forge-row.default`, `state.forge-row.strict` (langgraph, langchain), the serde events | `default` **confirmed**: a `called-touch` and `called-CanaryModel` marker, `probe_canary` imported, a "Deserializing unregistered type" warning; `strict` **pass**: no marker, raw payload back | `default` imports nothing (refuted); `strict` imports (fail) |
| 4 | +28 distributions on a runtime of 24 | `venv/langgraph.json`: `count`, `not_in_app_runtime` | recorded; compare with 41 and 28 | — |
| 5 | The interrupt API changed in each of the last three months | the `import` step's `api_surface` | not observable by running; the installed surface is recorded (`interrupt` signature, `Command`, `GraphOutput`, durability modes, `UnknownInterruptError`) | — |

### Egress inventory (section B)

| Claim | Pass when | Fail when |
|---|---|---|
| `egress.no_connection` | in the import, scenario, crash and read-back processes, strace shows `connect`/`send*` only to `127.0.0.1:54622` and the model socket. Netlink and NSS user lookups are listed as noise. The guard records nothing | any other address, a port-53 packet or a resolver socket in strace, or any guard record |
| `egress.control` | jail: the guard records both targets, and strace shows the connect and a DNS attempt; host: the guard records both, and strace shows no connect | an instrument stays blind: the probe's other egress results are then void |
| `egress.trace-*` | see F2. For plain, Burr and LlamaIndex every variant must show no attempt | an attempt from a candidate that should have none |
| `egress.tokenizer` (langchain) | **confirmed**: `get_num_tokens_from_messages` tries to fetch tiktoken's vocabulary (`openaipublic.blob.core.windows.net`) and fails or is refused | **refuted**: it counts offline |
| `egress.client_headers` (langchain) | recorded: what the OpenAI client sends beside the model call (`User-Agent`, `X-Stainless-*`: OS, architecture, runtime and package versions) | — |
| `egress.exec` | no `execve` after start, no spawn event | a helper binary, e.g. `uname -p` from `platform.processor()` |
| `egress.writes` | no file written outside the process's own directory | anything written to home, cache, tmp, the venv or elsewhere, each path listed |
| `egress.modules`, `egress.threads` | recorded: the third-party modules loaded (network-capable ones named) and the threads alive at exit | — |

### State-safety inventory (section C)

| Claim | Synthesis expects | Verdict |
|---|---|---|
| `state.forge-row.ours` (plain, Burr) | data, or refused by our types | `pass` if nothing imported, `fail` otherwise |
| `state.forge-row.burr-serde` | `__burr_serde__` → `import_module`, a `SecurityWarning` only | `confirmed` if imported and called |
| `state.forge-row.allowlist` (LlamaIndex) | refused: "not in the serializer's allowed types" | `pass` if refused or data |
| `state.forge-row.default` (LlamaIndex) | imported by name | `confirmed` if imported and called |
| `state.forge-row.strict` / `.default` (LangGraph, LangChain) | see F3 | |
| `state.forge-content.*` | LlamaIndex `default` and Burr `burr-serde` unsafe (tags come from content); LangGraph types out of band (dicts stay maps); plain and Burr `ours` keep data | as above. With `allowlist`, a refusal means the session can no longer resume: the content blocks the session, though it runs nothing |
| `state.pickle` | nothing unpickled | `fail` on any `pickle.find_class` event |
| `state.dynamic_code` | recorded | — |

### The pause, the restart and the database (synthesis H.2, H.3)

| Claim | Pass when |
|---|---|
| `hitl.three_process.{jail,host}` | final status `done`, both answers once and in order, two questions asked |
| `hitl.kill9.{jail,host}` | the answer process was killed inside `check` (its stall file seen); the resume process starts with `check`; the session ends with both answers once; `check` started once more than in the clean run (at least once) |
| `hitl.no_ddl` | the role's statements (`db/statements.json`) hold no DDL, no `checkpoint_migrations`; no permission error |
| `hitl.ddl_matches` (LangGraph, LangChain) | `migrations/<c>.sql` equals the installed `MIGRATIONS[0..9]` with `CONCURRENTLY` dropped (`tools/lgddl.py`; `run.sh` stops otherwise) |

## Safety of the probe itself

- **Nothing can leave.** In the jail there is no route. On the host the guard refuses any
  target off the allow-list, and the host run happens only behind the gate. The addresses
  the probe names are TEST-NET-2 (`198.51.100.0/24`), never routed, and `example.invalid`,
  never resolved. The LangSmith key is a dummy of zeros.
- **The planted tags** name `probe_canary` only. It writes a marker file under the run
  directory and does nothing else. The forger runs as its own role, which may select and
  update the state tables and nothing more.
- **The model key** is read through the app's secret source by the app's own interpreter. It
  stays in memory, reaches the probe processes in their environment, and is never logged.
  The probe's client sends it last in the request head. strace prints only the first 48
  bytes of a send.
- **The data** is a synthetic prompt with a marker, stored in the probe's schemas and
  under `var/`. `run.sh --drop` removes the schemas and the roles.

## What this probe cannot see

- Network code that bypasses both Python's socket module and the syscalls traced. None is
  known; strace covers C and Rust code that uses the libc socket calls.
- A name that a library resolves inside `connect()` on the host. The guard's documented gap
  is closed for the host run only by the jail gate.
- Behaviour that depends on another model, on a long-lived process (days-long pauses are
  simulated by process boundaries), or on versions other than the pinned ones.
- langchain 1.5.0 and langchain-openai 1.8.0 were taken from the LangChain repository's
  main branch on 2026-11-15 and not checked against the index. `--resolve-only` shows
  whether they exist.

## Self-test of the harness (no candidate, no network)

```sh
python3.12 -I research/orchestration-probe/tools/selftest.py
```

Lint and types:

```sh
cd research/orchestration-probe
../../app/backend/.venv/bin/ruff check .
```
