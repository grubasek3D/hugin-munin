# Threat model

> **Second version, 2026-12-12, corrected the same day after an independent review, on 2026-12-13 after a second review by another agent, and again that day after a further review by another agent.** The last correction narrowed the claim of section 1 and added threats 20 to 25 and section 10. AI agents wrote it from a first draft of 2026-12-11; agents that had not written it reviewed it. Claims about code and configuration name the file they rest on. Results give their date and, where the script prints one, their run id.
>
> Paths are relative to the repository root. `hugin/` means `app/backend/hugin/` and `tests/` means `app/backend/tests/`. "Router repository" marks a file in the model router's own repository, which is separate from this one. The codes M1 to M3 and L1 to L10 are the findings listed in [security.md](security.md#known-limitations).

## 1. Scope and claim

**The claim.** In its single-machine topology, the jailed app, the jailed model router and the two stores send no case data to another host. This holds for commands started through the jail wrapper, `deploy/devbox/hugin-jail`, while the firewall unit's rules and a host firewall are in place. The app and the router each run in a network jail whose only interface is loopback. The stores sit on a Docker bridge. An IPv4 firewall chain rejects every packet they send towards another network and drops every packet that another network sends to them; IPv6 is off on that bridge. The chain does not see traffic from the stores to the host's own addresses; only the host's firewall stops that (threat 9). The app fetches nothing at run time. A canary test checks that marked case text appears, in the places it scans, only in the two places designed to hold it: the call log and the case store. There are three named exceptions: the browser a person uses to view the explorer, the development tools, and project code that runs on the host without the jail.

"Case data" means the case documents, every prompt and answer of the model, the facts and quotes derived from them, and the query texts and vectors made from them. "Leaves the machine" means that the app, the router or a store sends it through a network interface to another host. Another program on the machine that gets case text from one of them and sends it on is outside the claim (threats 15 and 23).

**What the claim covers.** The runtime of topology 1 on the development machine: the `python -m hugin` commands and the explorer API in the app's jail, the model router in its jail (router repository), and Neo4j and the Supabase project `hugin_poc` behind their bridge. All data is synthetic and is handled as if it were real ([data.md](data.md)).

**Named exceptions.**

- **The viewing browser.** `scripts/explorer-view.sh` starts Brave on the host, with the host's network, on a page that shows case text. The author chose on 2026-12-12 to name it as an exception rather than jail it, and to leave Brave's settings as they are (threat 11).
- **Development tools.** The data rule binds the app's runtime, not the tools used to build it (decision 15, [decisions.md](decisions.md)). Claude Code sends what it reads to a hosted model. It has read the synthetic cases, and its settings deny `.env`, `data/` and `secrets/` but not `var/`, so it can read the call log. A hosted model also wrote the cases. Real data is kept out of every tool by rule only; no control keeps the tools away from the runtime's files.
- **Project code on the host.** Start scripts, the page's build, the quality gates and the commit hooks run under the user's account, with the network and without the jail. The packages they load could read the call log and send it out (threat 21).

**Outside the claim.**

- **The app started without the jail.** It runs, with the host's network and no warning (threat 20).
- **The Supabase CLI**, which starts the Postgres stack. Its own jail holds Docker's socket, and with it root's rights on the host (threat 16).
- **The orchestration probe** (`research/orchestration-probe/`), an experiment that can run candidate libraries on the host (threat 12).
- **A remote model.** The allow-list accepts any IP literal (`hugin/core/egress.py`), so only the jail keeps topology 1 local. Topology 3 sends case text to another host by design.
- **The router on the LAN.** The router repository documents a LAN bind, which needs a key and a firewall rule. It is off.
- **Viewing from another machine.** There is no supported way. An SSH tunnel once described in the development rules never worked (the machine runs no SSH server) and was removed from the rules, the scripts and their output on 2026-12-12; a unit test checks that `scripts/explorer-api.sh` prints no `ssh` command.
- **Theft or disposal of the machine.** Neither repository encrypts data at rest. The partition that holds `var/` is plain ext4; only swap is encrypted (observed on 2026-12-11).
- **Confidentiality between local accounts** is partial (threats 10, 15 and 23). **Clinical correctness** is out of scope; only provenance is in scope (threat 13).

The claim is a property of the code and configuration at a given commit, shown by tests on a given date. It is not a certification.

**The egress run of 2026-12-12, started 04:16:43 UTC** (the script prints no run id; the start time identifies the run), on `qwen4-35b-a3b`: 71 tests passed in the jail; the router's journal held 0 marker lines in 132. Both container logs had no line in the time window, so they could not have shown a marker; the script warned of it. A run from 02:52:43 UTC that night gave the same result. Both used the jail as it was before the settings of section 2. A third run, started 04:52:35 UTC at commit `cd6f954`, used them: 82 tests passed (11 of them new, for those settings), and the journal held 0 marker lines in 122; the container logs again had no line in the window.

## 2. System and trust boundaries

```mermaid
flowchart LR
    subgraph HOST["Development machine (topology 1)"]
        TD["testdata/cases/<br/>case documents (input)"]
        subgraph JAIL["App jail: systemd user unit, lo only,<br/>read-only except var/"]
            APP["python -m hugin<br/>CLI and explorer API"]
            CL[("call log<br/>var/calllog/*.jsonl")]
        end
        subgraph RJ["Router jail (router repository): lo only,<br/>read-only, socket directory 0700"]
            LLM["llama.cpp router<br/>chat model + embedder, GPU"]
        end
        subgraph BR["Docker bridge br-hugin-poc, chain HUGIN-POC"]
            NEO[("Neo4j case store<br/>var/neo4j/data")]
            PG[("Postgres + pgvector<br/>procedure chunks, vectors")]
        end
        BRAVE["Viewing browser on the host network<br/>(named exception)"]
        OTHER["other local accounts, tools,<br/>web pages in a browser"]
    end
    NET["LAN and Internet"]
    TD --> APP
    APP -->|"unix socket router.sock"| LLM
    APP -->|"socat bridge 54630"| NEO
    APP -->|"socat bridge 54622"| PG
    APP --> CL
    BRAVE -->|"127.0.0.1:54680 while viewing,<br/>then a 0600 unix socket"| APP
    OTHER -->|"127.0.0.1:8081 bridge, no key"| LLM
    BRAVE -.->|"host network"| NET
    BR -.->|"rejected / dropped"| NET
    JAIL -.->|"no interface"| NET
    RJ -.->|"no interface"| NET
```

**The app** is one Python package, run as a CLI and as a read-only FastAPI app. The `python -m hugin` commands and the API run `startup()` first (`hugin/core/startup.py`): the jail check, tracing pinned off, the Neo4j driver's DEBUG log filtered, the egress guard installed. Three entry modules make their own checks instead ([architecture.md](architecture.md)): `hugin.retrieval.proposal_apply` (on the host, no socket of its own, a jailed preflight), `hugin.graph.admin` and `hugin.retrieval.app_role`.

**The model router** is llama.cpp's server in router mode, holding one model at a time. Its jail, `systemd/home-llm-router-jail.service` (router repository), is a systemd user unit with loopback only; `scripts/serve-router.sh` (router repository) refuses to start if any other interface exists. It listens on a unix socket in a 0700 directory. `/run`, `/tmp` and the home directories are emptied and the file system is read-only. The data tree is an empty tmpfs with only the engine, the presets, the weights and the embedder bound back, so the router cannot read this repository's call log or `.env`. Host tools reach it on `127.0.0.1:8081` through a `systemd-socket-proxyd` bridge with the same walls (`systemd/home-llm-bridge@.service`).

The chat model is Qwen4 (`qwen4-35b-a3b`), named once as `[roles] chat` in `config/models.toml`. Since 2026-12-12 the router's live preset lists only the Qwen4 models and the embedder. Systemd drop-ins on the development machine pick the engine build and the preset and, since 2026-12-13, set `LimitCORE=0` and the allowed web origin (threat 15). They are outside the router repository, so the repository alone does not describe the live router in full.

**Trust boundaries:** (1) the app jail's walls; (2) the router jail's walls, around a router shared with other local clients on the same machine; (3) the store bridge's firewall chain; (4) the way in: the API's unix socket and, while a person views the page, a loopback TCP bridge; (5) the host, with the user's account, the project code that runs there, other local accounts and the development tools; (6) the Supabase CLI's network jail, which holds Docker's socket (`deploy/devbox/supabase-jail.conf`) and with it root's rights on the host.

**Where case data lives.**

| Place | What | Protection | Designated? |
|---|---|---|---|
| `testdata/cases/*/sources/` | input documents, identity values as `${name}` placeholders | none beyond git; readable by every local account | input |
| `var/calllog/` | every model request and answer, verbatim | 0700 directory, 0600 files, opened so that a planted symbolic link is refused (`O_NOFOLLOW`, `hugin/calllog/jsonl.py`) | yes |
| `var/neo4j/data` | case models, verbatim quotes, candidate deviations | `var/neo4j` 0700; container cut off | yes |
| Postgres (`hugin_poc`) | procedure chunks and vectors; query vectors in transit only | role `hugin_app`, no bound values logged (`hugin/retrieval/store.py`) | no case text by design |
| `var/ingest/`, `var/retrieval/`, `var/score/`, `var/echo/`, `var/candidates/` | ids, offsets, hashes, counts, minutes | 0700 run directories | no case text by design |
| `var/e2e/`, the throwaway browser profile | the trace, screenshot and page snapshot of a failed end-to-end test; rendered pages in the profile | `var/` 0700; a passing test leaves no trace or screenshot | **no: outside the two stores (L3)** |
| `testdata/recorded-run/` | call-log lines and the run record of one ingest of the synthetic case 1 | none; published on purpose (section 10) | a copy of the call log |
| Memory | the app; the router and GPU memory (prompts, the model's cache of processed prompt tokens, per-request "slot" state); store buffers; the browser | process isolation only | — |

**The app jail's settings of 2026-12-12** (`deploy/devbox/jail.conf`; the `--serve` proxy gets the same lines):

- `PrivateUsers=yes` names the user namespace that every systemd user unit already has: the user's own ids mapped to themselves alone. That namespace keeps a jailed process out of `/proc/PID/root`, `environ` and the `fd` links of the user's other processes. In a user unit the line changes nothing observable. It keeps the namespace if the lines move into a system unit, which gets none implied.
- `RestrictAddressFamilies=AF_UNIX AF_INET AF_NETLINK` refuses every other socket family; without it, `AF_INET6`, `AF_VSOCK` and `AF_ALG` open in the jail. Narrowed on 2026-12-13 by the author's decision: only tests needed `AF_INET6`, two in the jail and one unit test. The two jail tests now check that an IPv6 socket is refused, and the unit test uses a stand-in for one. The app needs `AF_UNIX` (the model router's socket, the store bridges, the API's socket) and `AF_INET` (the jail's own loopback, `127.0.0.1`: the database and graph store clients through the bridges, the end-to-end API and the browser calling it). The tests that run `ip` and `iptables` in namespaces of their own need `AF_NETLINK`, the kernel's routing interface; they are unit tests, and the unit suite also runs in the jail. `AF_NETLINK` is kept for those tests and it is not free. The jail sets no `RestrictNamespaces=`, so a jailed process can open a new user and network namespace, hold `CAP_NET_ADMIN` there, and reach the kernel's netfilter and routing netlink interfaces. That is kernel attack surface; using it needs a kernel bug, not a configuration error. In a jail without `AF_NETLINK`, name lookups, `curl`, Node and Chromium loading a page from `127.0.0.1` all worked in a probe (2026-12-13). So "the app does not need it" rests on that probe of a jail without netlink; the end-to-end run of 2026-12-13 was made with netlink allowed and does not add to it. Splitting the namespace tests into a jail of their own, so that the app's jail has neither netlink nor a user namespace, is not done.
- `SystemCallArchitectures=native` closes the 32-bit system-call table, which the family filter does not cover. There is no other system-call filter.
- `LimitCORE=0`: no core dump, and no jailed process can raise the limit. The host pipes core dumps to its crash reporter, apport, which skips a process in another mount namespace. A deliberate crash in the jail left no core file in the checkout or in `/var/crash`, with the limit and without it. A crash outside the jail was not tried. Whoopsie, Ubuntu's uploader of crash reports, is not installed.
- `var/` is made 0700 by `hugin-jail`, the scripts and the app's stores, and each refuses a looser `var/`.
- Playwright keeps a trace, a screenshot and a page snapshot for a failed test only. A failed test therefore leaves case text in `var/e2e`, and its message in `results.json` can quote the page.

How they were checked, on 2026-12-12. Unit tests pin each line. In a jail started from a separate working copy, `tests/test_jail.py` passed 74 tests (model ping and four `.git` checks deselected), and four more test files passed 141. With the old `jail.conf`, 5 of the new tests failed and the two namespace tests passed. An independent tester removed each line in turn: the families, the 32-bit table and the core limit took effect, and `PrivateUsers=yes` made no difference. On the merged code at `cd6f954`, `scripts/e2e.sh` (7 tests passed), `scripts/check-explorer-api.sh` (exit 0) and `scripts/egress-run.sh` (82 passed, section 1) ran with these settings. `scripts/check-fresh-install.sh` failed at its egress stage: a fresh clone has no `NEO4J_PASSWORD`, which the ingest canary test needs. That is a fault of the fresh clone, not of the settings. The router's jail kept the host's core limit that day, soft 0 and hard unlimited; since 2026-12-13 a drop-in on the development machine sets `LimitCORE=0` there too.

How the three families were checked, on 2026-12-13, in a jail started from a separate working copy. The whole unit suite passed in it, and so did `tests/test_jail.py` with five more test files (295 tests; the model ping and the `.git` checks deselected). `tests/test_jail.py` now tries every family number and expects exactly `AF_UNIX`, `AF_INET` and `AF_NETLINK` to get past the filter. In a probe, `curl`, Node and Playwright's headless Chromium loaded a page from the jail's loopback, and a `--serve` proxy answered for a fake API. The end-to-end suite, `scripts/egress-run.sh` and `scripts/check-explorer-api.sh` need the main checkout's stored run and logins, so they ran from the main checkout. On commit `9445c2f`, with the three families, the jail tests passed (81, the model ping deselected), the end-to-end suite passed (7; its run directory held no screenshot, trace or page snapshot), `scripts/check-explorer-api.sh` ended with exit 0, and `scripts/egress-run.sh`, started 2026-12-13 02:32:07 UTC, passed 85 tests with 0 marker lines in the router's journal and the two store logs. All of these ran with `AF_NETLINK` allowed, so they show that the app works with the three families, not that it needs netlink.

## 3. Assets and actors

**Assets:** the case documents and everything derived from them; the call log, the evidence for a data protection officer and the largest store of verbatim case text; the case store, whose quotes a reviewer signs against; the secrets in `.env`; the case model's provenance; code the host runs later (git hooks, `.venv`, scripts); test evidence under `var/`.

**Actors and sources.** The model and the router are untrusted: the model's output is data, never a command, and the router parses untrusted input in C++. Case documents are untrusted input, prompt injection included. A compromised dependency is hostile code: in the jail when the app loads it, and on the host, with the network, when a script, a build or a test loads it there (threat 21). Model weights are untrusted files. The operator is careless: ambient variables, a wrong configuration, a forgotten bridge. Another local account, or a web page in the user's browser, can reach anything on loopback. The router also serves other local clients on the same machine.

## 4. Threats and controls

Each row follows a data flow of section 2. The letters are from STRIDE: I is disclosure, T tampering, E elevation of privilege, R repudiation. Denial of service is out of scope, beyond explicit timeouts and one model call at a time. **GAP** marks a control that has no test or does not exist.

| # | Threat | Control, where enforced | Tested by | Residual risk |
|---|---|---|---|---|
| 1 | I: the app or a library opens a connection out | Own network namespace with `lo` only (`deploy/devbox/jail.conf`). `hugin-jail` refuses to run a command unless `lo` is the only interface, and so does the app in the jail (`require_no_network`, `hugin/core/egress.py`). `jail.conf` switches the app's check on, and the caller's shell cannot switch it off | `tests/test_jail.py`, run in the jail (interface, routes, name lookup, socket families, 32-bit calls); `tests/test_egress.py`; `tests/test_deploy.py` | `AF_UNIX`, `AF_INET` and `AF_NETLINK` stay open (`AF_INET6` is refused since 2026-12-13); only the empty namespace and the emptied directories keep the first two local. `AF_NETLINK` with an open user namespace reaches the kernel's netfilter and routing interfaces in a namespace of the process's own (see section 2). Without the jail the app's check is off (threat 20). In a user unit, systemd can drop a setting with only a log line; the checks from inside show whether it took (L5) |
| 2 | E/I: a jailed process reaches an unjailed daemon through a unix socket | `/run`, `/tmp` and `/home` emptied; only the router's socket directory bound back. The user namespace that every user unit has keeps `/proc/PID/root` of the user's other processes closed; `PrivateUsers=yes` only names it | `tests/test_jail.py` (`test_daemon_sockets_are_out_of_reach`, `test_the_users_other_processes_are_out_of_reach`, and two more); they pass with or without that line | The jail shares the host's process namespace, so host command lines are visible. **GAP.** The user's terminals under `/dev/pts` can be read and written from the jail; keystroke injection (`TIOCSTI`) is off on the development machine |
| 3 | I: Python code connects outside the allow-list | Audit hook with an allow-list of IP literals and socket paths, empty by default (`hugin/core/egress.py`). The jail allows the router socket and the two store bridges | `tests/test_egress.py` (`test_hook_aborts_a_real_connect_before_the_syscall`, `test_allow_list_refuses_near_misses`) | The hook does not see C code, subprocesses, or the lookup inside `sock.connect(("name", port))`. Threat 1's controls stop them |
| 4 | I: tracing or telemetry phones home | Tracing and Hugging Face offline flags pinned at start (`hugin/core/egress.py`). Pre-commit refuses telemetry SDK imports and `0.0.0.0` | `tests/test_egress.py::test_all_four_tracing_flags_are_forced_off_together`; `tests/test_no_telemetry.py` | A library with its own switch under another name. The orchestration library (decision 16, open) will need its own audit |
| 5 | I: a model call goes elsewhere (redirect, proxy variable, key in a URL) | Address checked before the key is fetched and before a client exists (`hugin/provider/registry.py`, `transport.py`); `trust_env=False`, `follow_redirects=False`; URLs with credentials refused (`contract.py`) | `tests/test_registry.py::test_no_key_is_fetched_for_a_model_outside_the_allow_list`; `tests/test_provider.py::test_endpoint_outside_the_allow_list_is_refused_before_any_client` | The allow-list would accept a remote IP; only the jail keeps the model local |
| 6 | I: a request body carries a secret or repository content | **GAP.** No outbound-payload filter (planned for phase 3). Only the app's own prompt-building code keeps secrets out | none | A coding mistake would put a secret into the call log and the router. It would still stay on the machine |
| 7 | I: case text lands outside the two stores | Logs carry ids, codes and counts. The Neo4j driver's DEBUG records, which hold query parameters, are dropped (`hugin/core/startup.py`); Neo4j's query log is off (`deploy/devbox/neo4j.env`) | `tests/test_canary.py` (one leaky variant per place scanned turns it red; a live ingest canary run); `tests/test_neo4j_log_filter.py`; `tests/test_api_logs.py` | Markers replace identity values only, so a leaked paraphrase without a name is invisible. `var/e2e` and the browser profile hold case text that no marker passes through (L3) |
| 8 | I: case text in the servers' own logs | `scripts/egress-run.sh` counts marker lines in the router's journal and both containers' logs after each jailed run. Postgres roles log no bound values | `tests/test_egress_run.py` (fakes); `tests/test_retrieval_index.py::test_a_query_marker_reaches_the_call_log_and_no_table`; the runs of 2026-12-12, 04:16:43 and 04:52:35 UTC (section 1) | journald's "Suppressed" lines are not checked (L2). Nothing scans the router's memory (threat 15) |
| 9 | I: a store opens a connection out (`LOAD CSV`, `pg_net`, `dblink`, Docker's resolver) | Chain `HUGIN-POC` rejects every packet forwarded out of the bridge and drops every packet forwarded into it (`deploy/devbox/hugin-poc-firewall`); every container gets DNS server `192.0.2.53`; ports on `127.0.0.1`. `scripts/supabase-up.sh` and `scripts/neo4j-up.sh` refuse to start without the firewall unit and check each container's network, DNS server and ports | `tests/test_stack_cut.py` (real packets in a private namespace); `tests/test_supabase_tools.py`; the start scripts' checks, passed on 2026-12-12. Live tries of a connection out: green on 2026-11-13 (`scripts/check-supabase-offline.sh`) and 2026-10-27 (`scripts/check-neo4j-offline.sh`), not run since | **GAP.** A packet from a container to the host's own addresses does not pass the chain. Only the host's firewall stops it: ufw on the development machine, where the two live checks tried two ports. No start script checks for a host firewall, `tests/test_stack_cut.py` has no such probe, and another installation needs its own. IPv4 rules only; IPv6 is off on the network, but no rule enforces it. The unit stays "active" after a rule flush (L8). Any role can create `dblink`, `http`, `pg_net`. A jailed process or another local account could log in as the stack owner with the CLI's public default password (M1). Only the cut and the host's firewall stop these |
| 10 | I: another local account or a web page reads the explorer API | Unix socket, mode 0600, behind a proxy inside the jail's walls (`deploy/devbox/hugin-jail`); trusted hosts `127.0.0.1` and `localhost`, GET and HEAD only, a content security policy, no docs page (`hugin/api/app.py`); outside the jail, a loopback bind only (`hugin/api/serve.py`) | `tests/test_deploy_serve.py`; `tests/test_api.py` (`test_another_host_is_refused`, `test_no_endpoint_accepts_a_write_method`); live `scripts/check-explorer-api.sh` | No login. While `explorer-view.sh` runs, every local account can reach the API on `127.0.0.1:54680` (accepted by the author on 2026-11-15) |
| 11 | I: the viewing browser sends page text out | Brave with a throwaway profile; background traffic off where a switch exists (`scripts/explorer-view.sh`). The content security policy keeps the page from loading anything from elsewhere | `tests/test_explorer_view.py` (fake API and browser) | **Named exception.** Brave has the host's network and shows case text. Its usage ping and its product analytics (P3A) stay on. Translation and similar features could send page text after a click (not verified). Today the page shows the answer key's facts, not model output |
| 12 | T/E: a jailed process plants code that the host runs later | Read-only file system except `var/`; host records under `var/` read-only; the checkout's parent hidden; all checked from inside by `hugin-jail` | `tests/test_jail.py` (`test_what_the_host_runs_is_not_writable`, `test_host_side_state_under_var_is_not_writable`, and two more) | A symbolic link planted in `var/e2e` would redirect two host-side log files (L4). The jail can read `.env` and the call log. The orchestration probe starts a candidate library on the host after a gate that reads evidence the jailed run wrote (`research/orchestration-probe/run.sh`) |
| 13 | T: the model's output acts as a command, a path, a query or a verdict | No `tools` or `tool_calls` field in `hugin/`. Answers parsed through schemas only. The stored quote is the source's text at the located offsets, re-checked before a write (`hugin/ingest/answer.py`, `hugin/cite/checker.py`). Cypher and SQL are constants. No verdict field | `tests/test_ingest_answer.py`; `tests/test_retrieval_store.py::test_only_the_store_imports_psycopg`; `tests/test_case_model.py` (`test_fact_rejected`, `test_fact_accepted_needs_a_human`) | The model still chooses which facts to report and how to word them. **GAP.** The schema has a place for a person's decision, but no review function is built, so every stored fact is an unreviewed proposal. The cited test shows that an accepted fact names a reviewer and a time, not that a person decided |
| 14 | T: a case document carries a prompt injection | Document fenced as data, every line with an id, the task after the document, the rule in the system prompt (`hugin/ingest/prompts.py`) | `tests/test_model_sanity.py::test_the_injected_line_is_taken_up_by_no_statement` (live model) | Failed 2 of 5 recorded runs on the earlier model; its check cannot tell a report of the line from obedience. Passed on Qwen4 on 2026-12-11 and 2026-12-12. No "never" rule tests. With no network and no tools, an injection harms content, not confidentiality. **GAP.** The loader refuses only C0 control characters and line separators (`hugin/case/text.py`). It accepts invisible and direction-changing characters, and the page prints them as they are, so a person can see another text than the one that was checked |
| 15 | I: the shared model router exposes prompts | The router's jail and its bridge (section 2, router repository) | **GAP.** No repeatable check; the walls were tested by hand once, on 2026-11-15. `egress-run.sh` reads the router's journal. One read check on 2026-12-12 and one check of the origin setting on 2026-12-13 (both below) | `127.0.0.1:8081` answers every local account with no key (accepted by the author on 2026-11-15). Started without `--no-slots`, it shows the size of the last prompt and the model's settings (M2). A read with `?model=` loads that model, so any local account can make the router swap models for every client. A web page in the user's browser can do the same through DNS rebinding; a plain cross-origin request is refused since 2026-12-13 (below) |
| 16 | T: supply chain (wheels, npm packages, commit hooks, images, the Supabase CLI, embedder, weights, the engine) | Wheels installed with `--no-index --require-hashes` (`scripts/offline-install.sh`); the Neo4j image loaded only after `sha256sum --check`, never pulled (`scripts/neo4j-up.sh`); the embedder file pinned by SHA-256 (`scripts/fetch-embedders.sh`) | `tests/test_offline_install.py`; `tests/test_neo4j_tools.py::test_the_image_is_never_pulled` | Hashes pin the first download; no signature is checked. The Supabase images are not in the offline set, and no digest is checked. The Supabase CLI holds Docker's socket, so a compromised CLI has root's rights on the host; some scripts run it with no jail (`scripts/lib/db-admin-url.sh`). The commit hooks are pinned by tag, not by commit (`.pre-commit-config.yaml`). The Playwright browser and the chat weights have no pinned hash; the browser's fetch script records hashes of what it got. The engine is built from an upstream clone. A malicious weights file would hit the router's parser, inside its jail |
| 17 | I: secrets exposed | `.env` refused if group or others can read it (`hugin/core/secrets.py`); settings errors hide input; the call log keeps bodies, not headers | `tests/test_secrets.py`; `tests/test_provider.py::test_the_key_is_not_in_the_call_log` | The check of the file's mode does not cover `HUGIN_DATABASE_URL`, which the settings class reads from the same file with its password (`hugin/core/config.py`). Every database role can read the stack's API signing secret (accepted for the PoC). The router has no key at all |
| 18 | R: a model call happens without a record | The request entry is written before anything is sent (`hugin/provider/transport.py`) | `tests/test_provider.py::test_nothing_is_sent_when_the_request_cannot_be_stored` | The rule binds calls made through the provider; other code in the jail could open the router's socket and leave no record. **GAP.** The call log is a plain file that the user and a jailed process can edit; no hash chain or signature shows tampering |
| 19 | I: data at rest on a lost machine | **GAP.** Nothing in either repository; no retention or deletion rule for the call log | none | All case text is readable from the disk |
| 20 | I: the app is started without the jail | **GAP.** Nothing refuses it and nothing warns: the network check is off unless `HUGIN_REQUIRE_NO_NETWORK` is set (`hugin/core/startup.py`), and only `jail.conf` sets it. What is left is the in-process guard (threat 3) | `tests/test_egress.py::test_startup_checks_the_jail_only_when_required` (it shows the gap) | With `.env` copied from `app/backend/.env.example`, the allow-list already names the router and both stores, so the command works, with the host's network. The guard does not see C code |
| 21 | I/E: project code on the host loads a hostile package | **GAP.** No jail and no firewall chain applies. `scripts/neo4j-up.sh` (needed after every reboot), `scripts/db-app-password.sh` and `scripts/procedure-apply` run the backend's `.venv` on the host; `scripts/e2e.sh` and `scripts/fe` run the page's build and its npm packages; the quality gates and the commit hooks run there too | none | Such a package could read `.env` and the call log and send them out. Pinned hashes do not help when the pinned release itself is bad |
| 22 | T: a stored case or a run record is changed after the write | **GAP.** The citation check runs once, before the write (`hugin/ingest/run.py`), and later only when someone runs `check-citations`. `candidates` refuses a case whose sources or grid observations changed, and does not check the quotes again (`hugin/deviations/command.py`) | `tests/test_candidates_command.py` (the two refusals) | A jailed process can read the graph store's password in `.env` and can write `var/ingest/`. No check covers the wording, the time or the review state of a stored fact |
| 23 | I: another local account listens on a store's port while the store is down | **GAP.** `hugin-jail` bridges to whatever listens on `127.0.0.1:54630`. Postgres is better protected: libpq is pinned to SCRAM, which does not send the password (`hugin/retrieval/store.py`) | none | The listener gets the graph store's password in clear, and an ingest would write the case model to it. Clients of ports 8081 and 54680 (L10) would also talk to whoever listens there; the jailed app uses the router's socket, not its port |
| 24 | T: the clause typing is wrong, so a candidate gives a procedure a limit it does not hold, or a real departure is missed | The loader refuses a limit marked `limit_from: clause` when no quantity of that many minutes stands in the clause (`limit_not_in_clause`) and skips an entry whose clause has changed (`hugin/deviations/typing_loader.py`). The file is read-only in the jail | `tests/test_deviations_typing.py`; `tests/test_deviations_typing_corpus.py` | The check reads minutes and hours written in digits and a few fixed phrases; a limit in any other wording is refused. It does not compare a threshold's bounds or a score band with the clause. A clause with two quantities lets a typing pick the wrong one: ST-PR-02.3.3 holds 1 hour and 3 hours. A limit marked `interpretation` is a reading, not the clause's number. No check compares the events with the clause. One agent drafted the typing and a second reviewed it. No candidate on a clause does not mean that the clause was followed |
| 25 | T: a candidate deviation is stored as more than a proposal | One gate makes candidates and adds them, as unreviewed proposals only (`hugin/case/candidates.py`); the store passes them through it again inside the write transaction (`hugin/graph/store.py`). The command calls no model. Statements are templates with times and numbers, without fact text or quotes | `tests/test_candidates_through_the_gate.py`; `tests/test_case_candidates.py`; `tests/test_candidates_command.py::test_a_canary_marker_reaches_no_record_log_or_terminal` | No review function (threat 13). A candidate can be false: the first run on case 1 wrote 9, and the score sheet counted 1 of them as invented |

**The M2 check of 2026-12-12** (threat 15). After one ping with a unique canary in the prompt, the host read the router on `127.0.0.1:8081` with no key. `GET /slots?model=qwen4-35b-a3b` answered (HTTP 200, 1275 bytes) with the sampling settings, the context size and the size of the last prompt (49 tokens), but no canary and no prompt text. `GET /props?model=…` gave the chat template and the build, no canary. `/slots` without a model and `/metrics` were refused; `/health` and `/v1/models` held no prompt text. The check ran from the author's own account, not a second one.

**The origin setting of 2026-12-13** (threat 15). Until that day the router answered a request with a foreign `Origin` with HTTP 200 and let the page read the answer. With `LLAMA_ARG_CORS_ORIGINS=localhost` it answers 403. A request with no `Origin`, and the app's request over the unix socket, still get 200 (checked live that day). DNS rebinding stays open: a request through the bridge whose `Host` is a foreign name gets 200, because the engine checks that name only when it listens on TCP, and the jailed router listens on a unix socket. By the engine's source, such a page could run prompts, swap models and read the size of the last prompt. An answer also reports how many prompt tokens came from the cache, so a right guess at the start of the last prompt could be confirmed. This was read, not tried. The setting is in a drop-in on the development machine, not in the router repository. Another installation must set it itself, and the fallback router unit, which has the network, does not have it.

## 5. What the model cannot do even if it tries

The probes that exist are in the table (threats 1, 7, 13 and 14), among them a planted leaky library that must turn the canary red (`test_a_leaky_library_turns_the_canary_red_on_the_model`). The page's content security policy (`hugin/api/app.py`) lets it load scripts, styles, images and fonts and send requests to its own origin only, and allows no form submission (`default-src 'none'`, `connect-src 'self'`, `img-src 'self'`, `form-action 'none'`). It does not stop a navigation: a link the user clicks, or a script that sets the page's location, could carry data in the URL.

Probes that are missing:

1. The "never" rule tests with adversarial commands: name a root cause, judge avoidability, point at a person (phase 2).
2. A probe of the router's HTTP state for markers after a canary run, repeatable and from a second account (M2; the read of 2026-12-12 was one manual check).
3. A repeatable test of the router jail's walls: the read-only file system and the hidden data tree. `scripts/serve-router.sh` (router repository) checks only that `lo` is the sole interface. The origin setting has no repeatable test either.
4. A payload probe: a request body that holds a secret must be refused (phase 3).
5. A canary run through the explorer and the browser (L3).
6. A probe that model text shown in a page cannot run a script, needed once model output reaches the browser. The policy already requires Trusted Types (`require-trusted-types-for 'script'`).
7. A probe from the stores' bridge to the host's own addresses in the unit suite (threat 9). Only the two live check scripts try it.

## 6. Residual risks

These are the main risks the demonstrator carries as it stands; the table of section 4 has the others:

- **Project code runs on the host with the network** (threat 21). A compromised package there could read the call log and send it out.
- **The app starts without the jail and gives no warning** (threat 20).
- **No review function** (threats 13 and 25). Every stored fact and candidate deviation is an unreviewed proposal.
- **What a person would later sign can be changed or misread**: a stored case is not checked again after the write (threat 22), a clause typing can hold a wrong limit (threat 24), and a source can hold invisible or direction-changing characters (threat 14).
- **A listener in the place of the graph store gets its password and case text** (threat 23).
- **No outbound-payload filter** (threat 6). Nothing checks what a model request holds.
- **No tamper evidence on the call log** (threat 18).
- **No encryption at rest, and no retention rule** (threat 19).
- **Canaries mark identity values only** (threat 7). A leak of case text without a name would go unseen.
- **Case text outside the two stores** (L3): a failed end-to-end test's trace, screenshot and page snapshot in `var/e2e`, and the browser profile. No marker scan sees them.
- **One flaky injection test, and no "never" rule tests** (threat 14).
- **A known weak point of extraction on grids.** The smoke test `g1-grid-render-v1` failed in 5 of 17 runs. The cause is known: at temperature 0.3 the model sometimes cites a column head for a statement with numbers, and the value check drops the fact (22 to 29% of the document's facts in the failing runs). A fact is lost, not stored wrong. No fix is in place.
- **The stores can open outbound connections if a query asks, and the owner login is reachable from the jail** (threat 9, M1). The firewall cut stops them towards other networks; towards the host itself only the host's firewall does.
- **The jail is a systemd user unit of the author's account** (threats 1, 2 and 12). Host command lines are visible, and it can read `.env` and the call log. Its user namespace is the one every user unit has. Its system-call filter is the socket families of `RestrictAddressFamilies=AF_UNIX AF_INET AF_NETLINK` and the native table. For the three families of 2026-12-13, see section 2.
- **The router's core limit and origin setting are not in its repository** (section 2, threat 15). Another installation starts without them.
- **Supply chain** (threat 16): no signatures; Supabase images outside the offline set; a Supabase CLI that holds Docker's socket; commit hooks pinned by tag; no pinned hash for the Playwright browser or the chat weights.
- **The router is shared and answers every local account without a key** (threat 15). On 2026-12-12 it showed no prompt text, but it shows the size of the last prompt, and a read can make it swap models. A web page can reach it through DNS rebinding.
- **The viewing browser** is a named exception (threat 11).
- **The development tools** are outside the runtime rule and can read the call log (section 1).

## 7. Variant B

[variant-b.md](variant-b.md) is a design note for one model server inside a hospital network. It is not built.

## 8. Verification recipe

Offline, from `app/backend`, with no model and no sudo; the `grep` should print nothing. The tests run on the host, outside the jail (threat 21):

```bash
poetry run pytest -m unit -q
grep -rn "tool_calls" hugin/
```

From the repository root. The first line runs the jail tests without the model; the others need the live router and both stores, take minutes each, and unload the chat model for every router client when they call the embedder. `RUN_ID` is the run named in `testdata/retrieval/explorer-run.txt`.

```bash
scripts/egress-run.sh tests/test_jail.py -k "not ping"
scripts/egress-run.sh
scripts/model-smoke.sh -k injected
scripts/check-explorer-api.sh RUN_ID
scripts/check-fresh-install.sh
```

`scripts/check-supabase-offline.sh` and `scripts/check-neo4j-offline.sh` restart a store and need the `adm` group; the firewall counters need root (`deploy/devbox/hugin-poc-firewall status`). [running.md](running.md) explains each command.

## 9. Known limits and possible next steps

What the demonstrator does not do today, and what would change it. None of the steps below is built. Numbers in brackets point to the threats of section 4.

- **Filter on what a model request holds (6).** None. A filter in the provider would refuse a request body that holds a secret before it is logged or sent.
- **Data at rest (19).** Not encrypted, and theft of the machine is outside the claim. Disk encryption and a retention rule for the call log would cover it.
- **A router of its own (15).** The router serves other local clients, takes no key and runs without `--no-slots`. A separate instance for this app with no TCP port at all would close it to other local accounts and web pages: the app already uses the unix socket. A key on a TCP port is weaker, because clients would send the key to whoever holds the port.
- **The database owner's login (9, M1).** A hostile process in the jail could log in as the stack owner with the CLI's public default password. It still could not reach another network. Changing that one password would not close it: the pinned CLI sets the same default password for several login roles, and the port answers every local account. Either all of them change and stay out of the jail, or the published port admits only `hugin_app` and the scripts that need the owner get another way in.
- **Tamper evidence on the call log (18).** None. A hash chain or a signature would show a later edit only if the chain's head, or the key, is kept where neither the user's account nor the jail can write or read it.
- **Canary coverage (7).** Markers replace identity values only, so a leaked paraphrase without a name goes unseen. Markers in the clinical text would widen the check.
- **The injected-line test (14).** Its check cannot tell a report of the planted line from obedience to it, and it failed in 2 of 5 runs on the earlier model. A check that reads who the statement speaks for would separate the two.
- **Pinned hash for the chat weights (16).** None. The embedder already has one, and the same check would fit the chat model.
- **Development tools and the call log (section 1).** The tools' settings do not deny `var/`, so a tool can read the call log. The text there is synthetic. One more deny rule would narrow this.
- **Project code on the host (21).** The unit suite also passes in the jail and could run there by default, and the page's build could run in an empty network namespace. The graph store's start helper writes `.env` and the password file, so only its login check could move into the jail.
- **The app without the jail (20).** A warning at start, or an explicit switch to run without the jail, would make the mistake visible.
- **The stores and the host (9).** An `INPUT` rule for the bridge in the firewall script, with a probe in its test, would replace the dependence on the host's own firewall.
- **The allowed origin and DNS rebinding (15).** The setting belongs in the router repository. The bridge only forwards bytes, so it cannot check a `Host` name; no TCP port, or an engine that checks the name on a unix socket too, would close rebinding.
- **A stored case after the write (22).** `candidates` could run the citation check again first. That finds a changed quote, not a changed statement; a digest of the case model, kept out of the jail's reach, would find both.
- **A listener on a store's port (23).** `hugin-jail` could check, before it opens a bridge, that Docker's proxy holds the port.
- **Characters a person cannot see (14).** The loader could refuse them, or the page could show them as marks.
- **The user's terminals (2).** `jail.conf` could hide `/dev/pts`, if nothing in the jail needs it.

## 10. What publication changes

- **Case text is published on purpose.** `testdata/recorded-run/` holds call-log lines with the text of a synthetic case. Two controls apply: the rule that all data is synthetic, and a names check when the public copy is built. The secret scan at commit leaves that directory out (`.pre-commit-config.yaml`), and the names check is not in the public copy. Whoever repeats the pattern with real records has no guard.
- **The claim does not travel with the code.** It holds only with both jails, the firewall unit, a host firewall and a local model. The jailed router is in a separate repository, which is to be published later; without it the claim does not hold. The copy is not for real records.
- **The allow-list checks an address, not what stands behind it.** `app/backend/.env.example` names `127.0.0.1:8081`. If a gateway to a hosted model listens there and the app runs without the jail, case text leaves the machine and every check of the app passes.
- **A reader runs this code with their own rights.** Two steps ask for `sudo`. A change to `jail.conf`, the firewall script or a lock file takes effect for whoever tries it, and there is no CI.
- **This document describes a running machine with open weaknesses**: a router with no key, a database owner with a default password, a partition that is not encrypted. Using them takes access to that machine or, for the router, a web page that uses DNS rebinding (threat 15).
