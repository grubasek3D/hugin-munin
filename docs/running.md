# Running

How to install, test and run the demonstrator. The commands are copied from the scripts and READMEs of the repository. The public repository starts from a fresh history, so a commit hash in these documents identifies the author's working repository.

What was checked for this page, on 2026-12-15 at commit `f71e677` (the code of `7e560fd`), on the development machine:

- **Run, offline:** `python -m hugin --help` and the help of every subcommand (exit 0 each); `python -m hugin models` (it names `qwen4-35b-a3b` from `roles.chat` and `qwen3-embedding-0.6b` from `roles.retrieval`); `poetry run ruff check .`, `poetry run ruff format --check .` and `poetry run mypy hugin` (all clean, 106 source files); a selection of 384 unit tests (`test_deploy.py`, `test_cite.py`, `test_cite_stored.py`, `test_model_ids_in_config_only.py`, `test_registry.py`, `test_retrieval_metrics.py` and `test_retrieval_hybrid.py` in `app/backend/tests/`, and the test of the export script, which is not in the public copy; all passed in 43 s); `scripts/fe npm test` (53 passed); `scripts/casebuild/run check_all` on each of the four cases (8 checks, 0 failed; on each case two checks of `check_refs` are skipped while `HUGIN_NOTES_DIR` is not set).
- **Not run for this page:** everything that needs the GPU, the model router, the stores, Docker or `sudo`: `ping`, `embed-ping`, `graph-ping`, `retrieval build`, `check`, `list` and `retire`, `retrieval-sheet`, `retrieval hybrid`, `ingest`, `check-citations`, `case-delete`, `score-sheet`, `candidates` and `api` (they need a store or the router), the `*-up.sh` and `*-down.sh` scripts, the install scripts, `scripts/egress-run.sh`, `scripts/e2e.sh`, `scripts/check-*.sh`, `scripts/model-smoke.sh`, `scripts/ingest-closing-check.sh`, the explorer scripts and the jail wrapper. Their results are the recorded runs in [evaluation.md](evaluation.md) and in the README, each with a run id or a commit. For a script in this page that is not on the "run" list, the check was that the file exists in the repository; for a CLI command, that its help prints the flags shown.
- **Not verified in this form:** commands marked **not verified** below.

The full unit gate (4932 passed, 1 skipped at `7e560fd`) was not rerun on 2026-12-15; the count is from the run of 2026-12-14.

The repository is built for one development machine: Linux with systemd user units, Docker, an NVIDIA GPU, and a local model router (llama.cpp in router mode) that lives in another repository. The network jail and the store scripts assume that machine (`deploy/devbox/`).

## Install

### Backend

With network, from `app/backend` (`app/backend/README.md`):

```bash
cd app/backend
poetry install
poetry run pre-commit install     # once; hooks run from the repo root config
```

With no network, from a local package set (package 0.6; `app/backend/README.md`). On a machine with network, once per lock change:

```bash
scripts/build-offline-set.sh      # every locked package as a wheel in vendor/wheels/
scripts/save-neo4j-image.sh       # the graph store's image as a tar in vendor/images/
```

On the target:

```bash
scripts/offline-install.sh        # fresh app/backend/.venv, no index, hashes from the lock
scripts/check-fresh-install.sh    # fresh clone, offline install, ping, smoke, egress, unit, in the jail (egress without the canary-through-store test: see docs/security.md)
```

The embedder's model file comes from `scripts/fetch-embedders.sh <name>` (network on, run by hand) into `vendor/models/embed/`.

### Frontend

Two networked steps, run once (`deploy/devbox/README.md`):

```bash
scripts/install-node.sh           # Node 26 into /opt/node, signature and SHA-256 checked; one sudo call
scripts/fetch-explorer-deps.sh    # Python API deps, app/frontend/ and its npm cache in vendor/npm-cache/
```

Afterwards nothing needs the network: `scripts/offline-install-frontend.sh` reinstalls `node_modules` from the cache. Every Node command goes through `scripts/fe`. The browser for end-to-end tests is fetched once by `scripts/fetch-playwright.sh` into `vendor/ms-playwright/`.

### Stores

```bash
(cd tools/supabase && npm ci)                                   # once: the pinned Supabase CLI
sudo bash deploy/devbox/install-hugin-poc-firewall.sh           # once: the firewall unit for the stores' bridge
scripts/supabase-up.sh                                          # start Postgres (project hugin_poc), behind the cut
scripts/neo4j-up.sh                                             # start Neo4j; makes NEO4J_PASSWORD at the first start
scripts/db-app-password.sh                                      # set hugin_app's password, write HUGIN_DATABASE_URL into .env
scripts/neo4j-down.sh                                           # stop Neo4j only
tools/supabase/supabase status                                  # any other CLI command, through the wrapper
```

Migrations are applied with `deploy/devbox/supabase-jail tools/supabase/supabase migration up --local` (from the project's persistence rule, which is not published) — **not verified**: no script in the repository runs it.

Boundary checks, run by hand; each stops its store and starts it again under recorders:

```bash
OTHER_SUPABASE_PROJECT_ID=<project id> scripts/check-supabase-offline.sh
scripts/check-neo4j-offline.sh
```

The first check also compares the containers of another project's Supabase stack running on the same machine, before and after the run, to prove that it left that stack alone. It needs that stack's project id in `OTHER_SUPABASE_PROJECT_ID` (no default; set it in your own untracked shell setup). With the variable unset, empty or blank, the check is red at once and touches nothing. It is also red when no container of that stack is visible before the run, because the id is wrong or that stack is stopped: the guard cannot see the stack it protects, so a green result would mean nothing. Start the other stack first.

The firewall unit covers only traffic between the stores' bridge and other networks. The host needs a firewall of its own, such as ufw, against traffic from the stores to the host's own addresses; no start script checks for one ([threat-model.md](threat-model.md), threat 9).

The containers are set to `restart=no`: after a reboot, start the stores again with the two `-up` scripts.

## Configuration

Settings come from `HUGIN_*` environment variables and `app/backend/.env`, a local file that is not in the repository (copy `app/backend/.env.example`; mode `600`). Relative paths resolve against the repository root; an unknown `HUGIN_` key in `.env` fails at startup (`hugin/core/config.py`).

| Variable | Default | Purpose |
|---|---|---|
| `HUGIN_REGISTRY_PATH` | `config/models.toml` | model registry |
| `HUGIN_ACTIVE_MODEL` | unset: `[roles] chat` of the registry | overrides the chat model for one run (`--model` overrides both); `python -m hugin models` shows which one is in use |
| `HUGIN_EMBEDDER_REGISTRY_PATH` | `config/embedders.toml` | embedder registry |
| `HUGIN_ACTIVE_EMBEDDER` | unset: `[roles] retrieval` of the embedder registry | overrides the embedder for one run; `python -m hugin models` shows which one is in use |
| `HUGIN_EMBED_BUILD_PLACEMENT` / `HUGIN_EMBED_QUERY_PLACEMENT` | `gpu` / `cpu` | router preset for index builds and for queries |
| `HUGIN_EGRESS_ALLOW` | empty (nothing allowed) | comma-separated `IP:port`, `[IPv6]:port`, `unix:/path` |
| `HUGIN_REQUIRE_NO_NETWORK` | `false` | refuse to start unless loopback is the only interface |
| `HUGIN_DATABASE_URL` | none | `postgresql://hugin_app:…@IP:PORT/DB`, written by `scripts/db-app-password.sh` |
| `HUGIN_BIND_HOST` / `HUGIN_BIND_PORT` | `127.0.0.1` / `8460` | API bind outside the jail; loopback only |
| `HUGIN_ALLOW_TRACING` | `false` | external tracing stays off unless set |
| `HUGIN_CALLLOG_DIR`, `HUGIN_INGEST_RUNS_DIR`, `HUGIN_RETRIEVAL_RUNS_DIR`, `HUGIN_ECHO_RUNS_DIR`, `HUGIN_SCORE_RUNS_DIR`, `HUGIN_CANDIDATES_RUNS_DIR` | `var/calllog`, `var/ingest`, `var/retrieval`, `var/echo`, `var/score`, `var/candidates` | where runs write |
| `HUGIN_CASES_DIR`, `HUGIN_PROCEDURES_DIR`, `HUGIN_RETRIEVAL_PARAPHRASES_PATH`, `HUGIN_RETRIEVAL_CANARIES_PATH` | under `testdata/` | inputs |
| `HUGIN_FRONTEND_DIST_DIR` | `app/frontend/dist/hugin-explorer/browser` | the built page the API serves at `/` |

Secrets are read by name through the secret source: `LLAMA_API_KEY` (the model key named by `key_ref`), `NEO4J_URI`, `NEO4J_PASSWORD`. The jail sets its own defaults: `HUGIN_REQUIRE_NO_NETWORK=true`, the `*.offline.toml` registries, and `HUGIN_EGRESS_ALLOW=unix:/run/hugin/model/router.sock,127.0.0.1:54630,127.0.0.1:54622` (`deploy/devbox/jail.conf`).

## Quality gates

From `app/backend`:

```bash
poetry run ruff check . && poetry run ruff format --check .
poetry run mypy hugin            # strict
poetry run pytest -m unit
```

From the repository root, for the frontend:

```bash
scripts/fe npm run build
scripts/fe npm test              # Vitest with jsdom
scripts/e2e.sh RUN_ID            # Playwright in the jail; needs the Postgres stack up
```

`RUN_ID` is the run named in `testdata/retrieval/explorer-run.txt`. Pre-commit runs `detect-secrets`, ruff, ruff format, hygiene hooks and two local checks (no `0.0.0.0` in app code, no telemetry SDK import) on every commit (`.pre-commit-config.yaml`). There is no CI workflow in the repository; the gates run locally. The unit gate took 416 s on 2026-11-16 (the count then was 3755 tests, today 4932).

## Test markers

Registered in `app/backend/pyproject.toml` with `--strict-markers`:

| Marker | Needs | How to run |
|---|---|---|
| `unit` | nothing external; network sockets blocked by an autouse fixture | `poetry run pytest -m unit` |
| `smoke` | a reachable model server | `scripts/model-smoke.sh` (in the jail, prints ids and counts only) |
| `integration` | the stores (Postgres stack, Neo4j) | `deploy/devbox/hugin-jail pytest -m integration tests/test_graph_store.py` (also `tests/test_candidates_store.py`, the candidates' append and command); `scripts/test-retrieval-store.sh -q tests/test_retrieval_index.py` |
| `egress` | the network jail | `scripts/egress-run.sh` (the suite in the jail, then marker counts in the server logs on the host) |

## The CLI

Every command runs `startup()` first. Exit codes: 0 done, 1 failed, 2 configuration or usage error (`hugin/__main__.py`); `candidates` also exits 3 when its candidates are stored but its run record could not be written. In the jail, prefix with `deploy/devbox/hugin-jail` from the repository root; it runs in `app/backend` with `.venv` first on `PATH`. Checked against `python -m hugin --help`.

| Command | Does |
|---|---|
| `python -m hugin ping [--model ID]` | one fixed chat call through the contract; prints the model, config version, call id, latency |
| `python -m hugin models` | prints the chat model and the embedder in use and where each id came from (`roles.chat`, `roles.retrieval`, the environment or `--model`); no model call, no store; run on 2026-12-15 |
| `python -m hugin graph-ping` | logs in to Neo4j and compares its settings with the configuration |
| `python -m hugin embed-ping [--placement cpu\|gpu] --allow-evict` | one embedding and one token count |
| `python -m hugin retrieval build [--variant NAME]... [--rebuild] --allow-evict` | builds the four index variants; skips one whose ready index has the same spec |
| `python -m hugin retrieval check --allow-evict` | the CPU/GPU agreement check on every ready index |
| `python -m hugin retrieval list [--all]` | indexes of the active embedder, counts, sizes |
| `python -m hugin retrieval retire (--index ID \| --delete ID \| --stale) [--older-than MINUTES]` | retire or delete an index; `--stale` removes crashed builds |
| `python -m hugin retrieval-sheet CASE_ID [--variant NAME]... [--set fact\|deviation\|paraphrase]... [--ef-search N]... [--hybrid] --allow-evict` | the retrieval sheet; writes `var/retrieval/<run_id>/`; `--hybrid` adds BM25 and RRF fusion beside the dense exact scan (`hybrid.jsonl`, `hybrid-summary.json`) |
| `python -m hugin retrieval hybrid RUN_ID` | a stored sheet run re-scored with BM25 and RRF, no model call: query vectors from the call log, dense ranks from the store's exact scan, each checked against the run's rows; writes a new `var/retrieval/<run_id>/` |
| `python -m hugin ingest CASE_DIR [--model ID]` | a case through the model into the case store; writes a run record |
| `python -m hugin check-citations CASE_DIR [--run RUN_ID]` | citation checks 1–10 on a stored case; exit 0 only at 100% |
| `python -m hugin case-delete CASE_ID [--yes]` | counts a stored case's nodes; deletes them with `--yes` |
| `python -m hugin score-sheet CASE_ID [--run RUN_ID] [--split holdout]` | score sheet v1: the stored case model against its answer key (of the latest ingest run unless `--run` names one); prints the sheet and writes `var/score/<run_id>/` (`manifest.json`, `summary.json`, `results.jsonl`); a holdout case (2, 3, 6) only with `--split holdout`. It calls no model; it needs the case store |
| `python -m hugin candidates CASE_ID --checks-only [--dry-run] [--replace] [--split holdout] [--unattended]` | candidate deviations, package 1.7 stage 1 (below): the code checks of the clause typing over a stored case; appends their candidates to it as proposals and writes `var/candidates/<case>/<run_id>.json`. No model call; without `--checks-only` it refuses (`stage_2_not_built`) |
| `python -m hugin api --run RUN_ID [--uds PATH]` | the explorer API over a stored retrieval run |

`--allow-evict` is required by every command that calls the embedder: the router holds one model at a time, so the call unloads the chat model for every user of the router.

Examples from `app/backend/README.md`:

```bash
deploy/devbox/hugin-jail python -m hugin ping
deploy/devbox/hugin-jail python -m hugin retrieval-sheet case-01 --allow-evict
deploy/devbox/hugin-jail python -m hugin ingest ../../testdata/cases/case-01
deploy/devbox/hugin-jail python -m hugin check-citations ../../testdata/cases/case-01
deploy/devbox/hugin-jail python -m hugin score-sheet case-01
deploy/devbox/hugin-jail python -m hugin candidates case-01 --checks-only
deploy/devbox/hugin-jail python -m hugin retrieval-sheet case-01 --hybrid --allow-evict
deploy/devbox/hugin-jail python -m hugin retrieval hybrid RUN_ID
```

### Candidate deviations (`candidates`, package 1.7, stage 1)

`python -m hugin candidates CASE_ID --checks-only` reads the stored case, the procedures and the clause typing `testdata/procedures/clause-typing.yaml`, runs the code checks (interval, order, presence, threshold, frequency, grid findings; `hugin/deviations/`) and appends the candidates to the stored case in one transaction (`CaseStore.append_candidates`). It calls no model. Every candidate is a **proposal**: it holds a template statement (ids, times, minutes, the clause and its limit; no case text). The tool never accepts or rejects one, and no function for a person's review is built yet. Stage 2, the model's reading and its one sentence per candidate, is not built: without `--checks-only` the command refuses (`stage_2_not_built`, exit 2).

- **Before it checks:** cases 2, 3 and 6 are refused without `--split holdout` (D152, the score sheet's rule; exit 2, before the store opens). The stored case must have been read from today's sources (`sources_changed`) and its observations must equal today's parse of the grid sources (`grid_drift`).
- **A rerun** needs `--replace` (else `proposals_exist`). It replaces the earlier run's unreviewed candidates of `candidates-v1` in the same transaction; a candidate with any review act, and another tool's or a person's candidate, is never replaced or deleted (the store's append takes the component, and both the gate and the delete query check it). A new candidate whose clause and evidence a kept candidate already holds is not proposed again: it is dropped and counted (`rejected_pair` when a person rejected that pair, `held_pair` otherwise; `held_id` when a kept candidate holds its id on other evidence).
- **`--dry-run`** runs every step but the store write and still writes the record. **`--unattended`** is recorded and changes nothing in stage 1.
- **What it writes:** the candidates (unless `--dry-run`), and the run record `var/candidates/<case>/<run_id>.json` (`HUGIN_CANDIDATES_RUNS_DIR`; file 0600, directories 0700), also when the run fails or is refused: the run's ids, the ingest run the stored case rests on, the versions (`candidates-v1`, the typing file's hash, the procedures' corpus hash, `grid-parser-v1`), the checks' report per clause, event and candidate, per candidate its id, clause, kind, minutes, evidence ids, `stored` and why it was dropped, and the failures (code, stage, item id). No statement, quote, label or case text. The terminal prints ids, counts and, on a failure, the code and the command to rerun; the log has one ERROR line of ids and codes per failure and a closing line `candidates run=<run_id> case=<case> exit=<n> stored=<bool> record=<written|missing>` with the counts. An untyped clause is a counted notice.
- **Exit codes:** 0 done (also a dry run, or nothing to write); 1 `case_not_loaded`, `typing_invalid`, `case_not_stored`, `store_failed`, `sources_changed`, `grid_drift`, `proposals_exist`, `reviewed_candidates`, `case_changed`, `internal_error`, `interrupted`; 2 `holdout_refused`, `stage_2_not_built`, `store_unconfigured`, or a record directory that cannot be made private; 3 `stored_without_record`: the candidates ARE stored (the terminal says how many and the run id, the closing line `stored=true record=missing`) but the run record could not be written, so the next run needs `--replace`. A run that wrote nothing to the store and then lost its record ends 1.

Scripts around the CLI (all in `scripts/`, run from the repository root):

| Script | Does |
|---|---|
| `ingest-closing-check.sh [CASE_DIR]` | ingest then `check-citations` in the jail, a table of numbers per document; refuses a case already stored. On the author's machine case 1 was stored by the run of 2026-12-12, so a new closing check on it refuses until `python -m hugin case-delete case-01` and then `case-delete case-01 --yes` (in the jail). The full run took 67 min on 2026-12-12 (Qwen4) and about 2 h 51 min on 2026-11-17 (Qwen3.6) |
| `echo-probe.sh [--limit N] [--case ID] [--model ID]` | the value echo probe (`python -m hugin.eval.echo`) |
| `model-smoke.sh [PYTEST ARGS]` | the `smoke` suite in the jail |
| `procedure-apply [--check \| --dry-run \| --preflight-only] [ID...] [--sheet-case CASE]` | apply accepted procedure proposals: preflight, edit, index rebuild, sheet, case checks |
| `casebuild/run <tool> <case>` | case-building tools, e.g. `scripts/casebuild/run check_all case-01` |
| `check-embed-router.sh [--no-cut]` | checks the embedders on the router; evicts the chat model several times |

## The case explorer

Build the page, then serve a fresh retrieval run (`deploy/devbox/README.md`):

```bash
scripts/fe npm run build
scripts/explorer-api.sh RUN_ID            # API in the jail, on $XDG_RUNTIME_DIR/hugin-api-54680.sock; Ctrl-C stops it
scripts/check-explorer-api.sh RUN_ID      # the way in and the page, checked from the host
scripts/explorer-view.sh RUN_ID           # the page in a browser on the same machine, through a temporary 127.0.0.1:54680 bridge
```

To call the API directly: `curl --unix-socket "$XDG_RUNTIME_DIR/hugin-api-54680.sock" http://127.0.0.1:54680/api/health` — **not verified** in this form; `deploy/devbox/README.md` gives it with the runtime directory written out.

The API needs the Postgres stack up (its freshness check lists the ready indexes once at start) and refuses a run that is not fresh. It calls no model. The page shows the answer key's facts, not a model's. A visual check by a person is pending; the page is tested in jsdom and in headless Chromium.

## Deployment on the development machine (topology 1)

One machine with no network for the app and the model. Topologies 2 (a server with thin clients on the LAN) and 3 (a contracted data centre) are not built (topology 2 is the subject of [variant-b.md](variant-b.md)); they were cut from the PoC minimum on 2026-11-15 (D141, [decisions.md](decisions.md)).

```mermaid
flowchart LR
    subgraph JAIL["app jail: systemd --user unit, loopback only"]
        APP["python -m hugin ..."]
        B1["127.0.0.1:54630"]
        B2["127.0.0.1:54622"]
    end
    subgraph RJ["model router jail (other repository)"]
        LLM["llama.cpp router<br/>chat + embedder presets"]
    end
    subgraph BR["Docker bridge br-hugin-poc, firewall chain HUGIN-POC"]
        NEO["Neo4j<br/>published 127.0.0.1:54630"]
        PG["Postgres + pgvector<br/>published 127.0.0.1:54622"]
    end
    APP -->|"unix socket /run/hugin/model/router.sock"| LLM
    APP --> B1 -->|"socat over a unix socket"| NEO
    APP --> B2 -->|"socat over a unix socket"| PG
    USER["person on the host"] -->|"$XDG_RUNTIME_DIR/hugin-api-PORT.sock, mode 0600"| PX["systemd-socket-proxyd<br/>no network"] -->|"/run/hugin/api"| API["explorer API<br/>(separate serve jail)"]
```

The model router's own units (`home-llm-router-jail.service`, the `home-llm-bridge@8081.socket` bridge for host tools) are documented in its repository; the commands in `deploy/devbox/README.md` ("The model side") are **not verified** here.
