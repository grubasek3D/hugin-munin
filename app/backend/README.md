# Hugin Munin — backend

Python 3.12, Poetry (`package-mode = false`, in-project `.venv/`). Package `hugin/`, tests in `tests/`. Rules: `../../.ai/rules/backend.md`, `testing.md`.

```bash
poetry install
poetry run pytest -m unit         # offline, fake provider — the gate for every commit
poetry run pytest -m smoke        # needs a reachable model server
```

Phase 0 adds `hugin/core/` (settings, egress guard), `hugin/provider/` (model-provider contract, the only model touchpoint) and `hugin/calllog/` (call log). Phase 1 adds `api`, `case`, `cite`, `eval`, `graph`, `grid`, `ingest` and `retrieval`. Plan: `../../.ai/plans/poc/01-phase-0-foundation.md`.

## Settings and startup

`hugin/core/config.py` reads `HUGIN_*` environment variables and `app/backend/.env` (copy `.env.example`). Relative paths resolve against the repository root; an unknown `HUGIN_` key in `.env` fails at startup.

| Variable | Default | |
|---|---|---|
| `HUGIN_REGISTRY_PATH` | `config/models.toml` | model registry |
| `HUGIN_ACTIVE_MODEL` | unset: `[roles] chat` of the registry | overrides the chat model for one run |
| `HUGIN_CALLLOG_DIR` | `var/calllog` | call log (sensitive store) |
| `HUGIN_EMBEDDER_REGISTRY_PATH` | `config/embedders.toml` | embedder registry |
| `HUGIN_ACTIVE_EMBEDDER` | unset: `[roles] retrieval` of the embedder registry | overrides the embedder for one run |
| `HUGIN_EMBED_BUILD_PLACEMENT` / `HUGIN_EMBED_QUERY_PLACEMENT` | `gpu` / `cpu` | which embedder preset builds indexes and which embeds queries |
| `HUGIN_PROCEDURES_DIR` | `testdata/procedures` | the retrieval corpus (`ST-*.md`) |
| `HUGIN_RETRIEVAL_CANARIES_PATH` | `testdata/retrieval/canaries.yaml` | agreement canaries of the indexes |
| `HUGIN_CASES_DIR` | `testdata/cases` | cases with their answer keys |
| `HUGIN_RETRIEVAL_PARAPHRASES_PATH` | `testdata/retrieval/paraphrases.yaml` | paraphrase query set |
| `HUGIN_RETRIEVAL_RUNS_DIR` | `var/retrieval` | retrieval sheet runs |
| `HUGIN_ECHO_RUNS_DIR` | `var/echo` | value echo reports |
| `HUGIN_DATABASE_URL` | none | the `hugin_poc` Postgres, as role `hugin_app` (a secret; the retrieval store refuses to connect without it) |
| `HUGIN_INGEST_RUNS_DIR` | `var/ingest` | ingest run records, `<case_id>/<run_id>.json`: ids, offsets, hashes, counts, codes, call ids |
| `HUGIN_BIND_HOST` / `HUGIN_BIND_PORT` | `127.0.0.1` / `8460` | API bind outside the jail (`python -m hugin api` without `--uds`), loopback only; IP literal only |
| `HUGIN_FRONTEND_DIST_DIR` | `app/frontend/dist/hugin-explorer/browser` | the built explorer frontend, served by the API at `/` when it holds `index.html` |
| `HUGIN_ALLOW_TRACING` | `false` | LangSmith-style tracing stays off unless set here |
| `HUGIN_EGRESS_ALLOW` | empty: nothing | comma-separated `IP:port`, `[IPv6]:port`, `unix:/path` |
| `HUGIN_REQUIRE_NO_NETWORK` | `false` | `true`: refuse to start unless `lo` is the only network interface (the jail sets it) |

Every entry path calls `hugin.core.startup.startup()` first. With `HUGIN_REQUIRE_NO_NETWORK` it first checks that the process is in the network jail (`NetworkNotIsolatedError` otherwise). It pins the tracing flags off and the Hugging Face libraries offline, then installs the egress guard: an audit hook that refuses, logs and records any socket connection or name lookup outside `HUGIN_EGRESS_ALLOW` (`EgressBlocked`). The guard is the in-app layer only. The network jail (0.5) and the canary test (0.8) are the guarantee.

In tests, `conftest.py` pins the same flags at import, and every `unit` test runs with network sockets blocked: only `AF_UNIX` may connect and only IP literals may be resolved.

## Running in the network jail

On devbox the app runs with no network through `deploy/devbox/hugin-jail` (from the repo root; details in `deploy/devbox/README.md`):

```bash
deploy/devbox/hugin-jail python -m hugin ping
deploy/devbox/hugin-jail pytest -m egress     # the jail checked from inside, and the canary test
deploy/devbox/hugin-jail pytest -m smoke
deploy/devbox/hugin-jail python -m hugin graph-ping                        # the graph store
deploy/devbox/hugin-jail python -m hugin embed-ping --allow-evict          # one embedding, one count; unloads the chat model
HUGIN_ALLOW_EVICT=1 deploy/devbox/hugin-jail pytest -m integration -s tests/test_embeddings_live.py
deploy/devbox/hugin-jail python -m hugin retrieval build --allow-evict    # the four indexes (skips the up-to-date ones)
deploy/devbox/hugin-jail python -m hugin retrieval check --allow-evict    # CPU/GPU agreement on the canaries
deploy/devbox/hugin-jail python -m hugin retrieval list                   # ready indexes, counts, sizes
deploy/devbox/hugin-jail python -m hugin retrieval retire --stale         # retire or delete indexes (see `retrieval retire --help`)
deploy/devbox/hugin-jail python -m hugin api --run RUN_ID [--uds PATH]    # the explorer's API (`scripts/explorer-api.sh` wraps it)
deploy/devbox/hugin-jail python -m hugin retrieval-sheet case-01 --allow-evict  # recall@k, MRR; var/retrieval/<run_id>/
deploy/devbox/hugin-jail python -m hugin retrieval-sheet case-01 --hybrid --allow-evict  # plus BM25 and RRF beside dense
deploy/devbox/hugin-jail python -m hugin retrieval hybrid RUN_ID         # BM25 and RRF on a stored run; no model call
scripts/test-retrieval-store.sh -q tests/test_retrieval_index.py          # store, build, search, check on Postgres
deploy/devbox/hugin-jail pytest -m integration tests/test_graph_store.py  # login, case round trip
deploy/devbox/hugin-jail pytest -m integration tests/test_grid_store.py   # parsed grids round trip
deploy/devbox/hugin-jail python -m hugin ingest ../../testdata/cases/case-01  # case in, case model stored; var/ingest/
deploy/devbox/hugin-jail python -m hugin check-citations ../../testdata/cases/case-01  # stored case vs its sources and run; exit 0 at 100%
deploy/devbox/hugin-jail python -m hugin case-delete case-01              # counts what --yes would delete
deploy/devbox/hugin-jail pytest -m integration tests/test_ingest_store.py # ingest on a fake model, the live store
deploy/devbox/hugin-jail pytest -m integration tests/test_cite_store.py   # check-citations on the live store
deploy/devbox/hugin-jail python -m hugin candidates case-01 --checks-only  # package 1.7 stage 1: candidates as proposals; var/candidates/
deploy/devbox/hugin-jail pytest -m integration tests/test_candidates_store.py  # the candidates' append and command, live store
```

The jail sets `HUGIN_REGISTRY_PATH=config/models.offline.toml` (an overlay of `config/models.toml`: the same models and roles over the router's unix socket), puts that socket, the graph store's bridged Bolt port (`127.0.0.1:54630`, package 1.3a) and the database's bridged port (`127.0.0.1:54622`) on `HUGIN_EGRESS_ALLOW`, sets `HUGIN_EMBEDDER_REGISTRY_PATH=config/embedders.offline.toml` and sets `HUGIN_REQUIRE_NO_NETWORK=true`. `pytest -m egress` outside the jail fails before it touches the network.

## Grid parser

`hugin/grid/` is `grid-parser-v1` (package 1.3a): a source with `rendering: grid_wide_v1` is read by code, not by the model, into the case model's `Observation`s, one per cell, each citing its cell's exact span. It also computes the gaps against the ordered frequency (missed rounds, `not_measured`, `not_charted`), the longest interval per parameter and, for an order sheet, the execution checks, and returns a report of fixed codes and positions that never quotes the source. `parse_case(case)` parses every grid source of a loaded case. The grammar is the style sheet's section 3; the controlled parameter list is the `grid` block of `hugin/case/vocabularies.yaml`. Notes: design note `tech/grid-parser-v1.md`.

## Offline install

The backend installs with no network from the set in `vendor/wheels/` (`../../.ai/rules/devops.md`):

```bash
../../scripts/build-offline-set.sh     # with network: the lock's packages as wheels
../../scripts/offline-install.sh       # no network: fresh .venv, no index, hashes checked
../../scripts/check-fresh-install.sh   # a fresh clone, installed and tested in the jail
```

The set is the lock exported with hashes (`requirements.txt`, main and dev groups), the wheels, a copy of `poetry.lock` and `python-version`. The install refuses a set built from another lock or for another Python, and an existing `.venv`. `poetry export` comes from the plugin `poetry-plugin-export`, which `pyproject.toml` requires: `poetry install` puts it in `.poetry/` here.

## Model registry and provider

A model is an entry in `config/models.toml`: id, served name, endpoint (`http://IP:port/v1`) or unix socket, the key's name (`key_ref`), context window, adapter, modes, quirks, timeouts. The chat model is named once, by `[roles] chat` in the same file; changing the model is a change of that one value. `HUGIN_ACTIVE_MODEL` or `--model ID` overrides it for one run, and `python -m hugin models` prints the model in use and where its id came from. `config/models.offline.toml` (the jail) holds only `base = "models.toml"` and the socket address, so no model is written twice. The endpoint must also be in `HUGIN_EGRESS_ALLOW`.

The embedder is chosen the same way: `[roles] retrieval` in `config/embedders.toml` names it, `HUGIN_ACTIVE_EMBEDDER` overrides it for one run, `config/embedders.offline.toml` (the jail) holds only `base = "embedders.toml"` and the socket address, and `python -m hugin models` prints it with its compatibility hash and where its id came from. A switch of embedder is more than that one value: the new entry, its vector table (a migration and a line in `VECTOR_TABLES`, `hugin/retrieval/store.py`), the file and its pin (`scripts/fetch-embedders.sh`), new indexes, then the value.

The key itself never sits in the registry. A secret source (`hugin/core/secrets.py`) resolves `key_ref`: locally the process environment, then `app/backend/.env` (`LLAMA_API_KEY=` is there as an empty placeholder; empty sends no key). A key in a `.env` that group or others can read is refused: `chmod 600 app/backend/.env`. A server deployment can pass its own source (a secrets-manager client) to `open_provider(..., secrets=...)`.

```python
from contextlib import aclosing
from hugin.provider import ChatMessage, ChatRequest, open_provider

async with aclosing(open_provider(settings)) as provider:
    response = await provider.complete(
        ChatRequest(messages=(ChatMessage(role="user", content="..."),), response_schema=Finding)
    )
finding = response.parsed_as(Finding)  # schema-valid, or LLMError after the retries
```

`hugin/provider/` is the only code that knows how a model is reached: `contract.py` (types, `ModelProvider`, `LLMError`), `openai_compat.py` (the adapter: plain `httpx`, validate-or-retry, model quirks), `registry.py` (loading, config version, `open_provider`).

```bash
poetry run python -m hugin ping                    # one fixed call; prints the answer and the call id
poetry run python -m hugin ping --model ID         # another registry id, for this run
poetry run python -m hugin models                  # the chat model and the embedder in use, where each id came from
poetry run pytest -m smoke                         # model sanity suite on the chat model
```

## Call log

Every HTTP request to a model goes to the call log, failed ones included (`hugin/calllog/`). It is the one designated store of case content: verbatim, sensitive, never copied into the application log, which names a call by its id only.

- **Written ahead** (user decision 2026-10-20). A call is two entries with the same call id. The **request** entry (call id, start in UTC, model id, config version, adapter, endpoint, the HTTP body exactly as it goes out) is stored before anything is sent; if it cannot be stored, nothing is sent. The **outcome** entry (status, error, HTTP status, the response body exactly as received, finish reason, latency, token counts) is stored however the call ends; if it cannot be, the answer is not returned. Both raise `CallLogError`.
- **A request without an outcome** is a call whose end is unknown: the process stopped mid-call, or the outcome could not be stored. The request may have reached the model.
- **Bodies** (`Body`): text and SHA-256 of the exact bytes; base64 when the bytes are not UTF-8, so the hash always recomputes from what is stored. The key travels in a header, so it is in neither entry.
- **Status** per call: `ok`, `schema_invalid` (the provider asked again), `truncated`, `http_status`, `bad_response`, `unreachable`, `timeout`, `egress_blocked`, `cancelled`, `error`. A validate-or-retry exchange is one call per attempt.
- **Call ids for the caller.** Every result names its calls: `ChatResponse.call_ids` and `LLMError.call_ids` list each attempt in order, and `count_tokens` returns a `TokenCount` with its `call_id`. A run's record keeps them to point at its calls here.
- **Store** (`JsonlCallLog`): `var/calllog/YYYY-MM-DD.jsonl` (`HUGIN_CALLLOG_DIR`), one file per UTC day of the call's start, so both entries of a call sit in one file; one entry per line, append-only, `fsync` after each. Files `0600`, directory `0700`; an existing file that others can open, or a symlink in its place, is refused. `read(day)` returns the calls (`CallRecord`: request and outcome or None) and refuses a log whose entries do not pair.

```bash
jq -c 'select(.entry == "outcome") | {call_id, status, latency_ms}' ../../var/calllog/*.jsonl
# one entry's hash, recomputed from the stored text (= its .body.sha256)
jq -j 'select(.call_id == "ID" and .entry == "request") | .body.text' \
  ../../var/calllog/2026-10-20.jsonl | sha256sum
```

Read the files by splitting on `\n` bytes: JSON leaves U+2028 unescaped, and `str.splitlines()` would split on it.

## Canary test

`tests/test_canary.py` (package 0.8) checks that case content stays in the call log and the case store. The egress suite also ingests the canary case into the Neo4j store, requires the markers there (a positive control) and finds them nowhere else; the database half is in `tests/test_retrieval_index.py`; the servers' logs are read by `scripts/egress-run.sh`. A short synthetic document (`testdata/canary/document.txt`) gets markers made for the run, `HM-CANARY-<uuid4>`, and goes to the model through the contract after the app's own `startup()`. The run is red on any of:

- an egress attempt outside `HUGIN_EGRESS_ALLOW` in the egress guard's record;
- a marker outside the call log: in the application log at any level, in stdout or stderr (file-descriptor level), or in a file changed during the run under `var/` (the call log excluded) or a temp directory;
- a marker missing from the call log: the positive control, which proves the scan can see them.

```bash
HUGIN_EGRESS_ALLOW=127.0.0.1:8081 poetry run pytest -m egress tests/test_canary.py   # in-process, host
deploy/devbox/hugin-jail pytest -m egress                                           # in the jail (repo root)
```

The canary call lands in the real call log (`var/calllog/`); the markers never repeat, so an earlier run cannot cause a hit. The `unit` tests run the same check on a fake model behind a unix socket and turn it red with one leaky variant per place it looks.
