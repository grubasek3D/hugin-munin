# Architecture

The backend is one Python 3.12 package, `app/backend/hugin/` (about 36 000 lines at 2026-12-15, commit `f71e677`, counted over `hugin/` with `wc -l`), run as a CLI (`python -m hugin`, `hugin/__main__.py`) and, for the case explorer, as a read-only FastAPI app. Flow control is plain Python: no orchestration library is used (decision 16, [decisions.md](decisions.md), is open). The public repository starts from a fresh history, so a commit hash in these documents identifies the author's working repository. The frontend is one Angular 22 view in `app/frontend/`.

## Modules

| Module | Responsibility | Start reading at |
|---|---|---|
| `core` | settings from `HUGIN_*` variables and `app/backend/.env` (a local file that is not in the repository; `app/backend/.env.example` is); the startup sequence; the in-process egress guard; the secret source | `core/startup.py`, `core/egress.py`, `core/config.py`, `core/secrets.py` |
| `provider` | the model-provider contract (chat, token count) and the embedding contract; the registries; OpenAI-compatible adapters over plain `httpx`; the shared transport (allow-list, model lock, write-ahead logging) | `provider/contract.py`, `provider/transport.py`, `provider/openai_compat.py`, `provider/embed_contract.py` |
| `calllog` | the call-log entry format and the JSON-lines store | `calllog/record.py`, `calllog/jsonl.py` |
| `case` | controlled vocabularies, the input schema, the loader, text normalisation, line ids and the quote locator, canary markers, the case model | `case/manifest.py`, `case/loader.py`, `case/model.py`, `case/lines.py` |
| `grid` | `grid-parser-v1` (wide chart documents into observations, gaps computed by code) and `grid-render-v1` (the text the model reads for a grid, with ids that resolve back to cells) | `grid/parser.py`, `grid/render.py` |
| `ingest` | a case in, a case model out: prompts, token budget and splitting, the document call, reference resolution, the value check, the merge, the run record | `ingest/run.py`, `ingest/document.py`, `ingest/answer.py` |
| `cite` | `citation-checker-v1`: span checks 1–5 for any list of spans, checks 6–10 for a stored case and its run record | `cite/checker.py` |
| `graph` | the Neo4j case store (`CaseStore`, mapping `graph-store-v1`), its settings, a smoke check and the password helper | `graph/store.py`, `graph/mapping.py` |
| `retrieval` | the procedure parser, two chunkers, token counting, the Postgres store, index builds, the agreement check, search, the retrieval sheet, BM25 and RRF fusion, the procedure-change path | `retrieval/index.py`, `retrieval/search.py`, `retrieval/sheet.py` |
| `eval` | the answer-key reader (the only code that opens `key/`), the value echo probe and the score sheet | `eval/key.py`, `eval/echo.py` |
| `deviations` | candidate deviations, package 1.7, stage 1: the clause typing (format, loader, review table), the event matcher, the code checks and grid adapters, the template statements, proposals through the gate (`case/candidates.py`), the rerun rule, the `candidates` command and its run record. No model call; stage 2 (the model's reading and sentence) is not built | `deviations/command.py`, `deviations/propose.py`, `deviations/checks.py`, `deviations/rerun.py` |
| `api` | the case explorer's read-only API: data loaded and cross-checked before it listens, GET and HEAD only | `api/app.py`, `api/data.py`, `api/freshness.py` |

Most app entry points (the `python -m hugin` commands, including the API, and the modules `hugin.ingest.closing`, `hugin.eval.echo` and `hugin.retrieval.preflight`) run `core.startup.startup()` first. Three do not: `hugin.retrieval.proposal_apply` (`scripts/procedure-apply`, which runs on the host with the network and opens no socket itself; its preflight step runs `startup()` in a jailed child process), `hugin.graph.admin`, which installs the egress guard itself, and `hugin.retrieval.app_role`, which does its own checks. What `startup()` does: the jail check when `HUGIN_REQUIRE_NO_NETWORK` is set, tracing flags pinned off, the Neo4j driver's DEBUG logging filtered, the egress guard installed (`core/startup.py:98`).

## Ingest: from case sources to the case store

```mermaid
flowchart TD
    M["testdata/cases/CASE/<br/>manifest.yaml + sources/"] -->|"load_case (never opens key/)"| CI["CaseInput<br/>hashes checked, text nfc-lf-v1 / eml-v1"]
    CI --> GP["grid-parser-v1<br/>observations, gaps by code"]
    CI --> R["rendering per document<br/>text-lines-v1 / grid-render-v1"]
    GP --> R
    R --> B["budget: /tokenize count,<br/>split to fit 32 768 tokens"]
    B --> P["provider.complete<br/>schema DocumentFacts, validate-or-retry"]
    P --> CL[("call log<br/>var/calllog/*.jsonl")]
    P --> RES["resolve references to source spans;<br/>time rules; value check;<br/>one correction call"]
    RES --> MG["merge: same-event groups proposed by the model,<br/>links and chronology by code"]
    MG --> MG2["CaseModel: sources, facts, observations"]
    GP --> MG2
    MG2 --> CC{"check_stored<br/>citations 100%?"}
    CC -->|yes| ST[("Neo4j case store<br/>CaseStore.write, one transaction")]
    CC -->|no| NO["not stored"]
    MG2 -.-> RR["run record<br/>var/ingest/CASE/RUN.json"]
```

The steps, as `hugin/ingest/run.py` runs them:

1. **Load.** `load_case` (`case/loader.py`) opens the manifest and the files it names under `sources/`, and nothing else; it never opens `key/` (rule V14). Each file's hash must match the manifest. Text is normalised once (`nfc-lf-v1`; an e-mail is decoded by `eml-v1` first); every offset in the system is a code point on that text.
2. **Refuse a stored case.** A case id already in the store stops the run before any model call (`CaseExistsError`; deletion is an explicit `case-delete --yes`).
3. **Parse grids.** Every source with `rendering: grid_wide_v1` is parsed by code into `Observation` objects, one per cell, each citing its cell's span; missed rounds, unmeasured and uncharted parameters, longest intervals and order checks are computed here, not by the model. A grid that gives nothing fails the case before any model call.
4. **Read each document through the model**, in manifest order, one call at a time (`ingest/document.py`). The prompt (`ingest-prompt-v1`, `ingest/prompts.py`) puts the document between fences as data, every line prefixed by an id in square brackets, and the task after it. Tokens are counted with the model server's `/tokenize` before each call; a document that does not fit the window is split at blank lines, line ends or whole tables, never inside a line. A grid table whose answer is expected near the answer cap is read in groups of whole rendered lines (`ingest-split-v2`, `ingest/budget.py`). This is a trial that awaits the owner's decision. A table is cut only when its expected answer is over 3/4 of the 8192-token cap, into the fewest groups of at most 1/2 of it, and only between rendered lines; a fact that spans two parts can no longer be one fact and may be lost (a tester's log of 2026-11-17, not published). After a truncated answer a lone table may be halved the same way. In the live run of case 1 the order sheet was read in three parts with no truncation, and the observation chart, which is not cut in advance, truncated once whole and was then halved. The model answers in the JSON schema `DocumentFacts`.
5. **Resolve.** The model cites a line id with a short quote, or a grid id; code finds the quote in that line (`quote-locate-v1`) or resolves the id through the renderer's table, and stores the source's own text at those offsets, never the model's string. Times and the numbers in each statement must stand in the cited text (`ingest-resolve-v2`, `ingest/values.py`). Anything that fails goes back in one correction call; what still fails is dropped with a code.
6. **Merge** (`ingest/merge.py`, `merge-prompt-v1`). The model proposes groups of facts that describe one event; code keeps valid groups and links each pair as `same_event_as` or `contradicts` by comparing their time intervals. Facts are never fused; the chronology order is computed by code.
7. **Validate and check.** The `CaseModel` is validated, then the citation checker runs on it (`check_stored`, checks 1–10); a case below 100% is not stored.
8. **Store and record.** One Neo4j transaction (`CaseStore.write`), then the run record, also when the run failed. The record holds ids, offsets, hashes, counts, codes and call ids, never case text.

What ingest fills today: sources, facts and grid observations. The case model also defines persons, stay segments and gaps (the "to clarify" list), which no code produces yet, and candidate deviations (`case/model.py`), which `python -m hugin candidates CASE_ID --checks-only` proposes on a stored case (package 1.7, stage 1, below).

What the schema guarantees about review: The case model refuses a review act, current or in the history of an item, whose reviewer has a role that the tool assigned itself (`role_basis` `assigned_by_tool`), whoever produced the item. It applies to the five reviewed item types of the case model: facts, stay segments, persons, gaps and candidate deviations. The rule says who may not be a reviewer; it does not say who may. Any reviewer whose role the tool did not assign passes the schema until logins exist, so the rule alone does not show that a person reviewed an item. The positive requirement, who is a legitimate reviewer, waits for logins (phase 3). A grid observation has no review state.

## Candidate deviations: from a stored case to proposals (stage 1)

`hugin/deviations/command.py` runs plain functions in order, with no model call: the holdout guard (cases 2, 3 and 6 only with `--split holdout`, before the store opens); the case, the procedures and the clause typing (`testdata/procedures/clause-typing.yaml`, checked against the corpus by clause text hashes); the stored case, refused when a source's hash changed or a grid source parsed today gives other observations; the rerun rule (`deviations/rerun.py`); the checks (`deviations/propose.py`) on the stored case without its candidates; then `CaseStore.append_candidates`, one transaction that reads the case, withdraws the earlier run's unreviewed candidates and adds the new ones through the gate (`case/candidates.py`), and makes only the candidates' nodes and their `RESTS_ON`, `CITES` and `HAS_DEVIATION` edges. A candidate with a review act is never replaced; a pair a person rejected is not proposed again. The run record `var/candidates/<case>/<run_id>.json` holds ids, codes, counts and minutes, never a statement or case text, and is written also when the run fails.

The typing sorts the 125 clauses: 18 checked by code, 74 `needs_reading` (left for stage 2, which is not built), 33 `not_checkable` per case. It was drafted from the procedures by an agent and reviewed by a second agent with a fresh context. Stage 1 ran once on case 1 (run `20261213T024217Z-fec489`, no model call, 9 candidates written): planted deviations found 6 of 14, 6 candidates hit, 2 neutral, 1 invented, key facts 46 of 58 unchanged (score sheet `20261213T024229Z-f13b56`). It found 6 of the 12 deviations that lie on a checked clause; the misses come from event matching (a status or kind the typing refuses, a drug stem that matches a stopped drug, a missing opening fact) and from two deviations on clauses left for stage 2. Nothing was tuned after this run. It is one case, the tuning case, with one ingest run.

## Retrieval and the explorer

```mermaid
flowchart LR
    PR["testdata/procedures/ST-*.md<br/>125 clauses"] --> CH["chunkers<br/>clause x2, fixed 64/16, 128/32"]
    CH -->|"embed passages<br/>GPU placement"| IDX[("Postgres + pgvector<br/>4 ready indexes, HNSW")]
    K["answer key facts and deviations<br/>(hugin.eval.key)"] --> Q["queries"]
    PP["testdata/retrieval/paraphrases.yaml"] --> Q
    Q -->|"embed queries<br/>CPU placement"| S["search: exact scan + HNSW"]
    AC["agreement check<br/>8 canaries, CPU vs GPU"] --> S
    IDX --> S
    S --> SH["retrieval sheet<br/>recall@k, MRR@k"]
    SH --> RUN[("var/retrieval/RUN_ID/<br/>manifest, results, summary")]
    RUN -->|"freshness check"| API["explorer API<br/>(read-only)"]
    K --> API
    API --> FE["Angular page<br/>facts, fragment, top-k clauses"]
```

- **Corpus and chunks.** `retrieval/procedures.py` parses the procedure files strictly into clauses with spans. Four index variants (`retrieval/index.py`, `VARIANTS`): one chunk per clause with its title and section heading, the bare clause, and fixed windows of 64 and 128 tokens with overlaps of 16 and 32.
- **Embedder.** The one `[roles] retrieval` names in `config/embedders.toml` (Qwen3-Embedding-0.6B, Q8_0, 1024 dimensions, since 2026-10-27), reached through the same router as the chat model. Index builds run on the GPU preset, queries on the CPU preset of the same model file. Before a sheet runs, eight fixed canary texts are embedded on the query placement and compared with the vectors stored at build time; an index whose lowest cosine is under 0.9987 is refused (`retrieval/canary_check.py`).
- **Store.** One row per index build; an index is `building` until every chunk has its vector, then `ready`, and is never changed after that: a new corpus or configuration makes a new index and retires the old one (`retrieval/store.py`, `supabase/migrations/20261027140529_retrieval.sql`).
- **Search.** A query vector must carry the index's compatibility hash, kind and dimension, or it is refused before any SQL (`retrieval/search.py`). HNSW is compared with an exact scan on every query.
- **Hybrid path** (`retrieval/lexical.py`, `fusion.py`, `hybrid.py`, `hybrid_replay.py`). With `retrieval-sheet --hybrid`, a second ranking is made by BM25 over each index's own chunks (k1 1.2, b 0.75, tokens `nfkc-casefold-words-prefix6-v1`) and fused with the dense exact ranking by reciprocal rank fusion (k = 60). A query whose tokens no chunk holds gets no BM25 ranking, and RRF keeps the dense order. The dense results are unchanged; the hybrid rows go to `hybrid.jsonl` and `hybrid-summary.json` in the run directory. `retrieval hybrid RUN_ID` re-scores a stored run with no model call. The parameters are defaults, not tuned, and await the owner's confirmation. Known layering fault: `retrieval` imports `hugin.api.run` and `hugin.api.freshness`, while `api` imports `retrieval`; there is no import cycle at run time, and moving the two modules into `retrieval/` is left to the owner (a tester's finding, not published).
- **Explorer.** `python -m hugin api --run RUN_ID` loads one stored sheet run, the case, its key and the procedures, cross-checks them, and refuses to start unless the run is fresh: the same embedder spec, the same ready index ids in the store, the same key and procedures hashes, and a passed agreement record (`api/freshness.py`). It calls no model. The page shows the key's facts, the cited fragment with the quote marked, and the top-k clauses of the stored run with the gold clause marked.

## The model-provider contract

Nothing outside `hugin/provider/` knows which model runs, where, or how (`provider/contract.py`).

- **Interface.** `ModelProvider` has `model_id`, `config_version`, `context_window`, `complete(ChatRequest) -> ChatResponse`, `count_tokens(text) -> TokenCount | None` and `aclose()`. A `ChatRequest` carries messages, an optional pydantic `response_schema`, `max_tokens`, `temperature` and `max_retries` (0–5, default 2).
- **Validate-or-retry.** With a schema, the adapter asks the server to force the JSON Schema (when the entry lists the mode `json_schema`), validates the answer with pydantic, and on failure sends the validation errors back and asks again; after the retries it raises `LLMError("invalid_output")` (`provider/openai_compat.py:139`). Callers receive validated objects (`ChatResponse.parsed_as(Schema)`), never raw model text to parse.
- **Errors.** `LLMError.kind` is one of `unreachable`, `timeout`, `http_status`, `bad_response`, `truncated`, `invalid_output`, `bad_request`. Messages name the kind and the call ids, never content.
- **Transport** (`provider/transport.py`), shared by chat and embeddings: the model's address is checked against the allow-list before a client exists; every request is written to the call log before it is sent, and nothing is sent if that write fails; one process-wide lock keeps one model call in flight, because the router holds one model at a time. Commands that call the embedder take `--allow-evict`, since an embedding call unloads the chat model for every user of the router.
- **Call ids.** Every result and every error lists the ids of the calls it took, so a run record points at its calls in the log (`ChatResponse.call_ids`, `LLMError.call_ids`, `TokenCount.call_id`).
- **Embeddings** follow the same pattern (`provider/embed_contract.py`, `provider/embeddings.py`): `embed(texts, kind)` with kind `passage` or `query`, the prefix added by the adapter, a text over the model's input limit refused rather than cut, and a `compat_hash` that identifies the model file and settings, so a vector from another configuration is refused.

## Model swap by configuration

- A model is an entry in `config/models.toml`: id, served name, endpoint or unix socket, the name of its key variable (`key_ref`), context window, adapter, modes, quirks, timeouts. The chat model is the one value `[roles] chat` in the same file; `HUGIN_ACTIVE_MODEL` or `--model ID` overrides it for one run; no code changes (`provider/registry.py`). `python -m hugin models` prints the model in use and where its id came from.
- `config_version` is the SHA-256 of the entry's canonical JSON. It is written into every call-log entry and run record, so the log shows exactly which configuration answered.
- The jail uses `config/models.offline.toml`, an overlay of `config/models.toml`: it names it as its base and replaces only the address, so the same ids and roles are reached over the router's unix socket instead of TCP.
- Keys are looked up by name through a `SecretSource` (`core/secrets.py`); locally that is the environment, then `app/backend/.env`. A deployment can pass its own source to `open_provider(..., secrets=...)`.
- What has been shown: on 2026-10-20 the smoke suite and `ping` ran on two registry ids after a config-only change (package 0.3 of the phase 0 build log, not published). The two ids, `qwen3.6-35b-a3b` and `qwen3.6-35b-a3b-think`, are the same weights with thinking off and on. A second, different language model on the same sheet: planned (phase 4, package 4.3).
- Since 2026-12-11 the chat model is `qwen4-35b-a3b`: it replaced `qwen3.6-35b-a3b` by one value, `[roles] chat` (the test log of that night, not published, and the README's table "Where the numbers come from"). On 2026-12-12 the two `qwen3.6-*` entries were removed from `config/models.toml`, because the router no longer serves them and their weights are deleted; logs and the dated lines above keep the old ids.
- Embedders are chosen the same way: the one value `[roles] retrieval` in `config/embedders.toml` (`HUGIN_ACTIVE_EMBEDDER` overrides it for one run), the jail's `config/embedders.offline.toml` an overlay that replaces only the address, the placements by `HUGIN_EMBED_BUILD_PLACEMENT` and `HUGIN_EMBED_QUERY_PLACEMENT`. A switch of embedder also needs its vector table (a migration and a `VECTOR_TABLES` line), its file's pin and new indexes: stored vectors belong to one embedder. Only one embedder is in use; the other candidates named in the plan were deferred.

## Persistence

| Store | Holds | Where | Code |
|---|---|---|---|
| Call log | every HTTP request to a model and its outcome, verbatim, with SHA-256 of each body; written ahead | `var/calllog/YYYY-MM-DD.jsonl`, files `0600`, directory `0700` | `hugin/calllog/` |
| Case store | case models as nodes and edges; quotes verbatim | Neo4j 5.26 Community, container `hugin_poc_neo4j`, Bolt on `127.0.0.1:54630`, data under `var/neo4j/` | `hugin/graph/` |
| Retrieval store | procedure chunks, their vectors, index builds, canary vectors; never a query text | Postgres with pgvector in the Supabase project `hugin_poc` (Postgres on `127.0.0.1:54622`); tables `retrieval_index`, `retrieval_chunk`, `retrieval_canary`, `retrieval_vec_qwen3_06b`; HNSW with `m = 16`, `ef_construction = 64` | `hugin/retrieval/store.py`, `supabase/migrations/` |
| Run files | ingest run records, retrieval sheet runs, echo probe reports, score sheet runs, candidates run records | `var/ingest/`, `var/retrieval/`, `var/echo/`, `var/score/`, `var/candidates/` | `ingest/record.py`, `retrieval/sheet_report.py`, `eval/echo.py`, `eval/score_sheet.py`, `deviations/record.py` |

- The call log and the case store are the only two places allowed to hold case text (the project's data-handling rule, described in [data.md](data.md)). Both live under `var/`, which is gitignored, created at run time and not in the repository.
- SQL and Cypher are module constants with values passed as parameters; there is no ORM. Only `retrieval/store.py` imports `psycopg`, and a test pins that (`tests/test_retrieval_store.py::test_only_the_store_imports_psycopg`).
- The app connects to Postgres as its own role `hugin_app`, with rights on the four retrieval tables only (`supabase/migrations/20261112210330_app_role.sql`).
- A case is written once, in one transaction, and read back through the same mapping, so pydantic validates on both sides of the store (`graph/mapping.py`). The one change a stored case takes is the candidates' append (`CaseStore.append_candidates`), also one transaction.
- The Supabase stack also runs its auth and API services; the app does not use them (login and roles are out of the PoC's scope).
- A Postgres-backed call log: planned (phase 3, with the log dashboard). Today the call log is the JSON-lines store only. All paths under `var/` in this table are created at run time and are not in the repository.

## Not built yet

From the phase plan (not published) and the order set on 2026-11-15 (decision 12 and D141, [decisions.md](decisions.md)):

| Item | Status |
|---|---|
| Ingest of case 1 on the live model and the 100% citation check on it | done: first on 2026-11-17 (run `20261117T015207Z-8d6de2`), latest on 2026-12-12 (run `20261212T030921Z-5667c2`: 638 facts, citations 2838 of 2838); cases 2, 3 and 6 not ingested live |
| Score sheet v1 | built; run live on case 1 five times on record, the latest `20261213T024229Z-f13b56` ([evaluation.md](evaluation.md)) |
| Candidate deviations (fact to clause, as proposals) | stage 1 built and run once on case 1 (package 1.7, 2026-12-13: typing, code checks, the `candidates` command with `--checks-only`, the store's append): run `20261213T024217Z-fec489` wrote 9 candidates, and score sheet `20261213T024229Z-f13b56` found 6 of 14 planted deviations (1 invented candidate; the same checks on the key's own facts find 9 of 14, an upper bound); caveats in [evaluation.md](evaluation.md). Stage 2 (the model's reading and sentence) not built |
| Evaluation pipeline with run comparison and a regression gate | not built; planned after phase 1 closes (decisions D152–D154, [decisions.md](decisions.md)) |
| Guided 5 Why session with pause and resume | planned (phase 2); blocked on the orchestration-library choice (decision 16) |
| Versioned document, command edits, signature | planned (phases 2 and 3) |
| "Never" rule tests, scripted user from the key | planned (phase 2, packages 2.6 and 2.7) |
| Outbound-payload filter | planned (phase 3, package 3.0) |
| Session UI in the browser, log dashboard, export | planned (phase 3); dashboard and export are conditional cuts under D141 |
| Second language model | planned (phase 4, package 4.3) |
| Ishikawa, systems analysis, topologies 2 and 3 | cut from the PoC minimum on 2026-11-15 (D141); a description of the topologies stays |
