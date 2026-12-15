# Decisions: a digest

The load-bearing product and engineering decisions, in short. This page is a digest, not the record, and it stands at 2026-12-15. The source of truth is the decision log that the author keeps outside the repository; it is not published. The build logs, also not published, hold each session's decisions with the options not chosen. A decision id in these documents appears only where this page lists it; elsewhere the decision is stated in words.

## How decisions are numbered

- **Decision N** (7, 12, 13, 15, 16): items of the project's status board, closed in the project notes log.
- **D1–D212**: decisions taken during build sessions and numbered in that session's log (D1–D82 night of 2026-11-13, D83–D108 day of 2026-11-13, D110–D126 2026-11-14, D127–D176 2026-11-15, D177–D191 2026-12-11 and 2026-12-12, D192–D210 2026-12-12 and 2026-12-13, D211–D212 evening of 2026-12-13).
- **D1–D13 of the case schema** are a separate series, settled on 2026-10-26 and 2026-10-27 with case schema v1. They are marked "schema" below.
- **P-numbers** are questions put to the owner; their answers are the D-decisions that cite them.

## Product and scope

| Date | Decision |
|---|---|
| 2026-10-11 | The assistant leads one person through a method they choose and builds the document with them; a human writes the judgement and signs. It never judges avoidability, names a root cause or points at a person. |
| 2026-10-11 | The model is swappable and so is the deployment (three topologies: one machine offline, a server with thin clients, a contracted data centre). No hard-coded hosts; offline is a tested mode. |
| 2026-10-11 | Data is synthetic or open-source only; synthetic data is handled as if sensitive; the app works with no network from the first launch. |
| 2026-10-19 | Decision 15: the data rule binds the application and its runtime, not the development tools. |
| 2026-10-24 | Phase 1 starts with research on what a hospital holds about a death. Synthetic cases are written at build time by a large hosted model from that research, never by the local model. |
| 2026-10-26 | Three case profiles: average, late and gappy, clean and timely. Scans and OCR are out of the PoC. |
| 2026-11-15 | D159–D160: no verbatim text of the London Protocol, RCA², SJR, NQB or the CMJ guides in the repository; the licence brief is deferred. |
| 2026-11-15 | Decision 12 closed (D140, D141): one method per session, 5 Why first. Order of work: close phase 1 (live runs, citation check, score sheet), then the evaluation pipeline, candidate deviations, 5 Why in the terminal, then in the browser. Cut now: Ishikawa, systems analysis, topologies 2 and 3 (a description stays). Conditional cuts: file export, the log dashboard, editing by command. |

## Architecture and stores

| Date | Decision |
|---|---|
| 2026-10-19 | Decision 7: an own Supabase project (`hugin_poc`, ports 546xx), with Postgres and pgvector; auth is present and unused. |
| 2026-10-19 | Decision 16: research the orchestration library before choosing one; no build on LangGraph before that. Still open: the research ranked the candidates on 2026-11-15 (D142–D145, D161), and an empirical step is prepared in `research/orchestration-probe/`. As of 2026-12-15 it has not been run. |
| 2026-10-20 | The call log is written ahead: the request entry is stored before the request is sent, and nothing is sent if it cannot be. |
| 2026-10-20 | Model keys come from a pluggable secret source (environment, then `.env` locally; a secrets manager in a hospital deployment). The registry names a key, never holds it. |
| 2026-10-26 | The case model is stored as a graph in Neo4j Community, behind the same network cut; Postgres keeps pgvector. Grid documents are parsed by code into observations; the model reads a rendering of them. |
| 2026-10-26 | Embeddings: index builds on the GPU through the router, queries on the CPU, the same model file on both, with an agreement check. |
| 2026-10-27 | Case schema v1 accepted. Schema D8: every gap must point to a question (`question_ref` required). Schema D11: e-mails are raw RFC 822 files. Schema D13: the manifest holds no admission or death time. |
| 2026-10-27 | Ingest counts tokens with the model server's `/tokenize`. A stored case is never overwritten; deletion is explicit. The model cites a grid cell by id, and code turns the id back into the cell's span. |
| 2026-10-27 | Qwen3-Embedding-0.6B (Q8_0) pinned as the embedder; the other two candidates deferred. |
| 2026-12-11 | The chat model is named once, in `[roles] chat` of `config/models.toml`, and the switch to Qwen4 is one value; merged on 2026-12-12 (D181). The embedder is named once in `[roles] retrieval` of `config/embedders.toml`. |
| 2026-11-12 | P2 and P3: the app connects to Postgres as its own role `hugin_app` with rights on the retrieval tables only; parameter logging is off for the app and the owner roles. |
| 2026-11-13 | D92–D96: the explorer's frontend on Angular 22 and Node 26 in `/opt/node`; FastAPI held on 0.141 because later releases require `opentelemetry-api`. |
| 2026-11-14 | D110 (P31): the explorer API refuses to start without a fresh agreement check; it never calls the embedder itself. |
| 2026-11-14 | D112: browser tests with Playwright and its own pinned Chromium, run in the jail. |
| 2026-11-15 | D127 (P37): the chat model's read timeout is 900 s. |
| 2026-11-15 | D130, D172 (P38): step IN11. A quote in a grid column resolves to the cells it covers; the numbers of every fact must stand in its cited text, or the fact is dropped (`value_not_in_evidence`). |
| 2026-11-15 | D146–D148, D164–D166: new procedure clauses only through proposals, review and an apply script with a preflight; existing clause ids never change. |

## Security

| Date | Decision |
|---|---|
| 2026-10-20 | The model router runs permanently in a network jail on a unix socket; host tools reach it through a bridge. |
| 2026-10-21 | The Postgres stack is cut off at its Docker bridge permanently, and the offline start is tested at that boundary rather than by switching the host's network off. |
| 2026-10-22 | The stack starts only through `scripts/supabase-up.sh`, never by Docker at boot (`restart=no`). |
| 2026-11-13 | D102 (P32, P33): the Neo4j driver's DEBUG output, which carries query parameters, is pinned off and filtered on every entry path. This followed a real leak found by the first live ingest canary run. |
| 2026-11-14 | P6–P9 (security audit F1–F4): the jail is read-only outside `var/`; the outbound-payload filter is recorded as not built and planned for phase 3; the server logs are checked for markers on the host after every egress run; a note on the stack's JWT secret before any shared deployment. |
| 2026-11-15 | D133–D137 (second audit, SA2 G1–G4): the jail sees only the checkout under its parent; the API's way in is a unix socket with mode `0600` instead of a TCP port; the jail gets its own `/dev` and read-only kernel tunables; the serving unit gets neither the model socket nor the Bolt bridge; host-side records under `var/` stay read-only. |
| 2026-11-15 | D149: the explorer is viewed on the development machine through `scripts/explorer-view.sh`, which opens a temporary loopback bridge and a throwaway browser profile. |
| 2026-11-15 | D163: `LANGSMITH_TRACING_V2` added to the tracing flags forced off. |
| 2026-12-13 | D200: the jail refuses `AF_INET6`; it lets `AF_UNIX`, `AF_INET` and `AF_NETLINK` through. D203: the schema refuses a review act by a reviewer whose role the tool assigned itself, for every reviewed item type. |

## Evaluation

| Date | Decision |
|---|---|
| 2026-10-19 | Phase plan, package 1.8: the retrieval sheet reports recall@k and MRR for k = 1, 3, 5, per case, embedder and chunking strategy, and prints even when the numbers are weak. |
| 2026-10-27 | Hit rule: a chunk hits a gold clause when their spans overlap by at least half of the shorter one; ranks count chunks. |
| 2026-11-14 | D119: new cases use only the 125 existing clauses; the procedures stay frozen while cases are written. D126: the case without any deviation is `case-06`, moved forward from phase 4. |
| 2026-11-15 | D152 (P4): the holdout is by case. Case 1 and the paraphrases tune; cases 2, 3 and 6 are scored only at decision points. |
| 2026-11-15 | D153, D154: the evaluation pipeline's gate thresholds come from an approved baseline run after the index rebuild that adds the clauses of D146; until then the gate reports and does not block. Runs are pinned by a manifest of SHA-256 hashes; tables hold ids, never text. |
