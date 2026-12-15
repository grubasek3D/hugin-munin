# Hugin Munin demonstrator — documentation

Reader-facing documentation of this repository. It describes the repository at 2026-12-15: the code of commit `7e560fd` (2026-12-14), after which only documents, the package metadata and the publication tooling changed. Statements point to a file in the repository. Where the source is a working log or a design note, the text says that it is not published. Where something is planned and not built, it says so. The public repository starts from a fresh history, so the commit hashes in these documents identify the author's working repository.

| Document | What it covers |
|---|---|
| [architecture.md](architecture.md) | the backend's modules, how a case flows from sources to the stores and the explorer, the model-provider contract, model swap by configuration, persistence |
| [security.md](security.md) | the egress-control layers, the network jail, canaries, secrets, untrusted input; for each layer the implementing files and the tests that prove it |
| [data.md](data.md) | the synthetic cases, their answer keys and manifests, how a case is built, the fictional hospital's procedures, the data-handling rule |
| [evaluation.md](evaluation.md) | the evaluation code that exists, the retrieval sheet (recall@k, MRR), the score sheet, the first run of the candidate-deviation checks, where runs are stored, the recorded numbers with their run ids |
| [running.md](running.md) | install, quality gates, test markers, the CLI, the explorer, the deployment on the development machine |
| [decisions.md](decisions.md) | a digest of the load-bearing decisions, with numbers and dates |
| [threat-model.md](threat-model.md) | the claim that the jailed app, the jailed model router and the stores send no case data to another host, its conditions and exceptions, the threats with their controls and tests, the residual risks (2026-12-13) |
| [variant-b.md](variant-b.md) | a design note, not built: one model server inside a hospital network |
| [process.md](process.md) | how the repository was built: agents, plans, testers, gates and live checks |

## What it is

A demonstrator of an assistant for a hospital quality department. The target workflow: one person writes up a single in-hospital death (a mortality review) in a method they choose, the assistant shows what the case documents say with a verbatim, checked citation for every fact, and a human writes the judgement and signs. The assistant must never judge avoidability, name a root cause or point at a person (rule 11 of the project's plan, which is not published; the product decision is in [decisions.md](decisions.md), row 2026-10-11).

Two properties shape the code more than any feature:

- **The jailed app sends nothing off the machine** except calls to the model endpoint the configuration names. This is enforced in layers, from the operating system down to the process ([security.md](security.md)); the conditions and exceptions are in [threat-model.md](threat-model.md), section 1.
- **The model is configuration, not code.** Every model call goes through one contract and is written to a call log before it is sent ([architecture.md](architecture.md)).

All data is synthetic and is handled as if it were real patient data ([data.md](data.md)). Case documents and procedures are in Polish; code, comments and these documents are in English.

## What works today

The plan has six phases (0 to 5). Phase 0 (foundation) closed on 2026-11-12. Phase 1 (sources, facts, retrieval): its closing checks are met for case 1 (below), and whether that closes the phase is the owner's decision. Phase 2 (the guided session) has not started. Package 1.7 (candidate deviations) has its first stage built.

Built and covered by tests:

- **Foundation (phase 0):** settings, the in-process egress guard, the model registry and provider contract, the write-ahead call log, the network jail on the development machine, the install from a local package set with no network, the Postgres stack behind a firewall cut, the canary test.
- **Case input and case model:** the input schema, a loader that never reads the answer key, the case model, and a Neo4j store for it (`hugin/case/`, `hugin/graph/`).
- **Grid parser:** wide chart documents (observation charts, order sheets) are parsed by code, not by the model, into observations that each cite their cell (`hugin/grid/`).
- **Ingest:** `python -m hugin ingest CASE_DIR` reads a case document by document through the model and stores a case model of facts with verbatim citations (`hugin/ingest/`). A grid table too large for one answer is cut between its lines (`ingest-split-v2`); this is a trial that awaits the owner's decision.
- **Citation checker:** every stored quote must equal the source text at its offsets, code point for code point; `python -m hugin check-citations` exits 0 only at 100% (`hugin/cite/`).
- **Retrieval over procedures:** four chunker variants embedded into pgvector with HNSW, a CPU/GPU agreement check, and the retrieval sheet with recall@k and MRR (`hugin/retrieval/`). Beside the dense scan there are BM25 and RRF fusion (`retrieval-sheet --hybrid`, `retrieval hybrid RUN_ID`), run live twice; its parameters await the owner's confirmation. Numbers: [evaluation.md](evaluation.md).
- **Procedure-change path:** proposals, review and an apply script for new procedure clauses (`scripts/procedure-apply`). Four proposals are accepted; none is applied yet.
- **Score sheet v1:** `python -m hugin score-sheet CASE_ID` compares a stored case model with its answer key (`hugin/eval/`). Run live on case 1 five times on record. Its numbers are weak and are an upper bound ([evaluation.md](evaluation.md)).
- **Candidate deviations, stage 1 (package 1.7):** `python -m hugin candidates CASE_ID --checks-only` runs code checks over a typing of the 125 clauses and stores their candidates as proposals (`hugin/deviations/`). It calls no model. Run once, on case 1: 6 of 14 planted deviations found ([evaluation.md](evaluation.md)).
- **Model change by configuration:** the chat model is named once, in `[roles] chat` of `config/models.toml`, and the embedder once, in `[roles] retrieval` of `config/embedders.toml`; `python -m hugin models` prints both. The chat model is `qwen4-35b-a3b` since 2026-12-11.
- **Synthetic test data:** four cases with answer keys (`testdata/cases/`), ten procedures with 125 clauses (`testdata/procedures/`).
- **Case explorer:** a read-only API and a one-view Angular page that show the answer key's facts, the cited source fragment and the top-ranked procedure clauses of a stored retrieval run (`hugin/api/`, `app/frontend/`). It shows facts from the key, not from a model, and says so on the page.

Phase 1's closing checks (the phase plan, which is not published), on the latest live run of 2026-12-12:

- The retrieval sheet prints: met (runs of 2026-11-13, 2026-11-15, 2026-11-17 and 2026-12-12).
- Ingest of case 1 on the live model: met. Run `20261212T030921Z-5667c2` (Qwen4) stored 638 facts and 812 grid observations, and the closing check passed. The first such run, `20261117T015207Z-8d6de2` on Qwen3.6, stored 501 of 529 facts.
- The citation check on the latest result: met, 2838 of 2838 spans (100%); the first run had 2726 of 2726. Cases 2, 3 and 6 have not been ingested live, so "100% on all cases" is shown for case 1 only.
- Score sheet v1 prints: met. The numbers are weak: 46 of 58 key facts found in the latest run (score `20261212T041637Z-905d4b`; 44 and 45 in the other two Qwen4 runs; 39 in the Qwen3.6 run, which used older ingest code). Planted deviations: 0 of 14 in that run, because nothing paired facts with clauses; after stage 1 of package 1.7 the sheet `20261213T024229Z-f13b56` shows 6 of 14, with the caveats in [evaluation.md](evaluation.md): one case, the tuning case.

Checks of this page, on 2026-12-15 at commit `f71e677`: `python -m hugin --help` and the help of every subcommand print; `ruff check`, `ruff format --check` and `mypy hugin` are clean; a selection of 384 unit tests passed; `scripts/fe npm test` passed 53 tests; `scripts/casebuild/run check_all` ran 8 checks with 0 failed on each of the four cases (two checks of `check_refs` are skipped while `HUGIN_NOTES_DIR` is not set). The full unit gate of the code, commit `7e560fd`, passed 4932 tests with 1 skipped (4815 passed and 10 skipped in the public copy, which leaves out files that some tests read). The commands that need the GPU, the model router, the stores or `sudo` were not run for this page; [running.md](running.md) marks them.

Not built: the guided method session (5 Why), the versioned document with signature, the "never" rule tests, the scripted user that answers from the key, the browser session UI, the log dashboard, the outbound-payload filter, stage 2 of package 1.7 (the model's reading and sentence), the evaluation pipeline with run comparison and a regression gate, a function for a person's review of a fact or a candidate. Each is listed with its phase in [architecture.md](architecture.md#not-built-yet). The orchestration library for the guided session is not chosen (decision 16, [decisions.md](decisions.md)).

There is no CI workflow in the repository. The gates run locally ([running.md](running.md)).

## How to read the repository

| Path | What is there |
|---|---|
| `app/backend/hugin/` | the Python package (3.12): one subpackage per concern, listed in [architecture.md](architecture.md) |
| `app/backend/tests/` | pytest suites, split by marker: `unit`, `smoke`, `integration`, `egress` |
| `app/frontend/` | the explorer page (Angular 22) and its Playwright tests in `e2e/` |
| `config/` | the model and embedder registries, for TCP (`*.toml`) and for the jail's unix socket (`*.offline.toml`) |
| `deploy/devbox/` | the network jail, the firewall unit for the stores, the Neo4j settings, on the development machine |
| `scripts/` | start scripts, boundary checks, offline install, the case-building tools (`scripts/casebuild/`) |
| `supabase/` | the Supabase project `hugin_poc` and its hand-written migrations |
| `testdata/` | synthetic cases, procedures, retrieval query sets, the canary fixture |
| `tools/supabase/` | the pinned Supabase CLI and its wrapper |
| `research/` | a probe for the orchestration-library decision (`research/orchestration-probe/`): its harness is in the repository and its dependency wheels were fetched on 2026-11-15; no run has been made, so it has produced no result |
| `var/`, `vendor/` | runtime output and the offline package set; both gitignored |
| development harness | the author's rules, phase plans and build logs, written during development. They are not in the public copy; [process.md](process.md) stands in for them |

A short reading path through the code:

1. `app/backend/hugin/__main__.py` — every command and its exit codes.
2. `app/backend/hugin/core/startup.py` and `core/egress.py` — what every entry path runs first.
3. `app/backend/hugin/provider/contract.py` and `provider/transport.py` — the one way to a model.
4. `app/backend/hugin/ingest/run.py` — a case in, a case model out.
5. `app/backend/hugin/cite/checker.py` — the citation rule.
6. `app/backend/hugin/retrieval/sheet.py` and `retrieval/metrics.py` — how retrieval is measured.

Most modules start with a docstring that states their contract; the design notes they cite (named `ingest-v1`, `retrieval-v1` and so on) are working notes of the author and are not published.
