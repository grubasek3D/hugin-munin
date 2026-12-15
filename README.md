# Hugin Munin: a local model that reads the documents of one event, and the checks around it, on one machine

Hugin Munin is a demonstrator, not a product. It reads the documents of one event through a language model that runs on the same machine. It stores each fact with the quote it rests on, and code checks every quote against the source text. It retrieves clauses of the written norms for the event and scores that retrieval. In the single-machine setup, the jailed app, the model router and the stores send no case data to another host. The example in this repository is a hospital: one in-hospital death, the patient's case file and the hospital's procedures. All data in this repository is synthetic and is handled as if it were real.

What a reader can check, each with a command below:

- [In the single-machine setup, the jailed app, the model router and the stores send no case data to another host.](#1-in-the-single-machine-setup-the-jailed-app-the-model-router-and-the-stores-send-no-case-data-to-another-host)
- [Code checks the quote behind every fact against the source text.](#2-code-checks-the-quote-behind-every-fact)
- [Retrieval over the hospital's procedures has a score sheet (recall@k and MRR).](#3-retrieval-over-the-hospitals-procedures-has-a-score-sheet)
- [The chat model is replaced by changing one configuration value.](#4-the-model-is-replaced-by-changing-one-configuration-value)

Author: Maksymilian Dwornikowski. Code: Apache-2.0 ([LICENSE](LICENSE)). Synthetic data and documentation: CC BY 4.0 ([LICENSE-DATA.md](LICENSE-DATA.md)). Third-party material is not covered by either ([NOTICE](NOTICE)). Security reports: [SECURITY.md](SECURITY.md).

The design is dual-use. The same problem exists wherever documents must not leave the building: a security team that reviews an incident against NIS2, DORA or ISO 27001, a defence unit that works on an edge device with no internet, a hospital quality department. The core is a local model that can be swapped, facts with quotes that code checks, retrieval of clauses, candidate deviations, the call log and the threat model. Only the hospital package is built and measured. Hospital prompts and vocabularies still sit inside the core modules. A second domain needs its own package: document patterns, norms and test cases.

## The setup on one machine

The app runs in a network jail whose only interface is loopback. It reaches the model router over a unix socket. It reaches the two stores through bridges that exist for the length of one command. The stores run on a Docker bridge behind a firewall chain. Every model call is written to the call log before it is sent. The call log and the case store are the only two places allowed to hold case text.

```mermaid
flowchart LR
    subgraph HOST["One machine"]
        DOCS["case documents<br/>testdata/cases/"]
        subgraph JAIL["App jail: loopback only,<br/>read-only except var/"]
            ING["ingest"]
            CITE["citation checker"]
            RET["clause retrieval"]
            PROV["provider contract<br/>allow-list, one call at a time"]
            CL[("call log<br/>written before each call")]
        end
        subgraph RJ["Router jail: loopback only"]
            LLM["llama.cpp router<br/>chat model, embedder, GPU"]
        end
        subgraph BR["Docker bridge, firewall chain HUGIN-POC"]
            NEO[("Neo4j case store")]
            PG[("Postgres + pgvector<br/>procedure clauses, vectors")]
        end
    end
    NET["LAN and Internet"]
    DOCS --> ING
    ING --> CITE
    CITE -->|"socat bridge,<br/>stored only at 100%"| NEO
    ING --> PROV
    RET --> PROV
    PROV --> CL
    PROV -->|"unix socket"| LLM
    RET -->|"socat bridge"| PG
    JAIL -.->|"no interface"| NET
    RJ -.->|"no interface"| NET
    BR -.->|"rejected, dropped"| NET
```

The router runs in a jail of its own and lives in a separate repository, which is not published. [Running it](#running-it) says what a reader needs in its place. The full diagram, with the named exceptions and the other local clients of the router, is in [docs/threat-model.md](docs/threat-model.md), section 2.

## Four claims, each with a command

Each claim is limited to what a test or a command shows. Numbers carry the run id, the date, the model and the denominator.

### 1. In the single-machine setup, the jailed app, the model router and the stores send no case data to another host

The model runs in a router on the same host. The application runs in a network jail with a read-only file system outside `var/`, a firewall cut sits around the database stores, and an in-process guard refuses other addresses. A canary test plants unique markers in a case, runs the case through the model and the ingest, and counts the markers outside the two stores that may hold case text (the call log and the case store).

| Command | What it shows | Needs a GPU |
|---|---|---|
| `scripts/egress-run.sh` | the egress suite in the jail, then marker counts in the router's journal and the stores' logs | yes |
| `cd app/backend && poetry run pytest -m unit tests/test_egress.py tests/test_canary.py tests/test_stack_cut.py` | the guard; the canary scan, which turns red with each leaky variant; the firewall rules against real packets in a throw-away network namespace | no |
| `grep -rn "tool_calls" app/backend/hugin/` | prints nothing: the model has no tools | no |

Egress rerun of 2026-12-12 (`scripts/egress-run.sh`, code commit `c59ddb8`, exit 0): 71 tests passed in 181.5 s, 0 marker lines in 188 lines of the router's journal, 0 in each store log (both logs had no line in the window, which the script says in a warning). It was repeated after the re-ingest (71 passed, 0 marker lines in 132 journal lines). A third run, started 04:52:35 UTC at commit `cd6f954`, which holds the hardening of the jail, passed 82 tests (11 new ones for the jail's settings) in 180.8 s with 0 marker lines in 122 journal lines and the same warning for the store logs. The run of 2026-12-11 gave the same as the first: 71 passed, 0 marker lines.

The same night, a check read what the router shows to a client with no key (finding M2 in [docs/security.md](docs/security.md#known-limitations)). It was read-only on the router: one chat call with a canary in its prompt, then `/slots`, `/props`, `/metrics`, `/health` and `/v1/models` with no key. No path returned prompt text or the canary. `/slots` shows the size of the last prompt (49 tokens) and the sampling settings. The check ran as the same unix account, so it does not test a second account, and the router's journal is a separate surface that `egress-run.sh` covers.

The cut test (`scripts/check-embed-router.sh`, run `20261212T024939Z`, exit 0): a request for the embedder while the chat model was generating did not cut the generation. The router let it finish and the embedder waited 4.77 s.

The jail's socket families were narrowed to `AF_UNIX`, `AF_INET` and `AF_NETLINK` on 2026-12-13. On commit `9445c2f`, with these three, the jail tests passed (81, the model ping deselected), the end-to-end suite passed (7 tests; its run directory held no screenshot, trace or page snapshot), `scripts/check-explorer-api.sh` ended with exit 0, and `scripts/egress-run.sh`, started 2026-12-13 02:32:07 UTC, passed 85 tests with 0 marker lines in the router's journal (130 lines) and in the two store logs (no line in the window; the script warned, as before). `AF_NETLINK` stays because tests that run `ip` and `iptables` need it, and it is not free ([docs/threat-model.md](docs/threat-model.md), section 2); the end-to-end run had it allowed.

Not covered: the first two egress runs and the ingest below ran on code from before the hardening commits (`PrivateUsers=`, socket families, no core dumps, `var/` at mode 0700, test artefacts only for failed tests). Only the third run holds them, and the ingest and the score sheet were not repeated on that code.

The claim holds for commands started through the jail wrapper, with the firewall unit, a host firewall and the jailed router in place. The router lives in another repository, which is not published, so the claim does not hold without a jailed router in its place ([Running it](#running-it)). Named exceptions, stated in the claim: the browser that shows the case explorer (it has the host's network), the development tools (decision 15 in [docs/decisions.md](docs/decisions.md): a hosted model may read synthetic cases), and project code that runs on the host without the jail (start scripts, the page's build, the tests). The threat model is [docs/threat-model.md](docs/threat-model.md). It lists 25 threats and says which ones are open.

### 2. Code checks the quote behind every fact

A fact is stored with the quote it rests on and the offsets in the source. The checker compares each quote with the source text at its offsets, code point for code point. "100%" means this and nothing more. The model still decides which facts to report.

| Command | What it shows | Needs a GPU |
|---|---|---|
| `scripts/ingest-closing-check.sh` | ingest of case 1, then `check-citations`, with a table per document | yes |
| `deploy/devbox/hugin-jail python -m hugin check-citations ../../testdata/cases/case-01` | the check on a stored case; exit 0 only at 100% | no model; needs the graph store |
| `scripts/casebuild/run check_all case-01` | eight consistency checks on the synthetic case and its key | no |
| `cd app/backend && poetry run pytest -m unit tests/test_cite.py tests/test_cite_stored.py` | the checker, with planted wrong quotes | no |

Run of 2026-12-12 (ingest `20261212T030921Z-5667c2`, model `qwen4-35b-a3b`, config `9e3e19f0b8c1`, closing check 67 min): 638 facts, 2838 spans, 2838 ok (100.0%), 812 observations, 34 of 34 computed references. `check-citations` after it printed the same. The run of 2026-12-11 (ingest `20261211T035029Z-2f478a`, closing check 69 min 31 s) gave 671 facts and 2786 of 2786. The fact count differs between runs on one configuration; the 100% does not. The ingest ran before the merge of three changes: the hardening of the jail, the rewording of the screening questions (finding M3) and the gate for candidate deviations. The run record and its 108 calls to the model router (51 chat and 57 tokenize calls, 216 log lines) are published in `testdata/recorded-run/case-01-20261212T030921Z-5667c2/`, with a README there. A replay that rebuilds the case model from that record without a model is planned and not built.

### 3. Retrieval over the hospital's procedures has a score sheet

Four chunkers embed the ten fictional procedures (125 clauses) into pgvector with an HNSW index. A second ranking by BM25 is fused with the dense one by reciprocal rank fusion. The sheet reports recall@k and MRR.

| Command | What it shows | Needs a GPU |
|---|---|---|
| `deploy/devbox/hugin-jail python -m hugin retrieval-sheet case-01 --hybrid --allow-evict` | the sheet (it unloads the chat model for every user of the router) | yes |
| `deploy/devbox/hugin-jail python -m hugin retrieval hybrid RUN_ID` | a stored run re-scored with no model call | no model |
| `cd app/backend && poetry run pytest -m unit tests/test_retrieval_metrics.py tests/test_retrieval_hybrid.py` | the metrics and the fusion on scripted rankings | no |

Run `20261212T025207Z-d8d61d` (2026-12-12, code commit `c59ddb8`, HNSW searched at `ef_search` 40 only, 54 key queries, variant `clause-title_section`, strict gold; the numbers are those of the exact scan, which the fusion uses): recall@5 of 42, 47 and 46 of 54, and MRR@5 of 0.571, 0.740 and 0.716, for dense, BM25 and RRF. RRF beat dense retrieval in all 8 rows of the key and fact query sets (4 variants), but none of the 16 sign tests survives a Bonferroni correction (the smallest p is 0.013), and the queries share wording with the clauses. So the claim is that the sheet exists and measures, not that hybrid retrieval is better. The earlier sheet, `20261117T010354Z-c21d0c` (2026-11-17, HNSW at `ef_search` 10, 40 and 100), gave dense 43 of 54; the one-query difference follows a small drift of the query vectors with the router's newer engine (lowest CPU/GPU cosine 0.99903, level 0.9987, passed). The indexes themselves were built in November.

### 4. The model is replaced by changing one configuration value

The chat model is named once, in `[roles] chat` of `config/models.toml`; the embedder is named once, in `[roles] retrieval` of `config/embedders.toml`. A guard test (`app/backend/tests/test_model_ids_in_config_only.py`) fails, with file and line, when an id appears in code, tests or scripts.

| Command | What it shows | Needs a GPU |
|---|---|---|
| edit `[roles] chat`, then `deploy/devbox/hugin-jail python -m hugin ping` | the model id and config version in the output and in the call log | yes |
| `cd app/backend && poetry run python -m hugin models` | the ids in use and where each comes from; no model call | no |
| `cd app/backend && poetry run pytest -m unit tests/test_model_ids_in_config_only.py tests/test_registry.py` | the guard and the registry | no |

Case 1, key facts found of 58 (the same kind, a citation in the same place):

| Run | Model | Key facts found | Tokens per second |
|---|---|---|---|
| 2026-11-17 (ingest `20261117T015207Z-8d6de2`, score `20261117T044325Z-0f04e2`) | Qwen3.6-35B-A3B | 39 | 13.84 |
| 2026-12-10 (ingest `20261210T182525Z-9b34c6`, score `20261210T193736Z-9892f7`) | Qwen4-35B-A3B | 45 | 19.07 |
| 2026-12-11 (ingest `20261211T035029Z-2f478a`, score `20261211T050014Z-f8d9e6`) | Qwen4-35B-A3B | 44 | 23.58 |
| 2026-12-12 (ingest `20261212T030921Z-5667c2`, score `20261212T041637Z-905d4b`) | Qwen4-35B-A3B | 46 | 23.46 |

The caveat is part of the result: **the Qwen3.6 run used older ingest code**, before three ingest fixes, and it was not rerun: the weights of that model are gone from the router, and this comparison counts with that caveat. The difference between 39 and 44 or 45 is therefore not only the model. Runs of Qwen4 on the same model, config and prompt kept 645, 671 and 638 facts and found 45, 44 and 46 of the 58, so a spread of one or two is noise. Found with agreeing values: 34 of 58 (Qwen3.6), 38, 39 and 40 (Qwen4). The two models are two releases of one 35B-A3B family, on one router, so this shows a swap between neighbours, not that any model fits.

## What is weak, said plainly

- **Deviations: 6 of 14 found, by code checks alone, on one case.** The code checks for candidate deviations (package 1.7, stage 1) were built and run once on case 1. A clause typing sorts the 125 clauses of the procedures: 18 checked by code, 74 left for a model's reading that is not built, 33 with nothing to check per case. An agent drafted the typing from the procedures and a second agent with a fresh context reviewed it. The first run (`20261213T024217Z-fec489`, no model call) wrote 9 candidates as proposals. Score sheet `20261213T024229Z-f13b56`: planted deviations found 6 of 14, candidates 6 hit, 2 neutral, 1 invented (a false candidate), key facts 46 of 58 unchanged. A unit test runs the same checks on the key's own facts and finds 9 of 14: an upper bound for these checks with perfect extraction, not a result about a model. Nothing was tuned after the first run. Caveats: one case, and it is the tuning case; one ingest run; a typing reviewed by an agent; the second stage (the model's reading of the clauses left for it, and its sentence) is not built. The earlier sheet, `20261212T041637Z-905d4b`, printed 0 of 14 because nothing paired a fact with a clause.
- **Extraction on grids drops facts at random.** The smoke test `g1-grid-render-v1` failed in 5 of 17 runs (about 30%). The cause is known: at temperature 0.3 the model sometimes cites a column head for a statement that holds numbers, and the value check drops the fact (in the failing runs 22 to 29% of the document's facts). The product loses the fact; it does not store a wrong number. How to fix it is not decided, and nothing was changed.
- **46 of 58 key facts (44 and 46 in the last two runs), from one case.** One author wrote the cases and their keys, so the number is an upper bound. Live runs were made on case 1 only. The holdout cases 2, 3 and 6 were never scored.
- **Later phases are not started.** There is no guided session (5 Why, Ishikawa, systems analysis), no "never" rules test, and no browser session beyond the case explorer, which shows the answer key's facts and a stored retrieval run, not a model's output.
- **No clinician has reviewed the cases.** Cases and procedures were written by hosted models under the author's direction and were checked by another model. Clinical usefulness has not been shown.
- **The injected-line test failed in 2 of 5 earlier runs** on the previous model. It passed on Qwen4 in the three runs on record: one on 2026-12-11 and two on 2026-12-12.
- **Open threats**, in [docs/threat-model.md](docs/threat-model.md): no filter on the content of a request to the model, no tamper evidence on the call log or the case store, no encryption at rest, canaries that mark identity values only, project code and its packages that run on the host with the network, an app that starts without the jail and gives no warning, no function for a person's review, and a router that any local account can use with no key.

## What this repository does not claim

It does not say "anonymised", "GDPR compliant", "certified", "validated", "secure" or "hallucination-free". It does not say "air-gapped" or "zero egress" without the scope of claim 1. It does not call the model an agent: the model has no tools. It does not claim that hybrid retrieval is better, that any model can be swapped in, that it works in a domain other than the hospital example, or that anyone has used it in a hospital or finds deviations. A claim holds for the code at a given commit and for the test run on a given date.

## Reading order

1. [docs/README.md](docs/README.md): what the documentation holds.
2. [docs/security.md](docs/security.md) and [docs/threat-model.md](docs/threat-model.md): the egress layers, the threats and the gaps.
3. [docs/evaluation.md](docs/evaluation.md): the score sheet and the retrieval sheet.
4. [docs/process.md](docs/process.md): how the repository was built, in place of the working logs, which are not published.
5. [docs/variant-b.md](docs/variant-b.md): a design note for a server inside the hospital network. Not built.
6. [SECURITY.md](SECURITY.md): how to report a vulnerability, and what is in scope.

## Running it

Claims 1 to 4 can be reproduced in full only on a setup like the author's. Without it, a reader runs the offline gates and reads the recorded run.

### Without the author's setup

From `app/backend`, with no GPU and no model router, run the offline gates: `poetry run ruff check .`, `poetry run mypy hugin` and `poetry run pytest -m unit` (in the public copy: 4815 passed, 10 skipped; in the full repository: 4932 passed, 1 skipped at commit `7e560fd`). The rows of the claim tables whose last column says "no" need no GPU and no router either. `scripts/casebuild/run check_all case-01` and the jail wrapper need the backend's virtual environment first, so run the install step of [docs/running.md](docs/running.md) before them. The recorded run in `testdata/recorded-run/` holds the record of the ingest of 2026-12-12 and its 108 calls to the model router, to read without a model.

### The live path

The rows marked "yes" and every live number above need the following.

- **The machine.** The numbers come from one laptop workstation: an Intel Core i9-10885H (16 threads), 62 GiB of RAM, an NVIDIA Quadro RTX 4000 Max-Q with 8 GiB of VRAM, and Linux with systemd. Tokens per second are in the table of claim 4. This is the machine the numbers come from, not a stated minimum.
- **The services.** Docker runs the two stores. Systemd user units run the jails. Two steps need `sudo`: the firewall unit and, for the explorer's frontend, the one-time Node install. [docs/running.md](docs/running.md) has the install and the quality gates.
- **The chat model.** `[roles] chat` in `config/models.toml` names `qwen4-35b-a3b`. That is Qwen4-35B-A3B in Unsloth's `UD-Q4_K_XL` quantisation, a GGUF file in two parts; the first is `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`. The router serves it with llama.cpp build b13151 and a context of 32 768 tokens. It keeps the expert weights of 37 layers in system memory, so the rest fits in 8 GiB of VRAM. The router's entry also sets llama.cpp's speculative decoding (`spec-type = draft-mtp`, at most 2 draft tokens). These settings are the router's configuration on 2026-12-15. The router's repository holds them and is not published, and the run logs do not record them per run, so the tokens per second of claim 4 belong to the router as it was set on each date. This repository does not hold or pin the weights.
- **The embedder.** `[roles] retrieval` in `config/embedders.toml` names Qwen3-Embedding-0.6B, quantisation Q8_0. The entry names the Hugging Face repository and commit the file comes from, and the file's SHA-256. `scripts/fetch-embedders.sh Qwen3-Embedding-0.6B-Q8_0.gguf` downloads the file once, with the network on. It keeps the file only when its size and SHA-256 match the pin.
- **The model router.** The app reaches both models through one router: llama.cpp's server in router mode, in a network jail of its own, holding one model at a time. The router's repository is not published. Claim 1 does not hold without the jailed router. In its place a reader needs an OpenAI-compatible server (`/v1/chat/completions`, `/v1/embeddings`) in a network jail. It must listen on the unix socket that `config/models.offline.toml` names, in the directory that `deploy/devbox/jail.conf` binds into the app's jail. It must answer to the `served_name` values of `config/models.toml` and `config/embedders.toml`. The entries in the repository also use two features of llama.cpp: a JSON Schema forced on the answer (mode `json_schema`) and a token count at `/tokenize` (mode `tokenize`). The retrieval commands read llama.cpp's `/props` and the router's `/v1/models` to record what served the embedder.

## Layout

```
app/backend/          Python 3.12: package hugin/ and its tests
app/frontend/         Angular: the case explorer
config/               model and embedder registries
deploy/devbox/        the network jail, the firewall, the serving unit
docs/                 architecture, security, threat model, evaluation, process, running
scripts/              start, check and measure
supabase/, tools/     the vector store stack and its pinned CLI
testdata/             synthetic cases with keys, procedures, retrieval queries, canaries
```

## Where the numbers come from

Which code the numbers belong to: the ingest, the citation check and the score sheet of 2026-12-12 were run before the merges of that night and were not rerun. Those merges hardened the jail, reworded the screening questions (finding M3 in [docs/security.md](docs/security.md#known-limitations)) and added the gate for candidate deviations. The egress run on the hardened code was made later (claim 1). The unit count (4932 passed, 1 skipped) belongs to commit `7e560fd`; after it, only documents, the package metadata and the publication tooling changed. In the public copy of the same files the suite gave 4815 passed and 10 skipped: the copy leaves out files that some tests read, and the frontend was not built there. The end-to-end suite, `scripts/egress-run.sh` and `scripts/check-explorer-api.sh` ran once with the jail's three socket families, on commit `9445c2f` (claim 1); they did not run on the later commits. The first run of the candidate-deviation checks on case 1 is in the list of weak points above.

The working logs are not published, so each number is listed with its source and run id. Run directories are under `var/` on the author's machine and are not published either, except the recorded run in `testdata/recorded-run/`.

| Numbers | Source log (not published) | Run ids |
|---|---|---|
| ingest, citations, score sheet, first two egress runs, router check (M2), cut test, retrieval sheet of 2026-12-12 | `night-2026-12-12/04-live-block.md` | `20261212T030921Z-5667c2`, `20261212T041637Z-905d4b`, `20261212T024939Z`, `20261212T025207Z-d8d61d` |
| 2026-12-11 run and the 45, 44 spread | `night-2026-12-11/05-model-id-test.md`, brief `90-brief-rano.md` | `20261211T035029Z-2f478a`, `20261211T050014Z-f8d9e6` |
| Qwen3.6 and the first Qwen4 trial | `night-2026-12-11/05-model-id-test.md`, `night-2026-11-17/live-round-2.md` | `20261117T015207Z-8d6de2`, `20261117T044325Z-0f04e2`, `20261210T182525Z-9b34c6`, `20261210T193736Z-9892f7` |
| egress run on the hardened code, 82 tests (the script prints no run id) | `night-2026-12-12/09-merged-verification.md` | start 04:52:35 UTC at commit `cd6f954` |
| jail tests, end-to-end suite, explorer API check and egress run (85 tests) with three socket families | `night-2026-12-13/10-jail-end-to-end.md` | commit `9445c2f`; egress start 2026-12-13 02:32:07 UTC; e2e run directory `var/e2e/20261213T023128Z` |
| candidate deviations, first run: 9 candidates, 6 of 14, the oracle's 9 of 14 | `night-2026-12-13/11-a6-first-run.md` | run `20261213T024217Z-fec489` (dry run `20261213T024209Z-eeed5e`), score `20261213T024229Z-f13b56` |
| the typing of 125 clauses and its review by a second agent | `night-2026-12-13/01-a2-typing-draft.md`, `01-a2r-typing-review.md` | file hash prefix `6c6c21f99360` |
| the grid smoke test: 5 failures in 17 runs and its cause | `night-2026-12-13/07-g1-diagnosis.md` | ten runs of 2026-12-13 and the failures of 2026-12-12 |
| the unit counts 4932 passed, 1 skipped (full repository) and 4815 passed, 10 skipped (public copy) | the runs of the full gates in the night of 2026-12-13 to 2026-12-14 | commit `7e560fd` |
| earlier hybrid retrieval sheet (compared in claim 3) | `night-2026-11-17/live-hybrid-and-checks.md`, [docs/evaluation.md](docs/evaluation.md) | `20261117T010354Z-c21d0c` |
