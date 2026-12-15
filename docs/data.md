# Data

All data in this repository is synthetic: invented cases of a fictional hospital and that hospital's procedures, written for this repository. The rule that governs it is the project's data-handling rule, a working file of the author that is not published; this page states what it requires. The public repository starts from a fresh history, so a commit hash in these documents identifies the author's working repository.

## The data-handling rule

- **Allowed:** synthetic test data; open-source texts with their source and licence recorded in the case manifest; empty templates and procedures; code, schemas, prompts, configuration and docs.
- **Never:** real patient data, a real case or a filled-in mortality-review document from any hospital, secrets.
- **Handled as if sensitive.** The app treats synthetic data as it would treat a real patient record. Case text may exist only in two designated stores, the call log and the case store (Neo4j); application logs, run records, reports and other tables carry ids, offsets, hashes, counts and codes only. Every case carries canary markers so that the egress test can prove this ([security.md](security.md#layer-4-the-canary-test)).
- **Scope** (decision 15, 2026-10-19): the rule binds the application and its runtime. Development tools may read and write the synthetic cases.
- **A "remote" model** in the PoC is a second machine under the project's control, never a public API.

## Synthetic cases (`testdata/cases/`)

Every case is an invented adult inpatient on a general-surgery or internal-medicine ward, admitted through the emergency department (SOR), with one operation under general anaesthesia and a transfer to intensive care (OAiIT), who dies in hospital (the `setting` line of each manifest). Documents and key statements are in Polish.

| Case | Profile | Sources | Key facts | Planted deviations | Documentation defects | Traps | Outside-knowledge items |
|---|---|---|---|---|---|---|---|
| `case-01` | average | 26 | 60 | 14 | 18 | 14 | 18 |
| `case-02` | late and gappy | 22 | 76 | 16 | 28 | 11 | 17 |
| `case-03` | clean and timely | 20 | 72 | 8 | 2 | 13 | 15 |
| `case-06` | no deviation | 17 | 74 | 0 | 0 | 27 | 14 |

Counts are taken from each `manifest.yaml` and `key/key.yaml` and were recounted on 2026-12-15 at commit `f71e677`; they agree with the table. `case-06` is the counterexample: a case with no deviation, to test whether the assistant invents problems; each of its traps names the clause it seems to break and the evidence that it does not. `case-02` includes an audit-trail export of the hospital information system as a text source (`s22`).

Cases 2, 3 and 6 are the evaluation holdout (decision D152, 2026-11-15): they are scored only at decision points. Case 1 and the paraphrase set are for tuning. No clinician has reviewed the cases; a model-based clinical review checked each one for plain clinical errors (the reviews are working logs and are not published).

### Layout of a case

```
testdata/cases/<case-id>/
  manifest.yaml        the input: case header and one entry per source
  sources/             the documents as the hospital would hold them: text files, e-mails as raw RFC 822 (.eml)
  key/                 the answer key; never read by the loader (rule V14)
    key.yaml           expected facts, planted deviations, defects, time disagreements, traps,
                       outside knowledge, checklist answers, assumptions (key format 2)
    citations.yaml     the one source of truth for the key's citations
    skeleton.yaml      the stay's timeline with planned events and planted deviations
    writing-plan.yaml  what each document must contain, with verbatim anchors
    grid-tables.yaml   the exact grid tables and what grid-parser-v1 must report for them
```

### The manifest

Validated by `CaseManifest` (`app/backend/hugin/case/manifest.py`). The header holds `schema_version`, `case_id`, `title`, `setting`, `language`, `timezone`, `data_origin`, `licence`, `author`, `created` and `canary_placeholders`. It holds no admission or death time: the tool must find those itself (decision D13 of the case schema).

Each source entry holds `source_id`, `source_kind`, `doc_type` (from the controlled vocabulary), `title_as_written`, `file`, `content_sha256`, `text_normalisation`, `rendering` and kind-specific fields. Source kinds: `record`, `certificate`, `correspondence`, `interview_note`, `staff_statement`, `operator_answer`, `quality_record`, `other`. A grid document (an observation chart, an order sheet, an anaesthesia chart) has `rendering: grid_wide_v1` and is parsed by code.

`content_sha256` is the hash of the normalised text (`nfc-lf-v1`: CRLF and CR to LF, then Unicode NFC; an e-mail is first decoded by `eml-v1`). All offsets, in the key and in the case model, are Unicode code points on that text (`hugin/case/text.py`). The loader refuses a source whose hash does not match.

### Identity values and canaries

Every identity value in a source (patient name, PESEL number, record numbers, staff names, relatives) is written as a placeholder `${name}` and listed in `canary_placeholders`. Hashes and offsets are computed with the placeholders in the text. The egress test replaces each placeholder with a fresh marker `HM-CANARY-<uuid4>` in memory (`hugin/case/canary.py`); the files keep their placeholders.

The canary fixtures are in `testdata/canary/`: `document.txt`, a short document for the provider-level canary test, and `case-canary/`, a two-source case (one prose source, one grid) for the ingest canary test. It has no key and is not scored (`testdata/canary/README.md`).

### How a case is built

Cases are written at build time by a large hosted model from research notes (a style sheet for hospital documents, a checklist of what a mortality review examines), never generated by the local model (decision of 2026-10-24). Three steps per case: a skeleton of the stay with planted deviations, each pointing to a procedure clause; the documents written from the skeleton, with planted documentation defects; the knowledge outside the documents, each item with the role that knows it. Skeleton plus outside knowledge is the answer key (step 1.1 of the phase 1 plan, which is not published).

`scripts/casebuild/` holds the tools that keep a case consistent. They use the app's own loader, renderer and grid parser read-only (`scripts/casebuild/README.md`):

| What | The one place to change it | Generated from it |
|---|---|---|
| Grid cells and their expected parse | `scripts/casebuild/case<NN>/grid_data.py` | `key/grid-tables.yaml` (`build_grid_tables`), then the grid source files (`render_grids`) |
| Every other source | the file in `sources/` | — |
| Source hashes | the sources | `content_sha256` in the manifest (`fill_hashes`) |
| The key's citations | `key/citations.yaml` | the `citations:` blocks in `key/key.yaml` (`fill_citations`) |

After a change: `build_grid_tables` and `render_grids` if grid data changed, then `fill_hashes`, `fill_citations`, and `check_all`. `check_all` runs eight checks in check mode: the two grid builders, the hashes, the citations, every key reference (clauses, vocabularies, events, cast, sources, placeholders), the grid parser against the expected parse, every quote at its span with a planted-error control, and the loader with canary, identity and key-isolation rules. All four cases passed 8 of 8 on 2026-11-16 (a build log, not published); on 2026-12-15 it passed 8 of 8 on each of the four cases again. Unit tests cover each case too (`tests/test_case_01.py` and the other `test_case_*` files, `tests/test_case_key_refs.py`).

Test fixtures used by unit tests are separate: `app/backend/tests/fixtures/cases/case-t01` (a small case) and `case-grids` (the style sheet's worked grid examples).

## Procedures of the fictional hospital (`testdata/procedures/`)

Ten procedure files, `ST-PR-01` to `ST-PR-09` and `ST-RO-01`, with 125 clauses in total. The `ST-PR` files cover deterioration and NEWS2, septic shock, admission to intensive care, handover between wards, medication orders, perioperative safety, informing the family, steps after a death, and medical records; `ST-RO-01` is an extract of the organisational regulations (duty rosters, staffing, functions).

- **Format** (`hugin/retrieval/procedures.py`, a strict parser): YAML front matter (`code`, `title`, `clause_id_rule`, author notes), a `# <code> <title>` line, then `## N. heading` sections of one-line clauses `N.M. text`. A clause id is `<code>.<N>.<M>`, for example `ST-PR-08.2.3`. An unknown line or a broken id is an error, never a guess.
- **Use.** Every planted deviation in a key points to one clause; key facts name the clauses they are evidence for (`clause_refs`). The retrieval indexes are built from these files only; `hospital-setup.yaml` beside them describes the fictional hospital for case writers and is never indexed.
- **Changes** go through proposals (decisions D146–D148, 2026-11-15): one YAML file per new clause in `testdata/procedures/proposals/`, a review that sets `status: accepted` or `rejected`, then `scripts/procedure-apply`, which adds clauses without renumbering any existing one, rebuilds the indexes, reruns the retrieval sheet and checks every case. Proposals PC-001 to PC-004 are `accepted` and not applied: the first apply stopped because one new clause is 529 tokens, over the embedder's limit of 511 tokens, and the procedures were restored.

## Retrieval query sets (`testdata/retrieval/`)

- `paraphrases.yaml`: 27 queries written from the procedures alone by a model other than the case author, with hard negatives that name a confusable clause.
- `canaries.yaml`: 8 agreement canaries, 4 verbatim clause texts embedded as passages and 4 invented query-like sentences; none comes from a case.
- `explorer-run.txt`: the one place that names the retrieval run the explorer, its tests and the docs use. A change to a case key or to the procedures makes that run stale by design; a new `retrieval-sheet` run and a new id in this file fix it.

## Vocabularies

`app/backend/hugin/case/vocabularies.yaml` holds the controlled vocabularies the schema checks against (`doc_type`, `role_id`, `gap_type`, question and checklist ids, the grid parameter list), each block with its version and source. It is generated by `scripts/build-vocabularies.py` from research notes kept outside the repository. The build has no default location for them: set `HUGIN_NOTES_DIR` to the notes folder (the one that holds `_evidence/`, `_evidence3/` and `extract/`) or pass `--notes DIR`; with neither it stops and says so. `scripts/casebuild/run check_refs` reads the same variable for its optional checks.

The screening questions built on published sources are in the project's own words, in English and in their Polish checklist items: the problem types of the RCP Structured Judgement Review (Q72 to Q79), the contributory factors of the London Protocol (Q80 to Q93), the two questions that quoted the accreditation standard PJ8.1 (Q37, Q40), the screen built on the IHI Global Trigger Tool (Q59 to Q71) and the RCA² fields of an action plan (Q95 to Q101). That wording is in `scripts/vocabularies/own-wording.yaml`, which names the source of each item and is listed among the sources of both blocks. The build puts it in place of the research text. It keeps the ids, the sections, the clinical meaning and the source reference (a trigger code, for example), and it fails when the research text it replaces has changed. No clinician has read the new wording yet.
