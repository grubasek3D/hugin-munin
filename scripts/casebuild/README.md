# casebuild — rebuild and check a synthetic test case

Build-time tools for the cases in `testdata/cases/<case-id>/`. They use the app's own loader, renderer and grid parser from `app/backend` read only, and never change app code. Every path comes from `paths.py`, which finds the repository root from its own location; a case is named by its id or its directory.

Run a tool through the wrapper, which uses the backend's Python:

```
scripts/casebuild/run check_all case-01
scripts/casebuild/run fill_citations case-01 --check
```

## Sources of truth

| What | The one place to change it | Generated from it |
|---|---|---|
| Grid cells and their expected parse | `case<NN>/grid_data.py` (`case01/`, `case02/`, `case03/`, `case06/`) | `key/grid-tables.yaml` (`build_grid_tables`), then the grid sources (`render_grids`, frames in `case<NN>/frames.py`) |
| Every other source file | the file in `sources/` | — |
| Source hashes | the sources | `content_sha256` in `manifest.yaml` (`fill_hashes`) |
| The key's citations | `key/citations.yaml` | the `citations:` blocks of `key/key.yaml`, and its traps' `sources` (`fill_citations`) |
| Everything else in the key | `key/key.yaml` | — |

Do not edit a generated part by hand: the next run overwrites it, and `check_all` fails until it matches.

## After changing a case

1. If grid data changed: `run build_grid_tables case-01`, then `run render_grids case-01`.
2. `run fill_hashes case-01`.
3. `run fill_citations case-01`. This fails, writing nothing, if a quote no longer occurs exactly once; fix `key/citations.yaml`.
4. `run check_all case-01`.
5. In `app/backend`, run `.venv/bin/pytest -m unit`: `tests/test_case_01.py` and `tests/test_case_key_refs.py` cover the case.

## The tools

| Tool | Does |
|---|---|
| `build_grid_tables` | writes `key/grid-tables.yaml` from the case's grid data; `--check` compares only |
| `render_grids` | writes the grid sources from `key/grid-tables.yaml` in their frames; `--check` compares only |
| `fill_hashes` | writes `content_sha256` of every source into the manifest (in place); `--check` |
| `fill_citations` | resolves `key/citations.yaml` into TextSpans and writes them into `key/key.yaml` (in place); `--check` |
| `check_refs` | every key reference: clauses (1.2), vocabulary, events, cast, sources, placeholders, D13. It also checks def.* ids and procedure topics against the research notes, which are read only. The folder comes from `--research DIR` or from the environment variable `HUGIN_NOTES_DIR` (no default); with neither, those checks are skipped and `check_refs` says so, and `check_all` still passes |
| `check_grids` | grid-parser-v1 against `expected_parse`, field by field; every observation's span is its cell; the planted missed rounds are found |
| `check_citations` | every citation's quote stands at its span, with coverage rules, then a control with 7 planted errors |
| `check_case` | loader, canary markers, V13, D13, V14 (1.1) |
| `check_all` | all of the above in `--check` mode, one line each |
| `check_anchors` | every verbatim anchor of `key/writing-plan.yaml` stands in its source exactly once; sources not written yet are listed and skipped (`--require-all` counts them). Not part of `check_all`: on case 1 it flags the planted copy-forward of s04 (dft.06), which repeats an anchor by design |

Helpers: `paths.py` (locations, and the research folder from `HUGIN_NOTES_DIR`), `caselib.py` (read, render, parse, find a cell), `procs.py` (procedure clauses), `gridcalc.py` (NEWS2, due rounds, longest intervals for the grid data), `layout.py` (the printed table and printout frame). Case-specific data lives in `case<NN>/`, for example `case01/`. Case 2 (`case02/`, step C2a, 2026-11-14) renders its four grid sources with every frame line in `case02/frames.py`; `layout.footer` takes the case's printout day. Case 3 (`case03/`, step C3a, 2026-11-14) does the same; its `grid_data.py` computes the G2 checks by case 2's rules in a copy of its own, so that the two data sets stay independent. Case 6 (`case06/`, step C6a, 2026-11-14), the case without any deviation, renders its three grid sources the same way. For it, three tools take a key with no deviation and no defect: `check_citations` plants its control's errors 2 and 3 in facts when there is no deviation or defect to carry them, `fill_citations` accepts an empty group in `citations.yaml`, and `check_refs` takes a writing plan with one half (one writer) and resolves a trap's `seems_to_break` clauses and `facts`.

NEWS2 is scored in `gridcalc.py` from the published RCP 2017 thresholds. No scoring table is copied into any document, and NEWS2 scoring is not app code.

These tools were moved here on 2026-10-27 (night step 4f) from `.ai/logs/poc/night-2026-10-27/04*-case1-tools/`. Those folders were never committed: on the user's review (2026-10-27) they moved out of the repository to a backup directory on devbox (`.ai/logs/poc/night-2026-10-27/user-review.md` names it), as the record of how case 1 was first written. They are no longer maintained.
