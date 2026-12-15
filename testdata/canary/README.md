# Canary fixture (package 0.8)

`document.txt` is a short hospital document invented for this repo: no real patient, no real hospital, no source to license.

Each `${name}` in it is a placeholder. The canary test (`app/backend/tests/test_canary.py`) replaces every placeholder with a marker made for that run, `HM-CANARY-<uuid4>`, sends the document to the model through the provider contract and then looks for the markers everywhere but the call log. Markers are never reused, so a marker left by an earlier run cannot be found by a later one. A new placeholder in the template gets its own marker with no code change.

## The canary case (ingest-v1 step 9, decision D5)

`case-canary/` is a case in the layout the loader reads (`manifest.yaml`, `sources/`), invented from start to end and kept small, so that its ingest costs few model calls (two document calls and the merge call): one prose source, `p1` (a doctor's progress notes, `native_text`), and one grid source, `g1` (an observation chart, `grid_wide_v1`). It has no answer key: it is not scored.

What it is for: the egress test of ingest. `test_canary.py` runs the command `ingest` on it, in the network jail, on the live model, into the real case store; then it checks that no marker is anywhere the run wrote except the call log and the store's data (`var/neo4j/data`), scanning also the run records (`var/ingest/`) and the store's logs (`var/neo4j/logs`). As a positive control, it reads the case back from the store and finds every marker in its quotes, and finds every marker in the call log; then it deletes the case. A unit twin runs the same on a fake model and an in-memory store.

How the placeholders are filled: every identity value (the patient's name, PESEL and record number, the doctor, the nurse, the relative) is a `${name}` placeholder, listed under `canary_placeholders` in the manifest. The loader reads the case with its placeholders, and the `content_sha256` of each source is the hash of that text. The test then calls `hugin.case.canary.substitute_markers`, which replaces each placeholder with a fresh `HM-CANARY-<uuid4>` marker and recomputes the hashes in memory; the files on disk keep their placeholders. Every placeholder stands in both sources, and at least once in a cell of the grid: the grid parser, not the model, makes the observations, so every marker reaches the store whatever the model chooses to cite.

After editing a source, rewrite its hash with `scripts/casebuild/run fill_hashes testdata/canary/case-canary` (and check with `--check`); the unit tests in `test_canary.py` load the case and check its placeholders.
