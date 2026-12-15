# Recorded run of case 1, ingest 20261212T030921Z-5667c2

This directory holds the record of one ingest run of the synthetic case `case-01` and the model calls that the run made. It is evidence to read. No replay provider exists yet, so nothing in the repository can rebuild the case model from these files without a model.

## The run

- Run id: `20261212T030921Z-5667c2`, started 2026-12-12 03:09:21 UTC, ended 04:16:20 UTC.
- Model id in the record: `qwen4-35b-a3b`. Configuration version in the record starts with `9e3e19f0b8c1`.
- Counts in the record: 26 sources, 638 facts, 2838 spans (the citation check named `stored` counted 2838 spans, and the record lists no failure), 812 observations, 34 computed references. The record lists 108 calls to the model router: 51 chat calls and 57 tokenize calls.
- Exit status 0, the case model was stored, no failures are listed.

## The files

- `run.json` is the run record, copied byte for byte from the author's `var/ingest/case-01/`. It holds versions, model, sources, merge, counts and the provenance of each fact. It holds no fact text.
- `calllog-001.jsonl` to `calllog-004.jsonl` are the request and outcome lines of the 108 calls (51 chat, 57 tokenize), in the order of the call log of 2026-12-12, one JSON object per line. The call log was split on line boundaries into parts under 1 000 000 bytes each. Joined in the order of the part numbers, the parts are the log lines of the run.
- The request lines carry the request bodies, which contain the synthetic case text. The outcome lines carry the replies of the model. The request lines also carry the application's prompts. Those prompts are code and fall under Apache-2.0, inside a directory that is otherwise under CC BY 4.0.

## What the files are

- The case is synthetic. Identity values in it are `${name}` placeholders, not names.
- The model replies are model output. Whether copyright attaches to such text depends on the jurisdiction, and this has not been settled for this repository.
- The licence is CC BY 4.0, as for the rest of `testdata/`, see `LICENSE-DATA.md` at the root of the repository. The grant covers only the rights the author holds.
- A check of the files found no canary marker, no token or key shape, no e-mail address, no IP address, no home path and no host or user name. The only address is the model router socket `unix:/run/hugin/model/router.sock`.

## How to check it

- Count the lines of the four `calllog-*.jsonl` files: there are 216, 108 with the value `request` under `entry` and 108 with the value `outcome`.
- Collect the call ids that the record lists (every string value under a key that contains `call_id`, in `run.json`). There are 108 distinct ids (some appear more than once in the record). Each one appears in exactly one request line and one outcome line of the call log.
- No request of the call log of that day with a start time inside the run's time window is missing from the record.
- Compare the counts above with `run.json` (`merge.facts`, `citations.spans`, `citations.observations`, `citations.computed`).

The extract script is `scripts/lib/extract_recorded_run.py`; the public copy of the repository leaves it out. Two runs of it on the same input give identical bytes.
