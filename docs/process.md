# How this repository was built

This note describes how the work was done. It replaces the working logs, which are not published. Those logs are several hundred files of plans, build records, test records and briefs, partly in Polish. The facts below are taken from them and from the development rules. The public repository starts from a fresh history, so the commit hashes in these documents identify the author's working repository.

## Who did what

One author owns the project and makes every product decision. AI agents wrote the code, the tests, the synthetic cases and these documents, and separate agents tested them. They were Claude Code sessions on hosted Claude models: larger models for design, review and synthesis, and smaller ones for mechanical steps. The author set the scope, made the product decisions, read the briefs and ran the steps that need root or a restart of a shared service. A hosted model may read the synthetic data because the data rule binds the app's runtime, not the development tools (decision 15, [decisions.md](decisions.md)). The rule keeps real data out of every tool, without exception.

## Plans by phase, in small steps

A general plan splits the demonstrator into six phases (0 to 5). Each phase has work packages, and each package closes with a check that someone else could run. For example, one package of the foundation phase closes when one call goes through the model contract and the same test passes on a second model id after a change to configuration only. A detailed plan for a phase is written when the phase starts. A side task gets its own plan in the same form. One example is a side plan of 2026-12-11 that named the chat model in one place and then switched to Qwen4. It had five phases (0 to 4) and fourteen numbered steps. Each build step was one commit, eight in all.

Ten rule files bind every change: data handling, security, conventions, coding practices, backend, persistence, testing, error handling, development operations and the frontend. They were adapted from an earlier project of the author's, and each records what it carried over and what it changed.

Work goes in small steps. A step changes one thing, passes the offline gates and becomes one commit, staged by explicit path. The first commit is from 2026-10-19 ("Phase 0.1: repo skeleton, dev harness and PoC work breakdown"). A step that needs a product decision the author has not made stops there and writes the question down, and the work moves to the next step.

## An implementer and an independent tester per step

Each step has two agents. The implementer builds the step and writes a build log. A separate tester checks the result without reading that log first. The tester runs the gates again, reads the diff against the plan, and tries to break the change. Only then does the tester compare notes with the build log and write a verdict.

On one night, 2026-12-12, the testers caught these defects after the implementers had reported their steps done:

- **A leak fix that failed inside the jail.** The implementer of a fix for a process leak in a test had not run the fixed test inside the network jail. The tester did, and it failed there: the jail forbids the namespace the fix had added. The fix was reworked and tested again.
- **Three reworded questions whose meaning had changed.** Screening questions were reworded in the project's own words, 22 questions on 2026-12-12 and then Q37, Q40, Q59 to Q71 and Q95 to Q101 on 2026-12-13. The tester of the first batch compared old and new item by item: three of 22 had narrowed or widened in scope, two of them not flagged by the implementer. They were put back to the old scope, and a unit test now fails when a question is reworded in one language and not in the other. The second batch had its own tester, and four of its items were reworded again after the test. No clinician has read either batch, and the names test finds none of the old lines.
- **A schema that still accepted a candidate "accepted" by the tool itself.** A new gate let the tool add candidate deviations only as proposals. The tester showed that the schema, the constructor, the loader and the graph store still accepted a tool candidate stored as accepted by a reviewer the tool had assigned. The schema now refuses it, and a guard test keeps the tool on the gate.
- **A claim of "fixed" for a setting with no observable effect.** A jail setting was credited with closing a finding. The tester removed it and saw no difference, because the unit already had the namespace it names. The claim was corrected to say the line names the namespace and changes nothing observable.
- **An export that read its allowlist from the working tree.** The script that builds the public copy took its allowlist from the working directory, not from the commit it exported, so an uncommitted line could add files. The tester showed it in a scratch clone; the script now reads both from the exported commit, with a test.

Longer sessions, often overnight, run from a queue. A supervising session starts the agents and keeps the status of each step in the queue. Builders work in parallel, each in its own git worktree, and each step gets a separate tester. Live model runs go one at a time. The session works within fixed limits: no network, no sudo, nothing pushed or published, and no deletion of model weights. At the end it writes a brief for the author with what was done, what was verified and which questions are open.

## One night of package 1.7 and verification

On the night of 2026-12-12 to 2026-12-13 the author handed the session over to a supervising session. Each step went to an implementing agent and an independent testing agent, as above, and the supervising session merged a step after its test. The typing of the procedures for package 1.7 was drafted by one agent from the procedures alone, without the cases or the answer key, and reviewed by a second agent with a fresh context that had not seen the cases or the key either. Two limits on that separation: the drafting agent had read the first sections of the design note, whose author knew the answer key of case 1 and which quote two statements of the key and type three clauses as examples; and the reviewing agent, after it had written its verdicts on all 125 clauses, read the drafter's log, which repeats that material, and changed its view on one clause afterwards. The second rework of the checks, made after their independent test, was merged on its own tests and had no second independent test. The first run of the checks on case 1 and the verification of the jail ran afterwards, one live run at a time. A person made the decisions that the steps rest on and handed the review of the typing to an agent. The fix for the grid smoke test was left undecided.

## Offline gates

There is no CI workflow in the repository. The gates run locally, before every commit:

- `ruff check` and `ruff format --check` at line length 100;
- `mypy` in strict mode;
- `pytest -m unit`. On 2026-12-11 it passed 4038 tests, with 1 skipped. On the merged branch at `cd6f954` (2026-12-12) it passed 4160, with 1 skipped, at `72e32ae` (2026-12-13) 4290, at `0b53559` (2026-12-13) 4863, at `869b5bc` (2026-12-13) 4864, and at `7e560fd` (2026-12-14) 4932, each with 1 skipped. The count grows with the tests and is checked again on the published commit;
- for the synthetic cases, `scripts/casebuild/run check_all`. It runs eight consistency checks on each of the four cases.

Unit tests are built not to touch the network. For every test marked `unit`, an autouse fixture makes a connection on any socket but a unix socket fail, and a name lookup of anything but an IP literal. It wraps Python calls only. Pre-commit runs `detect-secrets` and the basic hygiene hooks. Two local hooks refuse a `0.0.0.0` bind in app code and an import of a telemetry SDK. The rules forbid committing past `detect-secrets` with `--no-verify`. The public repository starts from a fresh history, so it has no earlier commits to audit for that.

## Live checks with run ids

Checks that need the GPU, the model router or the stores are kept apart from the gate. Each is a script that someone runs by hand, and each prints a result that can be quoted. The model-id change of 2026-12-11 shows the form. Its tester ran ten live checks in order. In short, they covered:

1. the router and the graph store;
2. a ping that prints the model and its configuration version;
3. the model smoke suite, in two parts;
4. the embedder check;
5. deleting the stored case 1, then its ingest and closing check;
6. the citation check;
7. the score sheet;
8. the egress run.

The record of each check gives the command, the outcome and the run id.

Run ids have the form `20261211T035029Z-2f478a`, which is a UTC time plus a short random suffix. A run record under `var/` holds ids, hashes and counts, never case text. Every number quoted in the documentation carries its run id, date, model, configuration version and denominator. Weak numbers are printed beside strong ones. For example, the score sheet of 2026-12-12 reported 0 of 14 planted deviations found, because the code that proposes deviations was not built then. After stage 1 of that code ran on 2026-12-13 it reported 6 of 14, with its caveats.

The live checks have found real problems. The first live canary run through ingest, on 2026-11-13, found case text in the graph database driver's debug log. That finding led to the log filter that every entry path now installs.

## Reviews

Agents that had built none of the code under review also reviewed the work, read-only. There were two security audits in mid-November 2026, and a review of security, function, documentation and progress on 2026-11-17. Each finding got a code. It was either fixed with a test, or listed as open with its state. The medium and low findings that remain are in [security.md](security.md#known-limitations). A model also reviewed each synthetic case for plain clinical errors. No clinician has reviewed them.

## Decisions

The author keeps a decision log outside the repository. A decision is logged there before the code relies on it. Decisions taken during a session are numbered in that session's log, with the options not chosen. Agents propose; the author decides. An open decision is never treated as settled. The clearest case is the orchestration library for the guided session, decision 16. It has been open since 2026-10-19. Research ranked the candidates, and an empirical probe is prepared but has not been run. Until the author decides, the flow stays plain Python and phase 2 waits. A digest of the load-bearing decisions is in [decisions.md](decisions.md).

Before a design choice, such as a model, a format or a schema, a research brief comes first. Two examples are the input schema for the cases, which followed research on what a hospital holds about a death, and the orchestration library above.

## What this process does not show

- An agent can report a fix as done when it is partial. In each of the five cases above the implementer had reported the step done, and only the separate tester showed what was missing. A defect that neither agent sees stays.
- The author wrote both the synthetic cases and their answer keys, through agents. Scores against those keys are an upper bound.
