"""The value echo measure, from the outside (``hugin/eval/echo.py``): the edges the user's
decision makes matter. The measure must not change ingest (B4, question 2: the user waits for
the numbers before deciding), its comparison must not call a changed number or unit the same,
its report and console must hold no case text whatever a model answers, and its counts must
add up.

No model is called; the provider is the real adapter on the fake server of
``tests/test_ingest_budget.py``.
"""

import io
import json
import logging

import pytest

from hugin.case import CaseInput, load_case
from hugin.core.config import REPO_ROOT, Settings
from hugin.eval import CaseKey, read_key
from hugin.eval import echo as echo_module
from hugin.eval.echo import EchoReport, asked_facts, compare, count, measure
from hugin.grid import GridResult, parse_case, render_grid
from hugin.grid.render import GridRendering
from hugin.ingest import prompts as ingest_prompts
from tests.test_eval_echo import measured, reference_of
from tests.test_ingest_budget import FakeModel, RecordingCallLog, make_provider

pytestmark = pytest.mark.unit

CASES = REPO_ROOT / "testdata" / "cases"
GRID_SOURCES = ("s05", "s06", "s07", "s15", "s17")
# The ingest prompt and its version as of IN11 (2026-11-15). A change of the ingest prompt is
# a product step of its own; this measure must never be the cause. IN11 kept the version and
# changed the hash (user D172, question 5 (a)): new correction reasons and words in the
# correction head, the document prompt byte for byte as before (IN9's hash: 93ab10d90473).
INGEST_PROMPT_VERSION = "ingest-prompt-v1"
INGEST_PROMPT_SHA256_START = "93c0335a085f"  # pragma: allowlist secret


@pytest.fixture(scope="module")
def case() -> CaseInput:
    return load_case(CASES / "case-01")


@pytest.fixture(scope="module")
def key() -> CaseKey:
    return read_key(CASES, "case-01")


@pytest.fixture(scope="module")
def renderings(case) -> dict[str, GridRendering]:
    sources = {s.source_id: s for s in case.sources}
    results: dict[str, GridResult] = {r.source_id: r for r in parse_case(case)}
    return {sid: render_grid(sources[sid], results[sid], case.timezone) for sid in results}


# --- The measure leaves ingest alone ------------------------------------------------------------


async def test_the_measure_leaves_the_ingest_prompt_and_its_version_as_they_were(
    case, key, renderings
):
    assert ingest_prompts.PROMPT_VERSION == INGEST_PROMPT_VERSION
    assert ingest_prompts.prompt_hash().startswith(INGEST_PROMPT_SHA256_START)
    report = await measured(case, key, renderings)
    assert ingest_prompts.PROMPT_VERSION == INGEST_PROMPT_VERSION
    assert ingest_prompts.prompt_hash().startswith(INGEST_PROMPT_SHA256_START)
    # The report names its own prompt, not ingest's.
    assert report.prompt_version == echo_module.ECHO_VERSION != INGEST_PROMPT_VERSION
    assert report.prompt_sha256 == echo_module.prompt_hash() != ingest_prompts.prompt_hash()


async def test_the_measure_asks_the_model_in_a_message_of_its_own(case, key, renderings):
    """Ingest's system prompt is not reused or extended: the echo has its own."""
    model = FakeModel(*[{"answers": []}] * len(GRID_SOURCES))
    provider = make_provider(model)
    try:
        await measure(case, key, provider, limit=1)
    finally:
        await provider.aclose()
    for body in model.chats:
        system = body["messages"][0]["content"]
        assert system.startswith(echo_module.ECHO_SYSTEM)  # the provider adds the schema
        assert system != ingest_prompts.SYSTEM_PROMPT


# --- The comparison does not hide a changed number or unit -------------------------------------


@pytest.mark.parametrize(
    ("copy", "printed"),
    [
        ("80/40 mmHg", "80/46 mmHg"),
        ("80/46 mg", "80/46 mmHg"),
        ("80/46 mmol", "80/46 mmHg"),
        ("0,15 g", "0,15 mg"),
        ("500 ml", "500 mg"),
        ("37,3 *F", "37,3 *C"),
        ("0.15 mg", "0,15 mg"),
        ("1000 ml", "1 000 ml"),
        ("100 ml", "1000 ml"),
        ("80/46mmHg", "80/46 mmHg"),
        ("80 /46 mmHg", "80/46 mmHg"),
        ("-2", "\u22122"),
        ("\uff18\uff10/46 mmHg", "80/46 mmHg"),
        ("11:05", "11:50"),
        ("e1 6:30", "6:30"),
    ],
)
def test_a_changed_number_or_unit_is_never_equal_after_normalisation(copy, printed):
    outcome, kind = compare(copy, printed)
    assert outcome == "different", (copy, printed)
    assert kind is not None


def digit_mutations(words: str):
    """Each digit of ``words`` raised by one (9 to 0), one at a time."""
    for at, char in enumerate(words):
        if char.isdigit() and char.isascii():
            yield words[:at] + str((int(char) + 1) % 10) + words[at + 1 :]


def test_no_single_changed_digit_of_a_printed_cell_of_case_1_passes_as_the_same(renderings):
    mutations = 0
    for rendering in renderings.values():
        for printed in rendering.table.printed.values():
            for changed in digit_mutations(printed):
                outcome, _ = compare(changed, printed)
                assert outcome == "different", (printed, changed)
                mutations += 1
    assert mutations > 500


def test_the_printed_words_of_case_1_equal_themselves_and_normalise_only_in_case_and_space(
    renderings,
):
    for rendering in renderings.values():
        for printed in rendering.table.printed.values():
            assert compare(printed, printed) == ("equal", None)
            padded = f"  {printed.replace(' ', '   ')}\n"
            assert compare(padded, printed)[0] in ("equal", "normalised")


# --- The counts add up --------------------------------------------------------------------------


async def test_the_counts_obey_their_own_definitions_and_the_totals_add_up(case, key, renderings):
    report = await measured(case, key, renderings)
    for counts in (*(s.counts for s in report.sources), report.totals):
        assert counts.asked == counts.given + counts.missing
        assert counts.given == counts.equal + counts.normalised + counts.different
        assert sum(counts.differences.values()) == counts.different
        assert sum(counts.on_target.values()) + sum(counts.off_target.values()) == counts.asked
        assert counts.references == (
            counts.asked + sum(counts.other_lines.values()) + sum(counts.unresolved.values())
        )
        assert counts.facts_answered <= counts.facts_asked
    for name in ("references", "asked", "given", "equal", "normalised", "different", "missing"):
        assert getattr(report.totals, name) == sum(getattr(s.counts, name) for s in report.sources)
    # The totals are what the rows say, counted afresh.
    again = count(
        report.references,
        facts_asked=report.totals.facts_asked,
        answered=report.totals.facts_answered,
        ignored=report.totals.answers_ignored,
    )
    assert again == report.totals
    # A row's call is one of its source's calls.
    calls = {s.source_id: set(s.call_ids) for s in report.sources}
    assert all(row.call_id in calls[row.source_id] for row in report.references)


async def test_a_fact_the_model_leaves_out_is_asked_but_not_answered(case, key, renderings):
    model = FakeModel(*[{"answers": []}] * len(GRID_SOURCES))
    provider = make_provider(model)
    try:
        report = await measure(case, key, provider, limit=3)
    finally:
        await provider.aclose()
    totals = report.totals
    assert totals.facts_asked == sum(len(asked_facts(key, s, 3)) for s in GRID_SOURCES)
    assert (totals.facts_answered, totals.references, totals.asked) == (0, 0, 0)


async def test_a_wrong_cell_with_a_right_looking_value_is_counted_equal_and_off_target(
    case, key, renderings
):
    """What an echo rule would have to catch: the id names another cell, the value is that
    cell's own printed words. The echo says ``equal``; only ``off_target`` shows the miss."""
    s05 = renderings["s05"].table
    fact = asked_facts(key, "s05", 1)[0]
    targets = {(c.char_start, c.char_end) for c in fact.citations if c.source_id == "s05"}
    other = next(
        oid for oid, span in s05.cells.items() if (span.char_start, span.char_end) not in targets
    )
    answer = {
        "answers": [
            {"number": 1, "refs": [{**reference_of(s05, other), "value": s05.printed[other]}]}
        ]
    }
    model = FakeModel(answer, *[{"answers": []}] * (len(GRID_SOURCES) - 1))
    provider = make_provider(model)
    try:
        report = await measure(case, key, provider, limit=1)
    finally:
        await provider.aclose()
    counts = report.sources[0].counts
    assert (counts.equal, counts.on_target, counts.off_target) == (1, {}, {"equal": 1})


# --- No case text, whatever the model says ------------------------------------------------------

SENTINELS = (
    "SENTINEL-LINE-7f3a",
    "SENTINEL-LABEL-7f3a",
    "SENTINEL-VALUE-7f3a",
    "SENTINEL-EXTRA-7f3a",
)


def case_text(case: CaseInput, key: CaseKey, renderings: dict[str, GridRendering]) -> list[str]:
    """Strings that stand in the case and must never reach the report or the console."""
    texts = [f.statement_pl for f in key.facts]
    for source in case.sources:
        texts += [
            line.strip() for line in (source.content or "").splitlines() if len(line.strip()) > 12
        ]
    for rendering in renderings.values():
        texts += [w for w in rendering.table.printed.values() if len(w) > 6]
        texts += [
            label
            for line in rendering.table.lines.values()
            for label in line.slots
            if len(label) > 6
        ]
    return sorted(set(texts))


async def test_a_hostile_model_puts_no_case_text_into_the_report_the_console_or_the_log(
    case, key, renderings, tmp_path, caplog
):
    """References whose line, label and value are case text or sentinels; answers that fail
    the schema with case text in a field of their own; text that is not JSON at all."""
    s05 = renderings["s05"].table
    real_line = next(
        line.strip()
        for line in (
            next(s for s in case.sources if s.source_id == "s05").content or ""
        ).splitlines()
        if len(line.strip()) > 30
    )
    a_cell = next(iter(s05.cells))
    known = reference_of(s05, a_cell)
    statement = key.facts[0].statement_pl
    hostile_refs = {
        "answers": [
            {
                "number": 1,
                "refs": [
                    {"line": real_line, "label": real_line, "entry": None, "value": real_line},
                    {
                        "line": SENTINELS[0],
                        "label": SENTINELS[1],
                        "entry": None,
                        "value": SENTINELS[2],
                    },
                    {**known, "label": statement, "value": statement},  # a label that names nothing
                    {**known, "value": statement * 2},  # a long copy: longer than the cell
                    {**known, "value": SENTINELS[2] + real_line},
                ],
            }
        ]
    }
    invalid = {"answers": [{"number": 1, "refs": [], "note": statement, "x": SENTINELS[3]}]}
    not_json = f"Oto odpowiedź: {statement} {real_line} {SENTINELS[3]}"
    # s05 answers; s06 fails the schema three times; s07 is not JSON three times; two are empty.
    model = FakeModel(
        hostile_refs,
        invalid, invalid, invalid,
        not_json, not_json, not_json,
        {"answers": []},
        {"answers": []},
    )  # fmt: skip
    calllog = RecordingCallLog()
    provider = make_provider(model, calllog=calllog)
    settings = Settings(
        _env_file=None, calllog_dir=tmp_path / "calllog", echo_runs_dir=tmp_path / "echo"
    )
    monkey = pytest.MonkeyPatch()
    monkey.setattr(echo_module, "open_provider", lambda *_: provider)
    out = io.StringIO()
    caplog.set_level(logging.DEBUG)
    try:
        status = await echo_module.run(settings, "case-01", 2, None, out)
    finally:
        monkey.undo()
    assert status == 1  # two sources failed
    (path,) = (tmp_path / "echo" / "case-01").iterdir()
    report = EchoReport.model_validate_json(path.read_bytes())
    assert [s.failure is not None for s in report.sources] == [False, True, True, False, False]
    shown = "\n".join([out.getvalue(), path.read_text(encoding="utf-8"), caplog.text])
    leaked = [t for t in (*case_text(case, key, renderings), *SENTINELS, real_line) if t in shown]
    assert leaked == []
    # What the model's answers made of the hostile references, by code only.
    counts = report.sources[0].counts
    assert counts.unresolved.get("unknown_line", 0) == 2  # the line of text, the sentinel
    assert counts.unresolved.get("unknown_label", 0) == 1
    assert counts.asked == 2
    assert json.loads(path.read_text(encoding="utf-8"))["format"] == "echo-report-v1"
    # The model's words are in the call log, which is where they belong.
    assert SENTINELS[3] in repr(calllog.entries)


def test_the_console_names_a_failed_source_by_code_and_call_ids_only():
    failed = echo_module.SourceEcho(
        source_id="s05",
        facts=("f.001",),
        call_ids=("c1", "c2"),
        failure="invalid_output",
        counts=echo_module.EchoCounts(facts_asked=1),
    )
    assert echo_module.source_line(failed) == (
        "s05       FAILED invalid_output (calls c1, c2), facts 1"
    )
