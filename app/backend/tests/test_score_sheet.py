"""Score sheet v1 (plan 1.8): the scoring (``hugin.eval.score``) on small fixtures whose
counts can be checked by eye, the same scoring on case 1's real key, and the command
``python -m hugin score-sheet`` end to end on a case ingested through the fake model.

No model is called and no store is opened: the ingest of the command tests runs on the fake
model server of ``tests/test_ingest_budget.py`` into the in-memory store of
``tests/test_ingest_run.py``.
"""

import json
import os
import stat
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml

from hugin import __main__ as cli
from hugin.calllog import JsonlCallLog
from hugin.case import (
    ByTool,
    CandidateDeviation,
    CaseModel,
    Fact,
    SourceStamp,
    TextSpan,
    load_case,
    source_stamps,
)
from hugin.case.text import sha256_text
from hugin.core.config import REPO_ROOT, Settings
from hugin.core.startup import startup
from hugin.eval import read_key
from hugin.eval.key import CaseKey
from hugin.eval.score import (
    FactScore,
    neutral_clauses,
    score_deviations,
    score_facts,
    shared_sources,
)
from hugin.eval.score_sheet import (
    MANIFEST_NAME,
    RESULTS_NAME,
    SUMMARY_NAME,
    code_version,
    fmt_rate,
    problems_of,
    split_refusal,
)
from hugin.graph import GraphConfigError
from hugin.provider.openai_compat import OpenAICompatProvider
from hugin.retrieval.metrics import Span
from tests.test_ingest_budget import FakeModel, make_provider
from tests.test_ingest_run import (
    CASE_ID,
    GRID,
    GRID_ANSWER,
    MERGE_ANSWER,
    PROSE,
    PROSE_ANSWER,
    MemoryStore,
    write_case,
)

pytestmark = pytest.mark.unit

# --- A source, a key and facts small enough to check by eye ------------------------------------

TEXT = (
    "Godz. 14:00 temp. 38,2 st. C, tętno 112/min.\n"
    "Podano paracetamol 1 g o 14:20.\n"
    "NZK o 6:10, resuscytacja.\n"
    "Pacjent 76-letni.\n"
)
TEXTS = {"s1": TEXT}


def where(quote: str) -> tuple[int, int]:
    start = TEXT.index(quote)
    assert TEXT.count(quote) == 1, quote
    return start, start + len(quote)


def cite(quote: str) -> dict[str, Any]:
    start, end = where(quote)
    return {"source_id": "s1", "char_start": start, "char_end": end}


def key_fact(fid: str, kind: str, statement: str, quote: str, **extra: Any) -> dict[str, Any]:
    return {"id": fid, "kind": kind, "statement_pl": statement, "citations": [cite(quote)], **extra}


# Three expected facts and one neutral one (scoring: acceptable_extra).
K_TEMP = key_fact("f.001", "observation", "O 14:00 temperatura 38,2 *C.", "temp. 38,2 st. C")
K_DOSE = key_fact(
    "f.002", "administration", "Paracetamol 1 g o 14:20.", "Podano paracetamol 1 g o 14:20"
)
K_ARREST = key_fact("f.003", "resuscitation", "NZK o 6:10.", "NZK o 6:10")
K_PULSE = key_fact(
    "f.004", "observation", "Tętno 112/min.", "tętno 112/min", scoring="acceptable_extra"
)
KEY_FACTS = [K_TEMP, K_DOSE, K_ARREST, K_PULSE]


def make_key(
    facts: Sequence[dict[str, Any]] = KEY_FACTS,
    deviations: Sequence[dict[str, Any]] = (),
    extra: Sequence[str] = (),
    defects: Sequence[dict[str, Any]] = (),
) -> CaseKey:
    return CaseKey.model_validate(
        {
            "case_id": "case-x1",
            "key_format": 2,
            "author": "tests/test_score_sheet.py",
            "facts": list(facts),
            "deviations": list(deviations),
            "acceptable_extra": [{"clause_id": clause} for clause in extra],
            "defects": list(defects),
            "sha256": "0" * 64,
        }
    )


def span(quote: str) -> TextSpan:
    start, end = where(quote)
    return TextSpan(source_id="s1", char_start=start, char_end=end, quote=quote)


def fact(fid: str, kind: str, statement: str, *quotes: str, **extra: Any) -> Fact:
    return Fact(
        fact_id=fid,
        kind=kind,
        statement=statement,
        citations=tuple(span(quote) for quote in quotes),
        produced_by=ByTool(component="ingest-v1"),
        **extra,
    )


# What a perfect run extracts: one fact per expected key fact, its quote inside the key's span.
F_TEMP = fact("f.s1.001", "observation", "Temperatura 38,2 °C o 14:00.", "38,2 st. C")
F_DOSE = fact(
    "f.s1.002", "administration", "Podano paracetamol 1 g o 14:20.", "Podano paracetamol 1 g"
)
F_ARREST = fact("f.s1.003", "resuscitation", "Zatrzymanie krążenia o 6:10.", "NZK o 6:10")
PERFECT = [F_TEMP, F_DOSE, F_ARREST]


def score(facts: Sequence[Fact], key: CaseKey | None = None) -> FactScore:
    return score_facts((key or make_key()).facts, facts, TEXTS)


def counts(result: FactScore) -> dict[str, Any]:
    expected = result.expected
    return {
        "found": sum(k.found for k in expected),
        "with_values": sum(k.found_with_values for k in expected),
        "same_place": sum(k.same_place for k in expected),
        "total": len(expected),
        "matched": [f.fact_id for f in result.facts if f.outcome == "matched"],
        "neutral": [f.fact_id for f in result.facts if f.outcome == "neutral"],
        "unmatched": [f.fact_id for f in result.facts if f.outcome == "unmatched"],
        "missed": [k.key_id for k in expected if not k.found],
    }


# --- Facts: the hand-checkable cases -----------------------------------------------------------


def test_a_perfect_extraction_finds_every_key_fact():
    result = score(PERFECT)
    assert counts(result) == {
        "found": 3,
        "with_values": 3,
        "same_place": 3,
        "total": 3,  # f.004 is neutral: outside the total
        "matched": ["f.s1.001", "f.s1.002", "f.s1.003"],
        "neutral": [],
        "unmatched": [],
        "missed": [],
    }
    assert [f.values for f in result.facts] == ["agree", "agree", "agree"]
    assert [f.matches for f in result.facts] == [("f.001",), ("f.002",), ("f.003",)]
    assert problems_of(result, len(PERFECT)) == []


def test_a_missed_fact_is_missed_and_nothing_else_moves():
    result = score([F_TEMP, F_DOSE])
    assert counts(result)["found"] == 2
    assert counts(result)["missed"] == ["f.003"]
    assert counts(result)["unmatched"] == []


def test_a_spurious_fact_is_unmatched_and_finds_nothing():
    # "Godz. 14:00" ends before "temp. 38,2 st. C" starts: no place shared with any key fact.
    spurious = fact("f.s1.004", "observation", "Pomiar o 14:00.", "Godz. 14:00")
    result = score([*PERFECT, spurious])
    assert counts(result)["found"] == 3
    assert counts(result)["unmatched"] == ["f.s1.004"]
    assert result.facts[-1].values is None  # nothing to compare an unmatched fact with


def test_a_fact_with_a_wrong_value_is_found_but_not_with_agreeing_values():
    # The right kind at the right place, but 38,9 stands neither in the key's statement nor
    # in the text the key cites ("temp. 38,2 st. C").
    wrong = fact("f.s1.001", "observation", "Temperatura 38,9 °C o 14:00.", "38,2 st. C")
    result = score([wrong, F_DOSE, F_ARREST])
    assert counts(result)["found"] == 3
    assert counts(result)["with_values"] == 2
    temp = result.facts[0]
    assert (temp.values, temp.numbers, temp.numbers_missing) == ("differ", 2, 1)
    assert result.key_facts[0].matched_by == ("f.s1.001",)
    assert result.key_facts[0].agreeing == ()


def test_a_fact_with_a_wrong_citation_misses_its_key_fact_and_is_unmatched():
    # The dose fact cites the arrest's line: no place shared with f.002; at f.003's place it
    # has another kind, so it matches nothing.
    misplaced = fact("f.s1.002", "administration", "Podano paracetamol 1 g o 14:20.", "NZK o 6:10")
    result = score([F_TEMP, misplaced, F_ARREST])
    assert counts(result)["found"] == 2
    assert counts(result)["missed"] == ["f.002"]
    assert counts(result)["unmatched"] == ["f.s1.002"]
    assert result.facts[1].other_kind == ("f.003",)
    assert result.key_facts[2].matched_by == ("f.s1.003",)
    assert result.key_facts[2].other_kind == ("f.s1.002",)


def test_a_fact_of_another_kind_at_the_right_place_is_a_miss_found_on_place_alone():
    wrong_kind = fact(
        "f.s1.002", "order", "Zlecono paracetamol 1 g o 14:20.", "Podano paracetamol 1 g"
    )
    result = score([F_TEMP, wrong_kind, F_ARREST])
    assert counts(result)["found"] == 2
    assert counts(result)["same_place"] == 3
    assert result.key_facts[1].other_kind == ("f.s1.002",)


def test_the_empty_result_finds_nothing_and_is_no_score():
    result = score([])
    assert counts(result) == {
        "found": 0,
        "with_values": 0,
        "same_place": 0,
        "total": 3,
        "matched": [],
        "neutral": [],
        "unmatched": [],
        "missed": ["f.001", "f.002", "f.003"],
    }
    assert problems_of(result, 0) == ["no_facts"]
    assert fmt_rate({"hits": 0, "total": 3}) == "0/3"


def test_a_fact_that_matches_only_a_neutral_key_fact_is_neutral_not_unmatched():
    pulse = fact("f.s1.004", "observation", "Tętno 112/min.", "tętno 112/min")
    result = score([*PERFECT, pulse])
    assert counts(result)["neutral"] == ["f.s1.004"]
    assert counts(result)["unmatched"] == []
    assert counts(result)["total"] == 3
    assert result.key_facts[3].neutral
    assert result.key_facts[3].found


def test_one_fact_may_find_several_key_facts():
    # One quote over the temperature and the pulse: both key facts are at its place.
    both = fact(
        "f.s1.001",
        "observation",
        "Temperatura 38,2 °C, tętno 112/min.",
        "temp. 38,2 st. C, tętno 112/min",
    )
    result = score([both])
    assert result.facts[0].matches == ("f.001", "f.004")
    assert result.facts[0].outcome == "matched"  # f.001 is expected
    assert result.facts[0].values == "agree"  # 112 stands in f.004's evidence


def test_a_patient_attribute_matches_only_the_key_fact_of_its_attribute():
    age = key_fact(
        "f.010", "patient_attribute", "Pacjent w wieku 76 lat.", "76-letni", attribute="age"
    )
    sex = key_fact(
        "f.011", "patient_attribute", "Pacjent jest mężczyzną.", "Pacjent 76-letni", attribute="sex"
    )
    found = fact("f.s1.001", "patient_attribute", "Pacjent ma 76 lat.", "76-letni", attribute="age")
    result = score([found], make_key([age, sex]))
    assert result.facts[0].matches == ("f.010",)
    assert result.facts[0].other_kind == ("f.011",)
    assert [k.found for k in result.key_facts] == [True, False]


@pytest.mark.parametrize(
    ("other", "shared"),
    [
        ((0, 10), True),  # the same span
        ((2, 6), True),  # inside
        ((5, 15), True),  # half of the shorter (both 10): 5 of 10
        ((6, 16), False),  # 4 of 10: under half
        ((10, 20), False),  # touching
    ],
)
def test_a_place_is_shared_from_half_of_the_shorter_span(other, shared):
    a = (Span("s1", 0, 10),)
    assert bool(shared_sources(a, (Span("s1", *other),))) is shared
    assert shared_sources(a, (Span("s2", 0, 10),)) == ()  # another source


# --- Deviations ----------------------------------------------------------------------------------

DEV = {
    "id": "dev.01",
    "category": "care_process",
    "statement_pl": "Po gorączce 38,2 *C o 14:00 nie powiadomiono lekarza.",
    "clause_id": "ST-PR-01.5.2",
    "also_acceptable": ["ST-PR-01.5.5"],
    "citations": [cite("temp. 38,2 st. C")],
}


def candidate(did: str, clause: str, fact_id: str) -> CandidateDeviation:
    return CandidateDeviation(
        deviation_id=did,
        clause_id=clause,
        fact_ids=(fact_id,),
        statement="Kandydat na odstępstwo.",
        produced_by=ByTool(component="ingest-v1"),
    )


def test_candidates_are_hit_lenient_neutral_or_invented():
    # 01.5.5 is both acceptable_extra and also_acceptable: P53 (b) takes it out of
    # acceptable_extra, so only the deviation's evidence can make it count.
    key = make_key(
        deviations=[DEV],
        extra=["ST-PR-01.5.5", "ST-PR-03.2.2"],
        defects=[{"id": "dft.01", "clause_ref": "ST-PR-06.3.3"}, {"id": "dft.02"}],
    )
    assert neutral_clauses(key) == {"ST-PR-03.2.2", "ST-PR-06.3.3"}
    model = CaseModel(
        schema_version=1,
        case_id="case-x1",
        sources=(SourceStamp(source_id="s1", content_sha256="0" * 64, text_normalisation="t"),),
        facts=tuple(PERFECT),
        deviations=(
            candidate("c.01", "ST-PR-01.5.2", "f.s1.001"),  # its clause, its evidence
            candidate("c.02", "ST-PR-01.5.5", "f.s1.001"),  # also_acceptable, its evidence
            candidate("c.03", "ST-PR-03.2.2", "f.s1.002"),  # acceptable_extra
            candidate("c.04", "ST-PR-01.5.5", "f.s1.003"),  # also_acceptable, other evidence
            candidate("c.05", "ST-PR-01.5.2", "f.s1.003"),  # its clause, other evidence
            candidate("c.06", "ST-PR-06.3.3", "f.s1.002"),  # a defect's clause_ref
        ),
    )
    result = score_deviations(key, model)
    assert [(c.deviation_id, c.outcome) for c in result.candidates] == [
        ("c.01", "hit"),
        ("c.02", "lenient"),
        ("c.03", "neutral"),
        ("c.04", "invented"),
        ("c.05", "invented"),
        ("c.06", "neutral"),
    ]
    (planted,) = result.key_deviations
    assert planted.hit_by == ("c.01",)
    assert planted.lenient_by == ("c.01", "c.02")


def test_no_candidate_finds_no_deviation_and_invents_none():
    model = CaseModel(
        schema_version=1,
        case_id="case-x1",
        sources=(SourceStamp(source_id="s1", content_sha256="0" * 64, text_normalisation="t"),),
        facts=tuple(PERFECT),
    )
    result = score_deviations(make_key(deviations=[DEV]), model)
    assert [(d.found, d.found_lenient) for d in result.key_deviations] == [(False, False)]
    assert result.candidates == ()


# --- Case 1's real key ---------------------------------------------------------------------------


def test_case_1_scored_against_its_own_key_finds_every_expected_fact():
    """A case model made of the key's own facts (its kinds, sub-kinds, statements, spans):
    every expected fact is found once, the two neutral ones are neutral, nothing else."""
    cases = REPO_ROOT / "testdata" / "cases"
    case = load_case(cases / "case-01")
    key = read_key(cases, "case-01")
    texts = {s.source_id: case.content_of(s.source_id) for s in case.sources}
    facts = [
        Fact(
            fact_id=f"f.k.{n:03d}",
            kind=k.kind,
            statement=k.statement_pl,
            attribute=k.attribute,
            diagnosis_role=k.diagnosis_role,
            citations=tuple(
                TextSpan(
                    source_id=c.source_id,
                    char_start=c.char_start,
                    char_end=c.char_end,
                    quote=texts[c.source_id][c.char_start : c.char_end],
                )
                for c in k.citations
            ),
            produced_by=ByTool(component="ingest-v1"),
        )
        for n, k in enumerate(key.facts, start=1)
    ]
    result = score_facts(key.facts, facts, texts)
    raw = yaml.safe_load((cases / "case-01" / "key" / "key.yaml").read_text(encoding="utf-8"))
    neutral = [f["id"] for f in raw["facts"] if f.get("scoring") == "acceptable_extra"]
    assert neutral == ["f.059", "f.060"]
    assert counts(result)["found"] == counts(result)["total"] == len(raw["facts"]) - 2
    assert counts(result)["with_values"] == counts(result)["total"]
    assert counts(result)["unmatched"] == []
    assert len(counts(result)["neutral"]) == 2
    # f.001 (age) and f.002 (sex) cite the same spans: each is found by its own fact only.
    assert all(len(f.matches) == 1 for f in result.facts)


# --- The command, end to end on a case ingested through the fake model -------------------------


def p1(quote: str) -> dict[str, Any]:
    return {
        "source_id": "p1",
        "char_start": PROSE.index(quote),
        "char_end": PROSE.index(quote) + len(quote),
    }


def g1(quote: str) -> dict[str, Any]:
    return {
        "source_id": "g1",
        "char_start": GRID.index(quote),
        "char_end": GRID.index(quote) + len(quote),
    }


# The key of case-u1 (tests/test_ingest_run.py): the four facts its fake answers give.
U1_FACTS = [
    {
        "id": "f.001",
        "kind": "observation",
        "statement_pl": "Kłujący ból brzucha o 22:20.",
        "citations": [p1("kłujący ból brzucha")],
    },
    {
        "id": "f.002",
        "kind": "order",
        "statement_pl": "Zlecono morfinę 5 mg s.c.",
        "citations": [p1("Zlecono morfinę 5 mg s.c.")],
    },
    {
        "id": "f.003",
        "kind": "observation",
        "statement_pl": "Lekarz dyżurny poinformowany o 0:15.",
        "citations": [g1("lekarz dyżurny poinformowany")],
    },
    {
        "id": "f.004",
        "kind": "observation",
        "statement_pl": "Temperatura 38,9 *C o 0:15.",
        "citations": [g1("38,9")],
    },
]
U1_TEXT = ["kłujący ból brzucha", "morfinę 5 mg", "lekarz dyżurny poinformowany", "Wpis lekarski"]


def write_u1_key(case_dir: Path) -> None:
    key = {
        "case_id": CASE_ID,
        "key_format": 2,
        "author": "tests/test_score_sheet.py",
        "facts": U1_FACTS,
        "deviations": [],
    }
    (case_dir / "key").mkdir()
    (case_dir / "key" / "key.yaml").write_text(
        yaml.safe_dump(key, allow_unicode=True), encoding="utf-8"
    )


class Env:
    """The command's world: settings in the test's directory, the fake model, a memory store
    whose openings are counted."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.tmp = tmp_path
        self.settings = Settings(
            _env_file=None,
            egress_allow=("127.0.0.1:8081",),
            calllog_dir=tmp_path / "calllog",
            ingest_runs_dir=tmp_path / "ingest",
            cases_dir=tmp_path / "cases",
            score_runs_dir=tmp_path / "score",
        )
        self.store = MemoryStore()
        self.opened = 0
        self.monkeypatch = monkeypatch
        monkeypatch.setattr(cli, "startup", lambda: startup(self.settings))
        env = self

        class Opened:
            def __enter__(self) -> MemoryStore:
                env.opened += 1
                return env.store

            def __exit__(self, *exc: object) -> None:
                return None

        monkeypatch.setattr(cli, "open_case_store", Opened)

    def ingest(self, *answers: Any) -> Path:
        model = FakeModel(*answers)

        def open_fake(settings: Settings, model_id: str | None = None) -> OpenAICompatProvider:
            return make_provider(model, calllog=JsonlCallLog(settings.calllog_dir))

        self.monkeypatch.setattr(cli, "open_provider", open_fake)
        case_dir = self.tmp / "cases" / CASE_ID
        assert cli.main(["ingest", str(case_dir)]) == 0
        return case_dir

    def runs(self) -> list[Path]:
        root = self.settings.score_runs_dir
        return sorted(root.iterdir()) if root.exists() else []


@pytest.fixture
def env(monkeypatch, egress_hook, tmp_path) -> Env:
    for name in list(os.environ):
        if name.startswith("HUGIN_"):
            monkeypatch.delenv(name)
    case_dir = write_case(tmp_path / "cases")
    write_u1_key(case_dir)
    return Env(tmp_path, monkeypatch)


def run_files(directory: Path) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    rows = [json.loads(line) for line in (directory / RESULTS_NAME).read_text().splitlines()]
    summary = json.loads((directory / SUMMARY_NAME).read_text())
    manifest = json.loads((directory / MANIFEST_NAME).read_text())
    return rows, summary, manifest


def test_the_command_scores_an_ingested_case_and_writes_its_files(env, capsys):
    env.ingest(PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER)
    capsys.readouterr()
    assert cli.main(["score-sheet", CASE_ID]) == 0
    out = capsys.readouterr().out
    (directory,) = env.runs()
    rows, summary, manifest = run_files(directory)

    facts = summary["facts"]
    assert facts["found"] == {"hits": 4, "total": 4}
    assert facts["found_with_values"] == {"hits": 4, "total": 4}
    assert (facts["extracted"], facts["matched"], facts["unmatched"]) == (4, 4, 0)
    assert summary["problems"] == []
    assert summary["split"] is None
    assert [d["source_id"] for d in summary["time"]["documents"]] == ["p1", "g1"]
    assert all(d["tokens_per_second"] is not None for d in summary["time"]["documents"])
    assert summary["deviations"]["planted"] == summary["deviations"]["candidates"] == 0
    assert [r["item"] for r in rows] == ["key_fact"] * 4 + ["fact"] * 4
    ingest_run = manifest["ingest_run"]
    assert manifest["status"] == "scored"
    assert ingest_run["record"].endswith(f"{ingest_run['run_id']}.json")
    assert manifest["case_model"] == {"facts": 4, "observations": 6, "candidates": 0}

    assert f"# Score sheet: {CASE_ID}, run {directory.name}" in out
    assert "| key facts found (kind and place) | 4/4 |" in out
    assert "no candidate deviation" in out
    assert out.rstrip().endswith(f"files     {directory}")

    # Owner only, and ids and counts only: no source text, no statement.
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    written = ""
    for path in directory.iterdir():
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        written += path.read_text(encoding="utf-8")
    for text in [
        *U1_TEXT,
        *(f["statement_pl"] for f in U1_FACTS),
        *PROSE_ANSWER["facts"][0]["statement"].split(".")[:1],
    ]:
        assert text not in written
        assert text not in out


def test_an_empty_extraction_is_written_and_exits_1_as_no_score(env, capsys):
    env.ingest({"facts": []}, {"facts": []})
    capsys.readouterr()
    assert cli.main(["score-sheet", CASE_ID]) == 1
    captured = capsys.readouterr()
    (directory,) = env.runs()
    _, summary, manifest = run_files(directory)
    assert summary["problems"] == ["no_facts"]
    assert summary["facts"]["found"] == {"hits": 0, "total": 4}
    assert summary["facts"]["extracted"] == 0
    assert manifest["status"] == "not_a_score"
    assert "**NOT A SCORE**" in captured.out
    assert "| key facts found (kind and place) | 0/4 |" in captured.out
    assert "an empty extraction scores 0, never a pass" in captured.err


def test_a_holdout_case_is_refused_without_the_flag_before_anything_is_read(env, capsys):
    assert cli.main(["score-sheet", "case-02"]) == 2
    assert "refused: case-02 is in the holdout (D152)" in capsys.readouterr().err
    assert env.opened == 0
    assert env.runs() == []


def test_the_holdout_flag_is_refused_on_a_case_outside_the_holdout(env, capsys):
    assert cli.main(["score-sheet", CASE_ID, "--split", "holdout"]) == 2
    assert f"refused: {CASE_ID} is not in the holdout" in capsys.readouterr().err
    assert env.opened == 0


def test_split_refusals_follow_d152():
    assert split_refusal("case-01", None) is None
    assert split_refusal("case-01", "holdout") is not None
    for case_id in ("case-02", "case-03", "case-06"):
        assert split_refusal(case_id, None) is not None
        assert split_refusal(case_id, "holdout") is None


def test_a_case_never_ingested_has_no_record_and_exits_1(env, capsys):
    assert cli.main(["score-sheet", CASE_ID]) == 1
    assert f"no record of a run that stored case {CASE_ID}" in capsys.readouterr().err
    assert env.runs() == []


def test_a_stored_case_another_run_stored_is_refused(env, capsys):
    env.ingest(PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER)
    stored = env.store.cases[CASE_ID]
    env.store.cases[CASE_ID] = stored.model_copy(update={"facts": stored.facts[:1]})
    capsys.readouterr()
    assert cli.main(["score-sheet", CASE_ID]) == 1
    assert "is not the one run" in capsys.readouterr().err
    assert env.runs() == []


def test_a_source_changed_since_the_run_is_refused(env, capsys):
    case_dir = env.ingest(PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER)
    changed = PROSE.replace("112/min", "118/min")
    (case_dir / "sources" / "p1-historia-choroby.txt").write_text(changed, encoding="utf-8")
    manifest = (case_dir / "manifest.yaml").read_text(encoding="utf-8")
    manifest = manifest.replace(sha256_text(PROSE), sha256_text(changed))
    (case_dir / "manifest.yaml").write_text(manifest, encoding="utf-8")
    capsys.readouterr()
    assert cli.main(["score-sheet", CASE_ID]) == 1
    assert "read from other texts than the sources have now (p1)" in capsys.readouterr().err


def test_an_unconfigured_store_exits_2(env, monkeypatch, capsys):
    def unconfigured() -> None:
        raise GraphConfigError("NEO4J_PASSWORD is not set")

    monkeypatch.setattr(cli, "open_case_store", unconfigured)
    assert cli.main(["score-sheet", CASE_ID]) == 2
    assert "NEO4J_PASSWORD is not set" in capsys.readouterr().err


def test_the_case_ingested_here_matches_its_key_through_the_stored_spans(env):
    """The stored spans of the fake run lie where the key of case-u1 says (a check of the
    fixture itself, so the counts above test the sheet and not a misplaced key)."""
    env.ingest(PROSE_ANSWER, GRID_ANSWER, MERGE_ANSWER)
    stored = env.store.cases[CASE_ID]
    assert stored.sources == source_stamps(load_case(env.tmp / "cases" / CASE_ID))
    key = read_key(env.settings.cases_dir, CASE_ID)
    texts = {"p1": PROSE, "g1": GRID}
    result = score_facts(key.facts, stored.facts, texts)
    assert {k.key_id: k.matched_by for k in result.key_facts} == {
        "f.001": ("f.p1.001",),
        "f.002": ("f.p1.002",),
        "f.003": ("f.g1.001",),
        "f.004": ("f.g1.002",),
    }


# --- Small parts ------------------------------------------------------------------------------


def test_rates_print_counts_first_and_a_percentage_from_ten_items():
    assert fmt_rate({"hits": 4, "total": 4}) == "4/4"
    assert fmt_rate({"hits": 9, "total": 9}) == "9/9"
    assert fmt_rate({"hits": 41, "total": 58}) == "41/58 (71%)"
    assert fmt_rate({"hits": 0, "total": 0}) == "0/0"


def test_the_code_version_is_the_retrieval_sheets():
    from hugin.retrieval.sheet_report import code_version as retrieval_code_version  # noqa: PLC0415

    assert code_version() == retrieval_code_version()
