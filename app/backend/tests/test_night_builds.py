"""Independent checks of the night builds of 2026-11-17 (tester, not the builders).

- Package 1.9: ``hugin.retrieval.lexical`` and ``hugin.retrieval.fusion`` against a reference
  BM25 and RRF written here from the formulas, on random small corpora.
- Package 1.8: ``hugin.eval.score`` on a hand-built key and extraction over two sources, every
  count worked out by hand in the comments.
- Fix round 1: F1 (every Unicode digit-like character, and month names with letters that
  ``re.IGNORECASE`` takes but ``str.lower`` does not give back), F4 (an apply stopped at other
  points than the builders' tests stop it), F8 (the boundary hours of both clock changes, two
  years), L1 (other umasks, a path too long for a unix socket).

The month-name tests (F1) and the score sheet's test on such a statement were
``xfail(strict=True)`` until fix round 2 (``.ai/logs/poc/night-2026-11-17/test-night-builds.md``).
"""

import math
import os
import random
import shutil
import stat
import tempfile
import unicodedata
from fractions import Fraction
from pathlib import Path

import pytest

from hugin.api.serve import bind_socket
from hugin.case import ByTool, CandidateDeviation, CaseModel, Fact, SourceStamp, TextSpan
from hugin.eval import score as score_module
from hugin.eval.key import CaseKey
from hugin.eval.score import score_deviations, score_facts
from hugin.ingest.values import Evidence, check_values, read_values
from hugin.retrieval import proposal_apply
from hugin.retrieval.fusion import rrf
from hugin.retrieval.index import corpus_sha256
from hugin.retrieval.lexical import Bm25Index, LexicalConfig, tokens
from hugin.retrieval.procedures import load_procedures
from hugin.retrieval.proposal_apply import EXIT_FAILED, EXIT_OK
from tests.test_grid_parser import DOC, SIGN, g2_parse, kinds
from tests.test_procedure_proposals import (
    TESTDATA,
    Recorder,
    _marks,
    _pending,
    accept,
    apply,
    never,
    unreview,
)

pytestmark = pytest.mark.unit

# --- 1.9: BM25 and RRF against a reference written from the formulas ---------------------------


def ref_tokens(text: str, prefix: int | None) -> list[str]:
    """Runs of ``str.isalnum`` characters of the NFKC, case-folded text; a letters-only run
    cut to ``prefix``."""
    words: list[str] = []
    current = ""
    for char in unicodedata.normalize("NFKC", text).casefold():
        if char.isalnum():
            current += char
            continue
        if current:
            words.append(current)
        current = ""
    if current:
        words.append(current)
    if prefix is None:
        return words
    return [w[:prefix] if all(c.isalpha() for c in w) else w for w in words]


def ref_bm25(docs, query, *, k1, b, prefix):
    """Okapi BM25 with idf ln(1 + (N - df + 0.5) / (df + 0.5)), one loop per query token."""
    toks = {key: ref_tokens(text, prefix) for key, text in docs}
    n = len(toks)
    avgdl = sum(len(t) for t in toks.values()) / n
    scores: dict = {}
    for term in ref_tokens(query, prefix):
        df = sum(1 for t in toks.values() if term in t)
        if not df:
            continue
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        for key, t in toks.items():
            if tf := t.count(term):
                norm = k1 * (1 - b + b * len(t) / avgdl)
                scores[key] = scores.get(key, 0.0) + idf * tf * (k1 + 1) / (tf + norm)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def ref_rrf(rankings, k):
    fused: dict = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            fused[key] = fused.get(key, Fraction(0)) + Fraction(1, k + rank)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))


# Polish inflection, codes and units, and characters NFKC or case folding change.
DOTLESS_I, DOTTED_I = chr(0x131), chr(0x130)
WORDS = (
    *["zakażenie", "zakażenia", "zakażeniem", "ZAKAŻENIE", "ocena", "oceny", "ręka", "ręce"],
    *["saturacja", "saturacji", "SpO₂", "ST-PR-08.2.3", "38,5°C", "kontrola", "parametrów"],
    *["życiowych", "pacjent", "pacjenta", "lekarz", "dyżurny", "pielęgniarka", "Łóżko", "ŁÓŻKA"],
    *["a_b", "ﬁlm", "ß", "Straße", "2²", "①", "½", "—", "…"],
    f"{DOTTED_I}stanbul",  # case folding adds a combining dot
    chr(0x665),  # an Arabic-Indic digit
)


@pytest.mark.parametrize("seed", range(8))
def test_bm25_and_rrf_agree_with_a_reference_on_random_corpora(seed):
    rng = random.Random(seed)  # noqa: S311 (a reproducible test corpus)
    for _ in range(150):
        docs = [
            ((rng.choice("ABC"), n), " ".join(rng.choices(WORDS, k=rng.randint(0, 12))))
            for n in range(rng.randint(1, 8))
        ]
        query = " ".join(rng.choices(WORDS, k=rng.randint(0, 5)))
        prefix = rng.choice([None, 1, 3, 6, 7])
        k1, b = rng.choice([0.0, 0.5, 1.2, 2.0]), rng.choice([0.0, 0.5, 0.75, 1.0])
        for _, text in docs:
            assert tokens(text, prefix=prefix) == ref_tokens(text, prefix)
        got = Bm25Index(docs, LexicalConfig(prefix=prefix, k1=k1, b=b)).rank(query)
        want = ref_bm25(docs, query, k1=k1, b=b, prefix=prefix)
        assert [key for key, _ in got] == [key for key, _ in want]
        assert [score for _, score in got] == pytest.approx([score for _, score in want])
        dense = [key for key, _ in docs]
        rng.shuffle(dense)
        k = rng.choice([0, 1, 60])
        lexical = [key for key, _ in got]
        assert rrf([dense, lexical], k=k) == ref_rrf([dense, lexical], k)


# --- 1.8: a key and an extraction over two sources, counted by hand ----------------------------

TEXT_A = (
    "Pacjentka 82-letnia. RR 85/50 o 03:15. Podano 500 ml NaCl 0,9% o 03:40.\n"
    "Lekarz nie został wezwany.\n"
)
TEXT_B = "Zgon stwierdzono o 05:20.\n"
TEXTS = {"a": TEXT_A, "b": TEXT_B}
TOOL = ByTool(component="ingest-v1")


def _at(source: str, quote: str) -> tuple[int, int]:
    text = TEXTS[source]
    assert text.count(quote) == 1, quote
    start = text.index(quote)
    return start, start + len(quote)


def _kc(source: str, quote: str) -> dict:
    start, end = _at(source, quote)
    return {"source_id": source, "char_start": start, "char_end": end}


def _kf(fid: str, kind: str, statement: str, source: str, quote: str, **extra) -> dict:
    cite = [_kc(source, quote)]
    return {"id": fid, "kind": kind, "statement_pl": statement, "citations": cite, **extra}


def _fact(fid: str, kind: str, statement: str, source: str, quote: str, **extra) -> Fact:
    start, end = _at(source, quote)
    span = TextSpan(source_id=source, char_start=start, char_end=end, quote=quote)
    return Fact(
        fact_id=fid,
        kind=kind,
        statement=statement,
        citations=(span,),
        produced_by=TOOL,
        **extra,
    )


def _candidate(did: str, clause: str, fact_id: str) -> CandidateDeviation:
    return CandidateDeviation(
        deviation_id=did,
        clause_id=clause,
        fact_ids=(fact_id,),
        statement="Kandydat.",
        produced_by=TOOL,
    )


KEY = CaseKey.model_validate(
    {
        "case_id": "case-h1",
        "key_format": 2,
        "author": "tests/test_night_builds.py",
        "sha256": "0" * 64,
        "facts": [
            _kf("f.001", "patient_attribute", "Wiek 82.", "a", "82-letnia", attribute="age"),
            _kf("f.002", "patient_attribute", "Kobieta.", "a", "Pacjentka", attribute="sex"),
            _kf("f.003", "observation", "RR 85/50 o 03:15.", "a", "RR 85/50 o 03:15"),
            _kf(
                "f.004",
                "administration",
                "500 ml NaCl 0,9% o 03:40.",
                "a",
                "Podano 500 ml NaCl 0,9% o 03:40",
            ),
            _kf("f.005", "death", "Zgon o 05:20.", "b", "Zgon stwierdzono o 05:20"),
            _kf(
                "f.006",
                "observation",
                "Nie wezwano lekarza.",
                "a",
                "Lekarz nie został wezwany",
                scoring="acceptable_extra",
            ),
        ],
        "deviations": [
            {
                "id": "dev.01",
                "category": "escalation",
                "statement_pl": "Nie wezwano lekarza.",
                "clause_id": "ST-PR-01.2.1",
                "also_acceptable": ["ST-PR-01.2.2"],
                "citations": [_kc("a", "Lekarz nie został wezwany")],
            },
            {
                "id": "dev.02",
                "category": "monitoring",
                "statement_pl": "RR niskie.",
                "clause_id": "ST-PR-02.1.1",
                "citations": [_kc("a", "RR 85/50")],
            },
        ],
        # 01.2.2 is also dev.01's also_acceptable: P53 (b) takes it out of the neutral set.
        "acceptable_extra": [{"clause_id": "ST-PR-09.1.1"}, {"clause_id": "ST-PR-01.2.2"}],
        "defects": [{"id": "dft.01", "clause_ref": "ST-PR-05.5.5"}],
    }
)
FACTS = (
    # x1: age at f.001's place, no number in its statement: found, values "none" (agree).
    _fact("x1", "patient_attribute", "Starsza pacjentka.", "a", "82-letnia", attribute="age"),
    # x2: sex over "Pacjentka 82-letnia": finds f.002; shares f.001's place under another
    # attribute (other_kind), so f.001 is not found by it.
    _fact("x2", "patient_attribute", "Kobieta.", "a", "Pacjentka 82-letnia", attribute="sex"),
    # x3: inside f.003's span (8 of 16 code points): found, 85/50 and 03:15 agree.
    _fact("x3", "observation", "RR 85/50 o 03:15.", "a", "RR 85/50"),
    # x4: f.004's place and kind, but 1000 ml stands nowhere in the key's evidence: differ.
    _fact("x4", "administration", "Podano 1000 ml NaCl o 03:40.", "a", "500 ml NaCl"),
    # x5: a quote of 5 code points inside f.005's span in source b: found, agrees.
    _fact("x5", "death", "Zgon o 05:20.", "b", "05:20"),
    # x6: only the neutral f.006: neutral.
    _fact("x6", "observation", "Lekarza nie wezwano.", "a", "nie został wezwany"),
    # x7: f.005's place under another kind: unmatched, f.005 gets it in other_kind.
    _fact("x7", "observation", "Stan ciężki.", "b", "Zgon"),
)
MODEL = CaseModel(
    schema_version=1,
    case_id="case-h1",
    sources=tuple(
        SourceStamp(source_id=s, content_sha256="0" * 64, text_normalisation="t") for s in "ab"
    ),
    facts=FACTS,
    deviations=(
        _candidate("c1", "ST-PR-01.2.1", "x6"),  # dev.01's clause, its place: hit
        _candidate("c2", "ST-PR-01.2.2", "x6"),  # also_acceptable, its place: lenient
        _candidate("c3", "ST-PR-01.2.2", "x5"),  # also_acceptable, other place: invented (P53 b)
        _candidate("c4", "ST-PR-09.1.1", "x7"),  # acceptable_extra: neutral
        _candidate("c5", "ST-PR-05.5.5", "x7"),  # a defect's clause_ref: neutral
        _candidate("c6", "ST-PR-02.1.1", "x4"),  # dev.02's clause, other place: invented
        _candidate("c7", "ST-PR-02.1.1", "x3"),  # dev.02's clause through its fact: hit
    ),
)


def test_a_two_source_key_and_extraction_score_as_counted_by_hand():
    result = score_facts(KEY.facts, MODEL.facts, TEXTS)
    by_key = {k.key_id: k for k in result.key_facts}
    by_fact = {f.fact_id: f for f in result.facts}
    expected = result.expected
    assert [k.key_id for k in expected] == ["f.001", "f.002", "f.003", "f.004", "f.005"]
    assert sum(k.found for k in expected) == 5
    assert [k.key_id for k in expected if not k.found_with_values] == ["f.004"]
    assert (by_key["f.001"].matched_by, by_key["f.001"].other_kind) == (("x1",), ("x2",))
    assert by_key["f.005"].other_kind == ("x7",)
    assert by_key["f.005"].found_in == ("b",)
    assert {f: by_fact[f].outcome for f in by_fact} == {
        "x1": "matched",
        "x2": "matched",
        "x3": "matched",
        "x4": "matched",
        "x5": "matched",
        "x6": "neutral",
        "x7": "unmatched",
    }
    assert {f: by_fact[f].values for f in by_fact} == {
        "x1": "none",
        "x2": "none",
        "x3": "agree",
        "x4": "differ",
        "x5": "agree",
        "x6": "none",  # a neutral match is value-checked too
        "x7": None,
    }
    assert (by_fact["x4"].numbers, by_fact["x4"].numbers_missing) == (2, 1)

    deviations = score_deviations(KEY, MODEL)
    assert deviations.neutral_clauses == {"ST-PR-09.1.1", "ST-PR-05.5.5"}
    assert [(c.deviation_id, c.outcome) for c in deviations.candidates] == [
        ("c1", "hit"),
        ("c2", "lenient"),
        ("c3", "invented"),
        ("c4", "neutral"),
        ("c5", "neutral"),
        ("c6", "invented"),
        ("c7", "hit"),
    ]
    assert [(d.key_id, d.hit_by, d.lenient_by) for d in deviations.key_deviations] == [
        ("dev.01", ("c1",), ("c1", "c2")),
        ("dev.02", ("c7",), ("c7",)),
    ]


# --- F1: the value check and characters outside ASCII ------------------------------------------

DIGIT_LIKE = [chr(c) for c in range(0x110000) if chr(c).isnumeric() and not "0" <= chr(c) <= "9"]
CONTEXTS = ("{}", "5{}", "{}5", "12.{}", "{}2:30", "J18.{}", "{},5", "1{} marca", "38,{} °C")


def test_no_unicode_digit_like_character_breaks_the_value_check():
    """Every code point ``str.isnumeric`` takes (superscripts, subscripts, circled, Roman,
    fractions, every script's digits; 1 900 or so), in contexts the builders' tests do not
    use."""
    assert len(DIGIT_LIKE) > 1500
    for char in DIGIT_LIKE:
        for context in CONTEXTS:
            text = context.format(char)
            read_values(text)
            check_values(text, [Evidence(text), Evidence("12 marca 2026 o 14:30, 5 mg")])


@pytest.mark.parametrize("text", [f"12 l{DOTLESS_I}stopada 2026", f"3 kw{DOTTED_I}etnia"])
def test_a_month_name_with_a_letter_only_case_folding_takes_does_not_raise(text):
    check_values(text, [Evidence("12 listopada 2026, 3 kwietnia")])


def test_the_score_sheet_survives_a_statement_the_value_reader_cannot_read():
    odd = _fact("x9", "death", f"Zgon 12 l{DOTLESS_I}stopada.", "b", "05:20")
    score_facts(KEY.facts, (odd,), TEXTS)


@pytest.mark.parametrize("text", [f"12 l{DOTLESS_I}stopada", f"3 kw{DOTTED_I}etnia"])
def test_such_a_month_word_is_no_date(text):
    kinds = {a.kind for v in read_values(text) for r in v.readings for a in r}
    assert "short_date" not in kinds
    assert "date" not in kinds


@pytest.mark.parametrize("text", ["12 LISTOPADA", "12 Listopada", "3 kwietnia", "12 WRZEŚNIA"])
def test_an_ordinary_month_name_is_a_date_in_any_case(text):
    kinds = {a.kind for v in read_values(text) for r in v.readings for a in r}
    assert kinds == {"short_date"}


def test_a_statement_the_value_reader_fails_on_counts_as_unchecked(monkeypatch, caplog):
    def broken(statement, evidence):
        raise RuntimeError(f"cannot read {statement}")

    monkeypatch.setattr(score_module, "check_values", broken)
    fact = _fact("x7", "death", "Zgon o 05:20 SECRET-STATEMENT.", "b", "Zgon stwierdzono")
    score = score_facts(KEY.facts, (fact,), TEXTS)
    (result,) = score.facts
    assert result.outcome == "matched"
    assert result.values == "unchecked"
    assert [k.found_with_values for k in score.key_facts if k.key_id == "f.005"] == [False]
    assert [k.found for k in score.key_facts if k.key_id == "f.005"] == [True]
    assert "x7" in caplog.text
    assert "RuntimeError" in caplog.text
    assert "SECRET-STATEMENT" not in caplog.text


# --- F8: the boundary hours of both clock changes ----------------------------------------------


def _g2(first: str, second: str, planned: str, entry_first: str, entry_second: str):
    head = f"Nr | Zlecenie | Godz. podania | Zlecono | Odstawiono | {first} | {second}"
    row = (
        f"Z-1 | Lek | {planned} | {first} 0:30 {DOC} | — | {entry_first} {SIGN}"
        f" | {entry_second} {SIGN}"
    )
    period = f"Okres karty: {first} 0:00 - {second} 23:59"
    return g2_parse("\n".join(["KARTA ZLECEŃ LEKARSKICH", period, head, row]) + "\n")


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("28.03.2026", "29.03.2026"),  # spring 2026: 2:00 to 2:59 do not exist
        ("24.10.2026", "25.10.2026"),  # autumn 2026: 2:00 to 2:59 exist twice
        ("27.03.2027", "28.03.2027"),  # spring 2027
        ("30.10.2027", "31.10.2027"),  # autumn 2027
    ],
)
@pytest.mark.parametrize("planned", ["2:00", "2:59"])
def test_f8_the_first_and_last_minute_of_the_changed_hour_withhold_the_row(first, second, planned):
    result = _g2(first, second, planned, planned, "3:05")
    assert "executed_outside_window" not in kinds(result)
    assert "clock_change" in [i.code for i in result.errors]
    assert [part.part for part in result.withheld] == ["order"]


@pytest.mark.parametrize(
    ("first", "second"),
    [("28.03.2026", "29.03.2026"), ("24.10.2026", "25.10.2026"), ("30.10.2027", "31.10.2027")],
)
@pytest.mark.parametrize("planned", ["1:59", "3:00"])
def test_f8_the_minutes_beside_the_changed_hour_are_checked_as_usual(first, second, planned):
    result = _g2(first, second, planned, planned, planned)
    assert result.errors == ()
    assert result.withheld == ()
    assert "executed_outside_window" not in kinds(result)


# --- F4: an apply stopped at other points ------------------------------------------------------


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A copy of the repository's procedures and cases, as the builders' fixture makes it."""
    copy = tmp_path / "repo"
    for part in ("procedures", "cases"):
        shutil.copytree(TESTDATA / part, copy / "testdata" / part)
    unreview(copy)
    return copy


def _procedures_hash(root: Path) -> str:
    return corpus_sha256(load_procedures(root / "testdata" / "procedures"))


def _finish(root: Path, before: str) -> None:
    """The plain rerun finishes the stopped apply with the true hash from before it."""
    status, out, _ = apply(root, [], Recorder())
    assert status == EXIT_OK, out
    assert out.startswith("resume ")
    after = _procedures_hash(root)
    assert set(_marks(root).values()) == {(before, after)}
    assert not _pending(root).exists()


def test_f4_stopped_before_any_procedure_file_is_written(root):
    accept(root)
    before = _procedures_hash(root)

    def nothing_written(plan):
        raise OSError(28, "No space left on device")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(proposal_apply, "write_plan", nothing_written)
        status, _, err = apply(root, [], never)
    assert status == EXIT_FAILED
    assert "state: procedures edited, proposals not all marked" in err
    assert _procedures_hash(root) == before
    assert _pending(root).is_file()
    _finish(root, before)


@pytest.mark.parametrize("stop_at", [1, 4])
def test_f4_stopped_at_the_first_or_the_last_mark(root, stop_at):
    accept(root)
    before = _procedures_hash(root)
    real, calls = proposal_apply.mark_applied, []

    def stopping(proposal_file, applied):
        calls.append(proposal_file.proposal.id)
        if len(calls) == stop_at:
            raise OSError(5, "Input/output error")
        return real(proposal_file, applied)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(proposal_apply, "mark_applied", stopping)
        assert apply(root, [], never)[0] == EXIT_FAILED
    assert sum(mark is not None for mark in _marks(root).values()) == stop_at - 1
    _finish(root, before)


def test_f4_a_ctrl_c_inside_the_write_leaves_a_record_the_rerun_finishes(root):
    accept(root)
    before = _procedures_hash(root)

    def interrupted(plan):
        first = plan.changed[0]
        first.path.write_text(first.after, encoding="utf-8")
        raise KeyboardInterrupt

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(proposal_apply, "write_plan", interrupted)
        with pytest.raises(KeyboardInterrupt):
            apply(root, [], never)
    assert _pending(root).is_file()
    _finish(root, before)


# --- L1: the unix socket under other umasks, and a path too long -------------------------------


@pytest.fixture
def short_dir():
    """A unix socket's path must fit 108 bytes; pytest's own directories can be longer."""
    with tempfile.TemporaryDirectory(prefix="hm-") as name:
        yield Path(name)


@pytest.mark.parametrize("umask", [0o000, 0o022, 0o077, 0o777])
def test_l1_the_socket_is_0600_under_any_umask_and_the_umask_is_put_back(short_dir, umask):
    path = short_dir / "api.sock"
    previous = os.umask(umask)
    try:
        sock = bind_socket(path)
        try:
            assert stat.S_IMODE(path.lstat().st_mode) == 0o600
            assert os.umask(umask) == umask  # bind_socket put the caller's umask back
        finally:
            sock.close()
    finally:
        os.umask(previous)


def test_l1_a_path_too_long_for_a_unix_socket_is_an_oserror_and_leaves_nothing(short_dir):
    path = short_dir / ("x" * 120)
    with pytest.raises(OSError, match="too long"):
        bind_socket(path)
    assert not path.exists()
