"""Package 1.7, stage 1, step A6: the oracle of the design note (§11), the checks on the key's
own facts and observations.

The case model is made of the answer key's own facts (statement, kind, status, time and
citations as the key gives them) and of the observations the grid parser reads from the grid
sources (code, no model). The real clause typing and the real checks run on it, and the
sheet's own scoring counts which of the 14 planted deviations a candidate hits.

This is an UPPER BOUND for the checks with perfect extraction, and not a result about any
model: the facts are the key's, the key's facts are fewer and cleaner than any extraction, and
the typing was written without the key but is the one that case 1's first run uses. It is also
not an independent measure of the checks: the key's own wording and times were never tuned to
the typing, and the typing was never tuned to the key (decision D152, the first run). If the
key's facts lack what a check needs (a time, a status, a matching word), the count is what it
is. No test of the repository reads a holdout case.
"""

from datetime import date, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pytest
import yaml

from hugin.case import ByTool, CaseModel, CitedTimeStamp, Fact, TextSpan, load_case, source_stamps
from hugin.core.config import REPO_ROOT
from hugin.deviations import load_typing, propose_candidates
from hugin.eval import read_key
from hugin.eval.score import score_deviations
from hugin.grid import observations_of, parse_case
from hugin.retrieval.procedures import load_procedures

pytestmark = pytest.mark.unit

CASES = REPO_ROOT / "testdata" / "cases"
PROCEDURES = REPO_ROOT / "testdata" / "procedures"

# The count the checks reach on the key's own facts. It changes only when the checks, the
# typing, the grid parser or the key change, and then the new number is a finding to log.
FOUND_WITH_PERFECT_EXTRACTION = 9
FOUND_IDS = (
    "dev.01",
    "dev.02",
    "dev.04",
    "dev.05",
    "dev.06",
    "dev.07",
    "dev.08",
    "dev.10",
    "dev.13",
)
# Of those, the hits that rest on a candidate in the absence form (no later record found):
# the key's own facts for the later record do not match the typing's event, so the check says
# "not found" where the key holds the record. The sheet's place rule still counts them found.
FOUND_BY_AN_ABSENCE = ("dev.02", "dev.04", "dev.06")


def _stamp(raw: dict[str, Any], zone: ZoneInfo) -> CitedTimeStamp:
    """The key's ``effective`` block as a case-model time. The key's author wrote the times,
    so the basis is ``operator_supplied`` (no span, no words)."""
    precision = raw["precision"]
    approximate = bool(raw.get("approximate", False))
    start, end = raw.get("start"), raw.get("end")
    if isinstance(start, date) and not isinstance(start, datetime):
        start = datetime.combine(start, time(0, 0), tzinfo=zone)
        if end is None and not approximate:
            end = start + timedelta(hours=23, minutes=59, seconds=59)
    if not approximate and start is not None and end is not None:
        # A key time that runs over a period (13 facts: a span of minutes, not one minute) is
        # not a single unit of its precision, which the case model's time refuses. Keep the
        # bounds and mark it approximate: the checks treat that as no usable time (decision 8).
        unit = {"minute": 59, "second": 0}.get(precision)
        if unit is not None and (end - start).total_seconds() != unit:
            approximate = True
    return CitedTimeStamp(
        start=start,
        end=end,
        precision=precision,
        approximate=approximate,
        basis="operator_supplied",
    )


def _key_case_model() -> tuple[CaseModel, ZoneInfo]:
    case = load_case(CASES / "case-01")
    zone = ZoneInfo(case.timezone)
    key = read_key(CASES, "case-01")
    raw = yaml.safe_load((CASES / "case-01" / "key" / "key.yaml").read_text(encoding="utf-8"))
    effective = {f["id"]: f.get("effective") for f in raw["facts"]}
    status = {f["id"]: f.get("status") for f in raw["facts"]}
    texts = {s.source_id: case.content_of(s.source_id) for s in case.sources}
    facts = tuple(
        Fact(
            fact_id=k.id,
            kind=k.kind,
            statement=k.statement_pl,
            status=status[k.id],
            attribute=k.attribute,
            diagnosis_role=k.diagnosis_role,
            effective=_stamp(effective[k.id], zone) if effective[k.id] else None,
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
        for k in key.facts
        if k.citations
    )
    grids = parse_case(case)
    model = CaseModel(
        schema_version=1,
        case_id="case-01",
        sources=source_stamps(case),
        facts=facts,
        observations=observations_of(grids),
    )
    return model, zone


def test_oracle_the_checks_on_the_keys_own_facts_are_an_upper_bound_not_a_result():
    """The count of the 14 planted deviations the checks find with perfect extraction (the
    key's facts and the parser's observations), by the sheet's own place rule. An upper bound
    for stage 1 on case 1, not a result about any model: it says what the typing and the
    checks can reach when extraction misses nothing the key holds. A planted deviation the
    count lacks has its reason in the key's facts (no time, a status or a kind the typing does
    not list, a word the stems do not hold, a negated fact that still matches) or in a clause
    typed ``needs_reading`` (stage 2). Three of the nine hits rest on an absence candidate."""
    model, zone = _key_case_model()
    case = load_case(CASES / "case-01")
    procedures = load_procedures(PROCEDURES)
    typing = load_typing(PROCEDURES / "clause-typing.yaml", procedures)
    proposal = propose_candidates(
        model,
        typing,
        procedures,
        parse_case(case),
        run_id="oracle-a6",
        zone=zone,
    )
    result = score_deviations(read_key(CASES, "case-01"), proposal.model)
    found = tuple(r.key_id for r in result.key_deviations if r.found)
    assert len(result.key_deviations) == 14
    assert len(found) == FOUND_WITH_PERFECT_EXTRACTION
    assert found == FOUND_IDS
    forms = {c.deviation_id: set(c.forms) for c in proposal.report.candidates}
    by_absence = tuple(
        r.key_id
        for r in result.key_deviations
        if r.found and all(forms[i] == {"absence"} for i in r.hit_by)
    )
    assert by_absence == FOUND_BY_AN_ABSENCE
    assert [c.outcome for c in result.candidates].count("invented") == 1
