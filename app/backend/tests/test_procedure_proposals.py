"""The procedure-change path, developer level (plan 1.2, D146-D148, step PC1):
``hugin.retrieval.proposals`` (the proposal format, its check against the procedures and the
cases, the edit) and ``hugin.retrieval.proposal_apply`` (``scripts/procedure-apply``).

The tree's own proposals are checked as they are. Every test that applies anything works on a
copy of ``testdata`` in ``tmp_path``; the real apply's steps (the jail's index build and
sheet, ``check_all``) are replaced by a recorder, so nothing here builds, embeds or runs a case
tool. ``tests/test_case_key_refs.py`` still guards the procedures as they are.
"""

import datetime as dt
import io
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from hugin.core.config import REPO_ROOT
from hugin.retrieval import proposal_apply
from hugin.retrieval.index import corpus_sha256
from hugin.retrieval.procedures import load_procedures, parse_procedure
from hugin.retrieval.proposal_apply import (
    EXIT_FAILED,
    EXIT_OK,
    EXIT_REFUSED,
    PENDING_NAME,
    Step,
    main,
)
from hugin.retrieval.proposals import (
    Applied,
    EditRefusedError,
    ProceduresHash,
    Proposal,
    ProposalError,
    check_tree,
    clean_cases,
    key_refs,
    load_proposals,
    mark_applied,
    plan_edits,
    read_proposal,
    write_plan,
)

pytestmark = pytest.mark.unit

TESTDATA = REPO_ROOT / "testdata"
PROPOSALS = Path("testdata/procedures/proposals")
SCRIPT = REPO_ROOT / "scripts" / "procedure-apply"
NEW_IDS = {"ST-PR-04.6.1", "ST-PR-09.5.3", "ST-PR-04.4.2", "ST-PR-01.4.6"}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A copy of the repository's procedures (proposals included) and cases."""
    copy = tmp_path / "repo"
    for part in ("procedures", "cases"):
        shutil.copytree(TESTDATA / part, copy / "testdata" / part)
    unreview(copy)
    return copy


def unreview(root: Path) -> None:
    """Put the copy's proposals back to ``proposed`` with an empty review (the state they
    were written in), so a test decides which ones the reviewer accepts."""
    for path in (root / PROPOSALS).glob("PC-*.yaml"):
        text = path.read_text(encoding="utf-8").replace(
            "\nstatus: accepted\n", "\nstatus: proposed\n"
        )
        head, _, tail = text.partition("\nreview:\n")
        tail = tail.split("\napplied:", 1)[1]
        text = f"{head}\nreview:\n  by: null\n  date: null\n  note: null\napplied:{tail}"
        path.write_text(text, encoding="utf-8")


def accept(root: Path, *ids: str) -> None:
    """Mark proposals of the copy accepted, as a reviewer would (all when no id is given)."""
    for path in sorted((root / PROPOSALS).glob("PC-*.yaml")):
        if ids and not any(path.name.startswith(f"{i}-") for i in ids):
            continue
        text = path.read_text(encoding="utf-8")
        text = text.replace("\nstatus: proposed\n", "\nstatus: accepted\n", 1)
        text = text.replace(
            "\nreview:\n  by: null\n  date: null\n", "\nreview:\n  by: tester\n  date: 2026-11-15\n"
        )
        path.write_text(text, encoding="utf-8")


def snapshot(root: Path) -> dict[Path, bytes]:
    return {p.relative_to(root): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def proposal_data(name: str = "PC-002") -> dict:
    path = next((TESTDATA / "procedures" / "proposals").glob(f"{name}-*.yaml"))
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def write_proposal(root: Path, data: dict, slug: str = "test") -> Path:
    path = root / PROPOSALS / f"{data['id']}-{slug}.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


class Recorder:
    """Stands in for the run's steps: records their names, fails the ones it is told to."""

    def __init__(self, fail: tuple[str, ...] = ()) -> None:
        self.calls: list[str] = []
        self.fail = set(fail)

    def __call__(self, step: Step, root: Path) -> int:
        self.calls.append(step.name)
        return 1 if step.name in self.fail else 0


def passing(root: Path, out, ids=()) -> list[str]:
    return []


def never(step: Step, root: Path) -> int:
    raise AssertionError(f"step {step.name} must not run")


def run(argv: list[str], **kwargs) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    status = main(argv, out=out, err=err, **kwargs)
    return status, out.getvalue(), err.getvalue()


def apply(root: Path, argv: list[str], runner, **kwargs) -> tuple[int, str, str]:
    """A real run on the copy: the copy stands in for the checkout."""
    kwargs.setdefault("preflight", passing)
    return run(["--root", str(root), *argv], runner=runner, checkout=root, **kwargs)


# --- the tree's proposals --------------------------------------------------------------------


def test_the_four_clauses_of_d146_are_reviewed_as_d164_and_d170_say_and_check_clean():
    files = load_proposals(TESTDATA / "procedures" / "proposals")
    proposals = [f.proposal for f in files]
    assert [p.id for p in proposals] == ["PC-001", "PC-002", "PC-003", "PC-004"]
    assert {p.id: p.status for p in proposals} == {
        "PC-001": "accepted",
        "PC-002": "accepted",
        "PC-003": "accepted",
        "PC-004": "accepted",
    }
    assert [p.applied for p in proposals] == [None] * 4  # D173: the failed apply was undone
    for p in proposals[:3]:
        assert (p.review.by, p.review.date) == ("the user", dt.date(2026, 11, 15))
        assert (p.review.note or "").startswith("accepted in the session review")
    assert "without naming who may take the decision" in (proposals[1].review.note or "")
    assert (proposals[3].review.by, proposals[3].review.date) == ("the user", dt.date(2026, 11, 15))
    assert proposals[3].review.note == "accepted with the narrow risk group, D170"
    assert len(proposals[3].adaptations) == 2  # step PC2
    assert {p.origin.gap for p in proposals} == {"P40.1", "P40.5", "P52.i", "P52.ii"}
    assert {p.placement.new_id for p in proposals} == NEW_IDS
    assert check_tree(files, TESTDATA / "procedures", TESTDATA / "cases") == []


def test_the_gaps_left_as_test_data_are_not_proposed_and_the_procedures_are_untouched():
    gaps = {f.proposal.origin.gap for f in load_proposals(TESTDATA / "procedures" / "proposals")}
    assert not gaps & {"P40.2", "P40.3", "P40.4", "P52.iii"}
    clauses = {c.id for p in load_procedures(TESTDATA / "procedures") for c in p.clauses}
    assert len(clauses) == 125
    assert not clauses & NEW_IDS


def test_case_6_plants_no_deviation_and_no_proposal_makes_it_deviate():
    assert clean_cases(TESTDATA / "cases") == ["case-06"]
    for proposal_file in load_proposals(TESTDATA / "procedures" / "proposals"):
        assert proposal_file.proposal.effect_on_cases["case-06"].effect != "deviates"


# --- the format ------------------------------------------------------------------------------


def _mutated(change) -> dict:
    data = proposal_data()
    change(data)
    return data


def _accepted(d: dict) -> None:
    d["status"] = "accepted"
    d["review"] = {"by": "tester", "date": "2026-11-15", "note": None}


@pytest.mark.parametrize(
    ("change", "field"),
    [
        (lambda d: d.update(status="done"), "status"),
        (
            lambda d: d.update(status="accepted", review={"by": None, "date": None, "note": None}),
            "review",
        ),
        (lambda d: (_accepted(d), d.update(status="applied")), "applied"),
        (
            lambda d: d.update(
                applied={
                    "date": "2026-11-16",
                    "procedures_before": {"sha256": "0" * 64},
                    "procedures_after": {"sha256": "1" * 64},
                }
            ),
            "applied",
        ),
        (lambda d: d.update(clause_pl="Pierwsze zdanie.\nDrugie zdanie."), "one line"),
        (lambda d: d.update(clause_pl="5.3. Decyzję lekarz zapisuje."), "number"),
        (lambda d: d.update(clause_pl="Decyzję lekarz zapisuje"), "full stop"),
        (lambda d: d["placement"].update(new_id="ST-PR-09.5.4"), "next number"),
        (lambda d: d["placement"].update(new_id="ST-PR-04.5.3"), "procedure of after"),
        (lambda d: d["placement"].update(new_section="Nowa", new_id="ST-PR-09.5.3"), "6.1"),
        (lambda d: d["placement"].update(new_section="## 6. Nowa", new_id="ST-PR-09.6.1"), "#"),
        (lambda d: d.update(target="ST-PR-04"), "target"),
        (lambda d: d.update(colour="red"), "colour"),
        (lambda d: d.update(effect_on_cases={"case 6": d["effect_on_cases"]["case-06"]}), "case"),
        (lambda d: d["effect_on_cases"]["case-06"].update(effect="breaks"), "effect"),
        (lambda d: d["effect_on_cases"]["case-06"].update(evidence=[]), "evidence"),
    ],
)
def test_the_format_refuses(change, field):
    with pytest.raises(ValidationError) as caught:
        Proposal.model_validate(_mutated(change))
    assert field in str(caught.value)


def test_a_proposal_file_is_named_by_its_id_and_keeps_the_lines_the_apply_rewrites(root):
    data = proposal_data()
    path = write_proposal(root, data, "ok")
    assert read_proposal(path).proposal.id == "PC-002"
    wrong = root / PROPOSALS / "PC-099-wrong-name.yaml"
    path.rename(wrong)
    with pytest.raises(ProposalError, match="file name"):
        read_proposal(wrong)
    flow = root / PROPOSALS / "PC-002-flow.yaml"
    flow.write_text(yaml.safe_dump(data, allow_unicode=True, default_flow_style=True), "utf-8")
    with pytest.raises(ProposalError, match="status"):
        read_proposal(flow)


# --- the check against the procedures and the cases ------------------------------------------


def test_the_check_wants_a_warning_when_the_clean_case_would_deviate(root):
    data = proposal_data("PC-004")
    data["effect_on_cases"]["case-06"]["effect"] = "deviates"
    data["warnings"] = []
    write_proposal(root, data, "monitorowanie-po-opioidach")
    problems = check_tree(load_proposals(root / PROPOSALS), *_dirs(root))
    assert problems == [
        "PC-004 (PC-004-monitorowanie-po-opioidach.yaml): case-06 plants no deviation, and this"
        " clause would make it deviate: name it in 'warnings'"
    ]
    data["warnings"] = ["case-06 deviates: its documents show no sedation score"]
    write_proposal(root, data, "monitorowanie-po-opioidach")
    assert check_tree(load_proposals(root / PROPOSALS), *_dirs(root)) == []


def test_the_check_wants_every_case_and_evidence_on_its_line_and_never_quotes_it(root):
    data = proposal_data()
    quote = data["effect_on_cases"]["case-02"]["evidence"][2]["quote"]
    data["effect_on_cases"]["case-02"]["evidence"][2]["line"] = 27
    del data["effect_on_cases"]["case-01"]
    write_proposal(root, data, "uzasadnienie-decyzji-dnar")
    problems = check_tree(load_proposals(root / PROPOSALS), *_dirs(root))
    assert len(problems) == 2
    assert "missing ['case-01']" in problems[0]
    assert "case-02 s14:27: the quote is not on this line" in problems[1]
    assert quote not in "\n".join(problems)


def test_the_check_calls_two_proposals_after_one_clause_ambiguous(root):
    data = proposal_data()
    data.update(id="PC-005")
    write_proposal(root, data)
    problems = check_tree(load_proposals(root / PROPOSALS), *_dirs(root))
    assert any("claim the new id ST-PR-09.5.3" in p for p in problems)
    assert any("2 pending proposals go after ST-PR-09.5.2" in p for p in problems)


def _dirs(root: Path) -> tuple[Path, Path]:
    return root / "testdata" / "procedures", root / "testdata" / "cases"


# --- the edit --------------------------------------------------------------------------------


def test_applying_the_four_changes_no_existing_clause(root):
    accept(root)
    procedures_dir = root / "testdata" / "procedures"
    before = {c.id: c.text for p in load_procedures(procedures_dir) for c in p.clauses}
    files = load_proposals(root / PROPOSALS)
    plan = plan_edits(files, procedures_dir)
    write_plan(plan)
    after = {c.id: (c.text, c.body) for p in load_procedures(procedures_dir) for c in p.clauses}
    assert {cid: text for cid, (text, _) in after.items() if cid in before} == before
    assert set(after) - set(before) == NEW_IDS
    assert len(after) == 129
    for proposal in (f.proposal for f in files):
        assert after[proposal.placement.new_id][1] == proposal.clause_pl
    st_pr_04 = parse_procedure(
        (procedures_dir / "ST-PR-04-przekazywanie-pacjenta.md").read_text(encoding="utf-8"),
        "ST-PR-04-przekazywanie-pacjenta.md",
    )
    assert [s.heading for s in st_pr_04.sections][-1] == "Przyjęcie z SOR do oddziału"
    assert [c.id for c in st_pr_04.clauses][-3:] == ["ST-PR-04.4.2", "ST-PR-04.5.1", "ST-PR-04.6.1"]


def test_a_second_run_changes_nothing(root):
    accept(root)
    files = load_proposals(root / PROPOSALS)
    procedures_dir = root / "testdata" / "procedures"
    write_plan(plan_edits(files, procedures_dir))
    edited = snapshot(root)
    again = plan_edits(files, procedures_dir)
    assert again.changed == ()
    assert sorted(i for e in again.edits for i in e.in_place) == sorted(NEW_IDS)
    write_plan(again)
    assert snapshot(root) == edited


def test_the_apply_run_is_idempotent(root):
    accept(root)
    status, out, _ = apply(root, [], Recorder())
    assert status == EXIT_OK, out
    once = snapshot(root)
    status, out, _ = apply(root, [], never)
    assert status == EXIT_OK
    assert "nothing to apply" in out
    status, out, _ = apply(root, ["PC-001"], never)
    assert (status, "already applied" in out) == (EXIT_OK, True)
    assert snapshot(root) == once


@pytest.mark.parametrize("status", ["proposed", "rejected"])
def test_a_proposal_that_is_not_accepted_is_refused(root, status):
    accept(root, "PC-001")
    path = next((root / PROPOSALS).glob("PC-002-*.yaml"))
    if status == "rejected":
        accept(root, "PC-002")
        text = path.read_text(encoding="utf-8").replace("status: accepted", "status: rejected")
        path.write_text(text, encoding="utf-8")
    files = load_proposals(root / PROPOSALS)
    with pytest.raises(EditRefusedError, match=f"PC-002 is {status}"):
        plan_edits(files[:2], root / "testdata" / "procedures")
    before = snapshot(root)
    code, _, err = apply(root, ["PC-001", "PC-002"], never)
    assert code == EXIT_REFUSED
    assert f"PC-002 is {status}" in err
    assert snapshot(root) == before


def test_two_proposals_after_the_same_clause_are_refused_as_ambiguous(root):
    data = proposal_data()
    _accepted(data)
    write_proposal(root, data, "uzasadnienie-decyzji-dnar")
    data.update(id="PC-005", clause_pl="Inne zdanie o decyzji DNAR.")
    data["placement"]["new_id"] = "ST-PR-09.5.3"
    write_proposal(root, data)
    files = [f for f in load_proposals(root / PROPOSALS) if f.proposal.status == "accepted"]
    with pytest.raises(EditRefusedError, match="ambiguous"):
        plan_edits(files, root / "testdata" / "procedures")
    before = snapshot(root)
    assert apply(root, [], never)[0] == EXIT_REFUSED
    assert snapshot(root) == before


def test_a_chain_in_one_section_applies_in_order_and_a_broken_one_is_refused(root):
    data = proposal_data()
    _accepted(data)
    write_proposal(root, data, "uzasadnienie-decyzji-dnar")
    data.update(id="PC-005", clause_pl="Drugie nowe zdanie w sekcji piątej.")
    data["placement"].update(after="ST-PR-09.5.3", new_id="ST-PR-09.5.4")
    write_proposal(root, data)
    files = [f for f in load_proposals(root / PROPOSALS) if f.proposal.status == "accepted"]
    plan = plan_edits(files, root / "testdata" / "procedures")
    assert plan.changed[0].inserted == ("ST-PR-09.5.3", "ST-PR-09.5.4")
    with pytest.raises(EditRefusedError, match=r"no clause ST-PR-09\.5\.3"):
        plan_edits(files[1:], root / "testdata" / "procedures")


def test_a_new_id_that_exists_with_another_text_is_refused(root):
    data = proposal_data()
    _accepted(data)
    data["placement"].update(after="ST-PR-09.5.1", new_id="ST-PR-09.5.2")
    write_proposal(root, data, "uzasadnienie-decyzji-dnar")
    files = [f for f in load_proposals(root / PROPOSALS) if f.proposal.status == "accepted"]
    with pytest.raises(EditRefusedError, match=r"ST-PR-09\.5\.2 exists with another text"):
        plan_edits(files, root / "testdata" / "procedures")


def test_a_clause_goes_only_at_the_end_of_its_section(tmp_path):
    procedures_dir = tmp_path / "procedures"
    procedures_dir.mkdir()
    (procedures_dir / "ST-PR-77-test.md").write_text(
        '---\ncode: ST-PR-77\ntitle: Test\nclause_id_rule: "printed 2.1. has the id'
        ' ST-PR-77.2.1"\n---\n\n# ST-PR-77 Test\n\n## 1. Cel\n\n1.1. Cel.\n\n## 2. Zasady\n\n'
        "2.2. Druga.\n\n2.4. Czwarta, po luce w numeracji.\n",
        encoding="utf-8",
    )
    data = proposal_data()
    _accepted(data)
    data.update(target="ST-PR-77")
    data["placement"] = {"after": "ST-PR-77.2.2", "new_id": "ST-PR-77.2.3"}
    proposals_dir = tmp_path / "proposals"
    proposals_dir.mkdir()
    path = proposals_dir / "PC-002-test.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), "utf-8")
    with pytest.raises(EditRefusedError, match="not the last clause of its section"):
        plan_edits([read_proposal(path)], procedures_dir)
    data["placement"] = {"after": "ST-PR-77.1.1", "new_id": "ST-PR-77.2.1", "new_section": "X"}
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), "utf-8")
    with pytest.raises(EditRefusedError, match="after the last clause of the file"):
        plan_edits([read_proposal(path)], procedures_dir)


def test_marking_applied_rewrites_two_lines_and_keeps_the_rest(root):
    accept(root, "PC-003")
    proposal_file = next(f for f in load_proposals(root / PROPOSALS) if f.proposal.id == "PC-003")
    before = proposal_file.path.read_text(encoding="utf-8")
    applied = Applied(
        date=dt.date(2026, 11, 16),
        procedures_before=ProceduresHash(sha256="a" * 64),
        procedures_after=ProceduresHash(sha256="b" * 64),
    )
    marked = mark_applied(proposal_file, applied)
    after = marked.path.read_text(encoding="utf-8")
    assert (marked.proposal.status, marked.proposal.applied) == ("applied", applied)
    assert before.splitlines()[:6] == after.splitlines()[:6]  # the comments stay
    assert len(after.splitlines()) == len(before.splitlines()) + 5
    assert "\n    sha256: " + "a" * 64 + "\n" in after  # the hook's content-hash line form
    with pytest.raises(EditRefusedError, match="not accepted"):
        mark_applied(marked, applied)


def test_the_key_report_names_items_and_fields_never_citations():
    refs = key_refs(TESTDATA / "cases" / "case-02", {"ST-PR-09"})
    assert any(
        (r.item, r.field, r.clause_id) == ("dft.07", "clause_ref", "ST-PR-09.3.1") for r in refs
    )
    assert not any("citations" in r.field for r in refs)
    six = key_refs(TESTDATA / "cases" / "case-06", {"ST-PR-04"})
    assert any(r.item == "trap.27" and r.field.startswith("seems_to_break") for r in six)


# --- the dry run and the run -----------------------------------------------------------------


def test_the_dry_run_shows_the_edit_and_the_steps_and_does_nothing(root):
    accept(root)
    before = snapshot(root)
    status, out, err = run(["--dry-run", "--root", str(root)], runner=never)
    assert (status, err) == (EXIT_OK, "")
    assert snapshot(root) == before
    assert "+## 6. Przyjęcie z SOR do oddziału" in out
    assert "+6.1. Lekarz oddziału przyjmującego bada osobiście" in out
    assert "+5.3. Decyzję o niepodejmowaniu resuscytacji" in out
    now = corpus_sha256(load_procedures(root / "testdata" / "procedures"))
    assert f"(now {now})" in out
    assert "clauses     129 would be (now 125)" in out
    for line in (
        "deploy/devbox/hugin-jail python -m hugin retrieval build --allow-evict",
        "deploy/devbox/hugin-jail python -m hugin retrieval-sheet case-01 --allow-evict",
        "scripts/casebuild/run check_all case-06",
    ):
        assert line in out
    assert "in section 4 with ST-PR-04.4.2: f.029 acceptable_extra[0]" in out
    assert "WARNING     PC-004: case-06" in out
    assert "Decyzję omówiono z synem" not in out  # case text stays in the proposals


def test_a_sheet_case_that_is_not_a_case_is_refused(root):
    accept(root)
    before = snapshot(root)
    status, _, err = apply(root, ["--sheet-case", "case-99"], never)
    assert status == EXIT_REFUSED
    assert "--sheet-case names no case" in err
    assert snapshot(root) == before


def test_a_real_run_on_a_copy_is_refused(root):
    accept(root)
    before = snapshot(root)
    status, _, err = run(["--root", str(root)], runner=never)
    assert status == EXIT_REFUSED
    assert "--dry-run or --check only" in err
    assert snapshot(root) == before


def test_the_run_edits_marks_and_runs_every_step_in_order(root):
    accept(root)
    before_hash = corpus_sha256(load_procedures(root / "testdata" / "procedures"))
    recorder = Recorder()
    status, out, _ = apply(root, [], recorder, today=dt.date(2026, 11, 16))
    assert status == EXIT_OK, out
    assert recorder.calls == [
        "build",
        "sheet case-01",
        "check_all case-01",
        "check_all case-02",
        "check_all case-03",
        "check_all case-06",
    ]
    after_hash = corpus_sha256(load_procedures(root / "testdata" / "procedures"))
    assert f"procedures  sha256 {after_hash} (was {before_hash})" in out
    for proposal_file in load_proposals(root / PROPOSALS):
        applied = proposal_file.proposal.applied
        assert applied is not None
        assert (applied.procedures_before.sha256, applied.procedures_after.sha256) == (
            before_hash,
            after_hash,
        )
    assert check_tree(load_proposals(root / PROPOSALS), *_dirs(root)) == []


def test_a_failed_build_skips_the_sheet_but_not_the_case_checks(root):
    accept(root, "PC-002")
    recorder = Recorder(fail=("build",))
    status, out, _ = apply(root, [], recorder)
    assert status == EXIT_FAILED
    assert recorder.calls == ["build"] + [f"check_all case-0{n}" for n in (1, 2, 3, 6)]
    assert "FAILED      build, sheet case-01 (skipped)" in out


def test_the_script_checks_the_tree_and_dry_runs_a_copy(root):
    checked = subprocess.run(  # noqa: S603 (our script, fixed arguments)
        [str(SCRIPT), "--check"], capture_output=True, text=True, timeout=120, check=False
    )
    assert checked.returncode == 0, checked.stderr
    assert "proposals: 4; problems: 0" in checked.stdout
    accept(root)
    before = snapshot(root)
    dry = subprocess.run(  # noqa: S603 (our script, fixed arguments)
        [str(SCRIPT), "--dry-run", "--root", str(root)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert dry.returncode == 0, dry.stderr
    assert "dry run: nothing is written and nothing is run" in dry.stdout
    assert snapshot(root) == before


# --- the preflight (D165) --------------------------------------------------------------------


def hot(root: Path, out, ids=()) -> list[str]:
    return ["GPU (before): 91 C is over the limit of 80 C", "disk: 1.0 GiB free"]


def test_a_failed_preflight_prints_every_reason_and_edits_nothing(root):
    accept(root)
    before = snapshot(root)
    status, _, err = apply(root, [], never, preflight=hot)
    assert status == EXIT_REFUSED
    assert "91 C is over the limit" in err
    assert "disk: 1.0 GiB free" in err
    assert "2 check(s) failed; nothing was edited" in err
    assert snapshot(root) == before


def test_the_preflight_runs_before_the_edit_and_a_pass_lets_the_run_go_on(root):
    accept(root)
    seen: list[bool] = []

    def watching(path: Path, out, ids=()) -> list[str]:
        seen.append(
            "status: applied" in "".join(p.read_text() for p in (root / PROPOSALS).glob("*"))
        )
        return []

    status, out, _ = apply(root, [], Recorder(), preflight=watching)
    assert (status, seen) == (EXIT_OK, [False])
    assert "preflight   passed" in out


def test_nothing_to_apply_does_not_call_the_router(root):
    status, out, _ = apply(root, [], never, preflight=hot)
    assert (status, "nothing to apply" in out) == (EXIT_OK, True)


def test_preflight_only_runs_only_the_preflight(root):
    before = snapshot(root)
    calls = []

    def once(path: Path, out, ids=()) -> list[str]:
        calls.append(path)
        return []

    status, out, _ = apply(root, ["--preflight-only"], never, preflight=once)
    assert (status, calls) == (EXIT_OK, [root.resolve()])
    assert "preflight   passed" in out
    assert "applied" not in out
    assert snapshot(root) == before
    status, _, err = apply(root, ["--preflight-only"], never, preflight=hot)
    assert status == EXIT_REFUSED
    assert "GPU (before)" in err


def test_the_dry_run_lists_the_preflight_and_does_not_run_it(root):
    accept(root)
    status, out, _ = run(["--dry-run", "--root", str(root)], runner=never, preflight=hot)
    assert status == EXIT_OK
    assert "  1. preflight: router, database, embedder" in out
    assert "limit 80 C" in out
    assert "  2. write " in out
    assert "preflight   " not in out


def test_the_preflight_flag_excludes_the_other_modes(root):
    with pytest.raises(SystemExit):
        main(["--preflight-only", "--dry-run"])


# --- adaptations (step PC2, D170) --------------------------------------------------------------

TARGET = "ST-PR-01-pogorszenie-stanu-news2.md"


def _front_matter_of(text: str) -> dict:
    return yaml.safe_load(text.split("\n---\n", 1)[0].removeprefix("---\n"))


def _pc004(root: Path):
    accept(root, "PC-004")
    return [f for f in load_proposals(root / PROPOSALS) if f.proposal.id == "PC-004"]


def test_adaptations_are_appended_to_the_targets_front_matter_and_nothing_else_changes(root):
    selected = _pc004(root)
    entries = [a.as_entry() for a in selected[0].proposal.adaptations]
    assert len(entries) == 2
    plan = plan_edits(selected, root / "testdata" / "procedures")
    (edit,) = plan.edits
    assert (edit.path.name, edit.adaptations, edit.inserted) == (TARGET, 2, ("ST-PR-01.4.6",))
    before, after = _front_matter_of(edit.before), _front_matter_of(edit.after)
    assert after["adaptations"] == [*before["adaptations"], *entries]
    assert {k: v for k, v in after.items() if k != "adaptations"} == {
        k: v for k, v in before.items() if k != "adaptations"
    }
    # the existing lines are untouched: the only front-matter change is the two added entries
    old_lines = edit.before.split("\n---\n", 1)[0].split("\n")
    new_lines = edit.after.split("\n---\n", 1)[0].split("\n")
    assert [line for line in new_lines if line in old_lines] == old_lines
    assert len(new_lines) == len(old_lines) + 6  # three lines per entry


def test_applying_the_adaptations_twice_adds_them_once(root):
    procedures = root / "testdata" / "procedures"
    write_plan(plan_edits(_pc004(root), procedures))
    original = _front_matter_of((TESTDATA / "procedures" / TARGET).read_text(encoding="utf-8"))
    written = (procedures / TARGET).read_text(encoding="utf-8")
    (edit,) = plan_edits(_pc004(root), procedures).edits
    assert edit.adaptations == 0
    assert (edit.inserted, edit.in_place) == ((), ("ST-PR-01.4.6",))
    assert edit.after == edit.before == written
    assert len(_front_matter_of(written)["adaptations"]) == len(original["adaptations"]) + 2


def test_adaptations_are_refused_when_another_front_matter_line_would_change(root):
    path = root / "testdata" / "procedures" / TARGET
    text = path.read_text(encoding="utf-8")
    head, _, tail = text.partition("\n---\n")
    lines = head.split("\n")
    # a keep-chomping block scalar ends the list: a blank line after it is part of its value,
    # and the entries inserted before the blank line would change it
    last = max(n for n, line in enumerate(lines) if line.startswith("    why:"))
    lines[last] = "    why: |+"
    lines[last + 1 : last + 1] = ["      kept", ""]
    key = next(n for n, line in enumerate(lines) if line.startswith("norm_refs:"))
    lines.append(lines.pop(key))  # a key after the list, so the blank line is inside the block
    path.write_text("\n---\n".join(["\n".join(lines), tail]), encoding="utf-8")
    assert (
        _front_matter_of(path.read_text(encoding="utf-8"))["adaptations"][-1]["why"] == "kept\n\n"
    )
    with pytest.raises(EditRefusedError, match="would change other lines of the front matter"):
        plan_edits(_pc004(root), root / "testdata" / "procedures")


def test_check_tree_reports_an_applied_proposal_whose_adaptations_are_missing(root):
    procedures = root / "testdata" / "procedures"
    write_plan(plan_edits(_pc004(root), procedures))
    applied = Applied(
        date=dt.date(2026, 11, 16),
        procedures_before=ProceduresHash(sha256="a" * 64),
        procedures_after=ProceduresHash(sha256="b" * 64),
    )
    (selected,) = _pc004(root)
    mark_applied(selected, applied)
    files = load_proposals(root / PROPOSALS)
    assert check_tree(files, procedures, root / "testdata" / "cases") == []
    # the clause stays, the two entries go: the front matter is back as the file in git has it
    path = procedures / TARGET
    text = path.read_text(encoding="utf-8")
    head, sep, tail = text.partition("\n---\n")
    keep = head.split("\n  - general_rule:")  # the front matter's entries, split at each start
    path.write_text(sep.join(["\n  - general_rule:".join(keep[:-2]), tail]), encoding="utf-8")
    problems = check_tree(files, procedures, root / "testdata" / "cases")
    assert len(problems) == 1
    assert (
        "applied, but 2 of its adaptations are not in the front matter of ST-PR-01" in problems[0]
    )


def test_the_preflight_gets_the_ids_of_the_proposals_to_apply(root):
    accept(root, "PC-001", "PC-004")
    seen = []

    def watching(path: Path, out, ids=()) -> list[str]:
        seen.append(list(ids))
        return []

    assert apply(root, ["PC-004", "--preflight-only"], never, preflight=watching)[0] == EXIT_OK
    assert apply(root, ["--preflight-only"], never, preflight=watching)[0] == EXIT_OK
    assert apply(root, [], Recorder(), preflight=watching)[0] == EXIT_OK
    assert seen == [["PC-004"], ["PC-001", "PC-004"], ["PC-001", "PC-004"]]


def test_a_dry_run_names_the_length_check(root):
    accept(root)
    out = run(["--dry-run", "--root", str(root)], runner=never, preflight=hot)[1]
    assert "chunks it in every variant of the index build" in out
    assert "naming every chunk over the embedder's limit (D173)" in out


# --- a run stopped between the write and the marks (review F4, 2026-11-17) -------------------


def _pending(root: Path) -> Path:
    return root / PROPOSALS / PENDING_NAME


def _stop_at_second_mark(monkeypatch) -> None:
    real, calls = proposal_apply.mark_applied, []

    def stopping(proposal_file, applied):
        calls.append(proposal_file.proposal.id)
        if len(calls) == 2:
            raise OSError(28, "No space left on device")
        return real(proposal_file, applied)

    monkeypatch.setattr(proposal_apply, "mark_applied", stopping)


def _marks(root: Path) -> dict[str, tuple[str, str] | None]:
    return {
        f.proposal.id: None
        if f.proposal.applied is None
        else (
            f.proposal.applied.procedures_before.sha256,
            f.proposal.applied.procedures_after.sha256,
        )
        for f in load_proposals(root / PROPOSALS)
    }


def test_a_run_stopped_before_its_marks_says_so_and_the_next_run_finishes_it(root):
    accept(root)
    procedures = root / "testdata" / "procedures"
    before = corpus_sha256(load_procedures(procedures))
    with pytest.MonkeyPatch.context() as patch:  # undo() would lift conftest's guards
        _stop_at_second_mark(patch)
        status, _, err = apply(root, [], never, today=dt.date(2026, 11, 17))
        assert status == EXIT_FAILED
        assert "state: procedures edited, proposals not all marked" in err
        assert "run scripts/procedure-apply PC-001 PC-002 PC-003 PC-004 again" in err
        after = corpus_sha256(load_procedures(procedures))
        assert after != before
        assert _marks(root) == {
            "PC-001": (before, after),
            "PC-002": None,
            "PC-003": None,
            "PC-004": None,
        }
        assert _pending(root).is_file()
        # --check names the half-applied tree.
        status, out, _ = run(["--root", str(root), "--check"], runner=never)
        assert status == EXIT_FAILED
        assert "an apply of PC-002 PC-003 PC-004 stopped before it marked them" in out
    # A subset of the interrupted run is refused, changing nothing.
    edited = snapshot(root)
    status, _, err = apply(root, ["PC-002"], never)
    assert (status, snapshot(root)) == (EXIT_REFUSED, edited)
    assert "finish it first: scripts/procedure-apply PC-002 PC-003 PC-004" in err
    # The same run again finishes it with the hash from before the edit, not the tree's.
    recorder = Recorder()
    status, out, _ = apply(root, [], recorder, today=dt.date(2026, 11, 18))
    assert status == EXIT_OK, out
    assert out.startswith("resume      the apply of PC-002 PC-003 PC-004 stopped")
    assert f"procedures  sha256 {after} (was {before})" in out
    assert "clauses     129 (were 125)" in out
    assert set(_marks(root).values()) == {(before, after)}
    dates = {
        f.proposal.applied.date for f in load_proposals(root / PROPOSALS) if f.proposal.applied
    }
    assert dates == {dt.date(2026, 11, 17)}  # the interrupted run's date
    assert not _pending(root).exists()
    assert recorder.calls[0] == "build"
    assert check_tree(load_proposals(root / PROPOSALS), *_dirs(root)) == []


def test_a_run_stopped_inside_the_write_finishes_too(root):
    accept(root)
    before = corpus_sha256(load_procedures(root / "testdata" / "procedures"))

    def half(plan):
        first = plan.changed[0]
        first.path.write_text(first.after, encoding="utf-8")
        raise OSError(5, "Input/output error")

    with pytest.MonkeyPatch.context() as patch:  # not monkeypatch.undo(): that lifts the guards
        patch.setattr(proposal_apply, "write_plan", half)
        assert apply(root, [], never)[0] == EXIT_FAILED
    assert set(_marks(root).values()) == {None}
    status, out, _ = apply(root, [], Recorder())
    assert status == EXIT_OK, out
    after = corpus_sha256(load_procedures(root / "testdata" / "procedures"))
    assert set(_marks(root).values()) == {(before, after)}
    assert not _pending(root).exists()


def test_a_record_left_after_every_mark_is_removed_by_the_next_run(root):
    """Review FR-4: the run marked everything and stopped before it removed its record."""
    accept(root)
    assert apply(root, [], Recorder(), today=dt.date(2026, 11, 17))[0] == EXIT_OK
    record = {
        "ids": ["PC-001", "PC-002", "PC-003", "PC-004"],
        "date": "2026-11-17",
        "procedures_before": "0" * 64,
        "procedures_after": "1" * 64,
        "clauses_before": 125,
        "clauses_after": 129,
    }
    _pending(root).write_text(json.dumps(record), encoding="utf-8")
    status, out, _ = apply(root, [], never)
    assert status == EXIT_OK, out
    assert not _pending(root).exists()


def test_clauses_in_place_with_no_record_of_the_run_are_refused(root):
    """Without the record the run would mark the proposals with the edited tree's hash as
    the hash before the edit (the review's wrong audit record)."""
    accept(root)
    write_plan(plan_edits(load_proposals(root / PROPOSALS), root / "testdata" / "procedures"))
    edited = snapshot(root)
    status, _, err = apply(root, [], never)
    assert (status, snapshot(root)) == (EXIT_REFUSED, edited)
    assert "already in the procedures while the proposal is accepted" in err
    assert f"no {PENDING_NAME} records the run that wrote it" in err


def test_a_record_that_does_not_fit_the_tree_is_refused(root):
    accept(root)
    with pytest.MonkeyPatch.context() as patch:  # undo() would lift conftest's guards
        _stop_at_second_mark(patch)
        assert apply(root, [], never)[0] == EXIT_FAILED
    data = json.loads(_pending(root).read_text(encoding="utf-8"))
    data["procedures_after"] = "0" * 64
    _pending(root).write_text(json.dumps(data), encoding="utf-8")
    edited = snapshot(root)
    status, _, err = apply(root, [], never)
    assert (status, snapshot(root)) == (EXIT_REFUSED, edited)
    assert "they changed since; nothing is changed" in err
    _pending(root).write_text("{", encoding="utf-8")
    status, _, err = apply(root, [], never)
    assert status == EXIT_REFUSED
    assert "not a record of an interrupted apply" in err


def test_the_check_says_it_did_not_measure_the_chunk_lengths(root):
    """Review F9: PC-004's clause is 529 tokens against 511 (D173); --check cannot see it."""
    accept(root)
    status, out, _ = run(["--root", str(root), "--check"], runner=never)
    assert status == EXIT_OK
    assert out.splitlines()[-1].startswith("not checked: the length of every chunk after the edit")
    assert "--preflight-only measures it through the router" in out
