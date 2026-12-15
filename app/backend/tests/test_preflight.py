"""The preflight of the procedure apply (D165, step PC1b): every check with the world mocked.

Nothing here calls a router, a database, ``nvidia-smi`` or the jail; the real run is the
boundary test, ``scripts/procedure-apply --preflight-only``.
"""

import io
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import hugin.provider
from hugin.core.config import REPO_ROOT
from hugin.retrieval import preflight as module
from hugin.retrieval import tokens
from hugin.retrieval.preflight import (
    MAX_GPU_TEMP_C,
    MIN_FREE_BYTES,
    check_gpu,
    check_jailed,
    parse_gpu,
    probe_length,
    report,
    run_preflight,
)
from hugin.retrieval.proposals import load_proposals, plan_edits, write_plan

pytestmark = pytest.mark.unit

GiB = 1024**3
JAIL_OK = (
    0,
    "ok router answers on its socket; served name x\n"
    "ok database hugin_app connects; 5 relations\n"
    "ok embedder some-embedder on gpu: 1024 dimensions, 90 ms\n",
)


def smi(temp: int = 55) -> str:
    return f"{temp}, P8, 7127, 8192, 1\n"


def preflight(*, jail=JAIL_OK, smis=(55, 60), free=20 * GiB):
    readings = iter(smis)
    out = io.StringIO()
    reasons = run_preflight(
        Path("/checkout"),
        out,
        jail=lambda _root, _ids: jail,
        smi=lambda: smi(next(readings)),
        free_bytes=lambda _root: free,
    )
    return reasons, out.getvalue()


def test_everything_passing_prints_each_check_and_no_reason():
    reasons, out = preflight()
    assert reasons == []
    for word in ("gpu before", "disk", "router", "database", "embedder", "gpu after"):
        assert word in out


def test_the_gpu_state_is_read_and_printed():
    gpu = parse_gpu("53, P8, 7127, 8192, 1\n")
    assert (gpu.temp_c, gpu.pstate, gpu.memory_used_mib) == (53, "P8", 7127)
    assert "53 C, P8" in gpu.shown


def test_a_temperature_over_the_limit_refuses_before_and_after():
    reasons, _ = preflight(smis=(MAX_GPU_TEMP_C + 1, MAX_GPU_TEMP_C + 5))
    assert len(reasons) == 2
    assert "before" in reasons[0]
    assert "after the embedder call" in reasons[1]
    assert preflight(smis=(MAX_GPU_TEMP_C, MAX_GPU_TEMP_C))[0] == []
    assert len(preflight(smis=(50, 99))[0]) == 1


@pytest.mark.parametrize("raw", ["", "53, P8\n", "N/A, P8, 1, 2, 3\n", "x, P8, 1, 2, 3\n"])
def test_an_unreadable_gpu_refuses(raw):
    with pytest.raises(ValueError, match="nvidia-smi"):
        parse_gpu(raw)
    reason = check_gpu("before", lambda: raw, io.StringIO())
    assert reason is not None
    assert reason.startswith("GPU (before)")


@pytest.mark.parametrize("error", [FileNotFoundError("nvidia-smi"), RuntimeError("exited 9")])
def test_a_missing_or_failing_nvidia_smi_refuses(error):
    def broken() -> str:
        raise error

    assert check_gpu("before", broken, io.StringIO()) is not None


def test_too_little_disk_refuses_and_exactly_enough_passes():
    assert preflight(free=MIN_FREE_BYTES - 1)[0][0].startswith("disk:")
    assert preflight(free=MIN_FREE_BYTES)[0] == []


def test_every_failed_check_gives_its_reason_not_only_the_first():
    jail = (
        1,
        "FAIL router: connection refused\nFAIL database: OperationalError (08006)\n"
        "FAIL embedder: gpu: wrong_dimensions\n",
    )
    reasons, _ = preflight(jail=jail, smis=(95, 96), free=1 * GiB)
    assert len(reasons) == 6  # the GPU twice, the disk, router, database, embedder
    assert any(r.startswith("router:") for r in reasons)
    assert any(r.startswith("database:") for r in reasons)
    assert any(r.startswith("embedder:") for r in reasons)


def test_a_jail_that_fails_without_a_reason_or_reports_nothing_is_a_failure():
    assert check_jailed(Path("/c"), lambda _r, _i: (1, ""), io.StringIO())[0].startswith("jail:")
    assert check_jailed(Path("/c"), lambda _r, _i: (124, "noise\n"), io.StringIO())
    assert check_jailed(Path("/c"), lambda _r, _i: (0, ""), io.StringIO())


def test_with_proposals_to_apply_the_probe_must_report_their_length():
    """Review F5: an ``ok`` probe that measured no chunk is no pass when there is an edit."""
    length = "ok length 812 chunks of 4 variants in 1 target procedures after the edit\n"
    with_length = (0, JAIL_OK[1] + length)
    assert check_jailed(Path("/c"), lambda _r, _i: JAIL_OK, io.StringIO(), ["PC-004"]) == [
        "jail: the probe passed but measured no chunk length (no 'ok length')"
    ]
    assert check_jailed(Path("/c"), lambda _r, _i: with_length, io.StringIO(), ["PC-004"]) == []
    assert check_jailed(Path("/c"), lambda _r, _i: JAIL_OK, io.StringIO()) == []


def test_the_report_exits_nonzero_on_any_reason_and_names_them_all():
    out, err = io.StringIO(), io.StringIO()
    assert report([], out, err) == 0
    assert "passed" in out.getvalue()
    assert report(["a", "b"], out, err) == 1
    assert "FAIL a" in err.getvalue()
    assert "FAIL b" in err.getvalue()
    assert "nothing was edited" in err.getvalue()


# --- the length of every chunk after the edit (D173) ----------------------------------------


class FakeProvider:
    def __init__(self, max_input_tokens: int) -> None:
        self.max_input_tokens = max_input_tokens

    async def aclose(self) -> None:
        return None


def probe_length_on_copy(monkeypatch, tmp_path, ids, max_input_tokens):
    """``probe_length`` on a copy of the procedures and proposals, words as tokens."""
    shutil.copytree(REPO_ROOT / "testdata" / "procedures", tmp_path / "procedures")
    monkeypatch.setattr(
        hugin.provider, "open_embedder", lambda *_a, **_k: FakeProvider(max_input_tokens)
    )
    monkeypatch.setattr(tokens, "RouterTokenCounter", lambda _open: tokens.WhitespaceCounter())
    settings = SimpleNamespace(procedures_dir=tmp_path / "procedures", embed_build_placement="gpu")
    out = io.StringIO()
    before = {p: p.read_bytes() for p in (tmp_path / "procedures").rglob("*") if p.is_file()}
    passed = probe_length(settings, ids, out)  # type: ignore[arg-type]
    after = {p: p.read_bytes() for p in (tmp_path / "procedures").rglob("*") if p.is_file()}
    assert after == before  # nothing is edited
    return passed, out.getvalue()


def test_the_length_check_names_every_chunk_over_the_limit_and_edits_nothing(monkeypatch, tmp_path):
    passed, text = probe_length_on_copy(monkeypatch, tmp_path, ["PC-004"], 150)
    assert passed is False
    lines = text.splitlines()
    assert all(line.startswith("FAIL length: ") for line in lines)
    assert any(
        line.startswith("FAIL length: ST-PR-01.4.6 is ") and "in clause-title_section" in line
        for line in lines
    )
    assert any("in clause-none" in line for line in lines) == any(
        "ST-PR-01.4.6 is" in line and "in clause-none" in line for line in lines
    )
    assert all("limit of 149" in line for line in lines)


def test_the_length_check_passes_with_room_and_reports_the_longest(monkeypatch, tmp_path):
    passed, text = probe_length_on_copy(monkeypatch, tmp_path, ["PC-004"], 2000)
    assert passed is True
    assert text.startswith("ok length ")
    assert "4 variants in 1 target procedures" in text


def test_the_length_check_refuses_an_unknown_proposal(monkeypatch, tmp_path):
    passed, text = probe_length_on_copy(monkeypatch, tmp_path, ["PC-999"], 512)
    assert (passed, text) == (False, "FAIL length: no proposal PC-999\n")


def test_the_jail_gets_the_proposals_to_measure_and_none_without(monkeypatch):
    seen = []

    def fake_run(argv, **_kwargs):
        seen.append(argv)
        return subprocess.CompletedProcess(argv, 0, "ok x y\n", "")

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    module.run_jail(Path("/c"), ["PC-001", "PC-004"])
    module.run_jail(Path("/c"))
    assert seen[0][-3:] == ["--proposals", "PC-001", "PC-004"]
    assert "--proposals" not in seen[1]


def test_the_length_check_measures_clauses_a_stopped_run_already_wrote(monkeypatch, tmp_path):
    """Review F4: after a run stopped between the write and the marks, the clause stands in
    the procedure, the edit changes nothing more, and the check must still measure it."""
    procedures = tmp_path / "procedures"
    shutil.copytree(REPO_ROOT / "testdata" / "procedures", procedures)
    files = [f for f in load_proposals(procedures / "proposals") if f.proposal.id == "PC-004"]
    write_plan(plan_edits(files, procedures))
    assert plan_edits(files, procedures).changed == ()
    monkeypatch.setattr(hugin.provider, "open_embedder", lambda *_a, **_k: FakeProvider(150))
    monkeypatch.setattr(tokens, "RouterTokenCounter", lambda _open: tokens.WhitespaceCounter())
    settings = SimpleNamespace(procedures_dir=procedures, embed_build_placement="gpu")
    out = io.StringIO()
    assert probe_length(settings, ["PC-004"], out) is False  # type: ignore[arg-type]
    assert any(
        line.startswith("FAIL length: ST-PR-01.4.6 is ") for line in out.getvalue().splitlines()
    )
