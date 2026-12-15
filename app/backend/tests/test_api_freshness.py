"""Step EX-API: when a stored retrieval run is fresh enough for the explorer (user decision
D110), reading the run back, and the ``api`` command's refusals, offline.

Each stale case changes one thing in a fresh run (``tests/api_runs.py``) and expects the API
not to start, with a reason that names it.
"""

import copy
import io
import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest

from hugin import __main__ as cli
from hugin.api import data as data_module
from hugin.api import serve
from hugin.api.data import ExplorerDataError, load_explorer
from hugin.api.freshness import (
    Expected,
    ReadyIndex,
    StaleRunError,
    active_spec,
    freshness_problems,
)
from hugin.api.run import RunManifest, RunReadError, read_manifest, read_run, run_dir
from hugin.eval.key import read_key
from hugin.retrieval.index import corpus_sha256
from hugin.retrieval.procedures import load_procedures
from tests.api_runs import (
    CASE_ID,
    CLAUSE_INDEX,
    FIXED_INDEX,
    RUN_ID,
    build_run,
    ready_of,
    settings,
    write_run,
)

pytestmark = pytest.mark.unit

OTHER_INDEX = UUID("33333333-3333-4333-8333-333333333333")


@pytest.fixture(scope="module")
def fresh():
    return build_run()


@pytest.fixture
def run(fresh):
    """A deep copy of the fresh manifest and rows, to change one thing in."""
    return copy.deepcopy(fresh[0]), copy.deepcopy(fresh[1])


def expected(manifest, ready=None):
    s = settings(Path("/nonexistent"))
    key = read_key(s.cases_dir, CASE_ID)
    return Expected(
        spec=active_spec(s),
        ready=tuple(ready_of(manifest) if ready is None else ready),
        key_sha256=key.sha256,
        corpus_sha256=corpus_sha256(load_procedures(s.procedures_dir)),
    )


def problems(manifest, ready=None, exp=None):
    return freshness_problems(
        RunManifest.model_validate(manifest), exp or expected(manifest, ready)
    )


def test_the_fresh_run_has_no_problem(run):
    manifest, _ = run
    assert problems(manifest) == []


# --- 1. the agreement record --------------------------------------------------------------


def test_no_agreement_record_is_stale(run):
    manifest, _ = run
    manifest["agreement"] = []
    assert problems(manifest) == ["no agreement check is recorded in the run"]


def test_a_failed_agreement_is_stale(run):
    manifest, _ = run
    manifest["agreement"][1]["passed"] = False
    (problem,) = problems(manifest)
    assert str(FIXED_INDEX) in problem
    assert "agreement check failed" in problem


def test_a_cosine_under_the_level_is_stale_even_if_marked_passed(run):
    manifest, _ = run
    manifest["agreement"][0]["min_cosine"] = 0.99
    (problem,) = problems(manifest)
    assert "lowest cosine 0.990000, level 0.9987" in problem


def test_an_index_without_its_agreement_entry_is_stale(run):
    manifest, _ = run
    del manifest["agreement"][0]
    (problem,) = problems(manifest)
    assert f"index {CLAUSE_INDEX} (clause-title_section): 0 agreement entries" in problem


def test_a_check_on_another_placement_is_stale(run):
    manifest, _ = run
    manifest["agreement"][0]["check_placement"] = "gpu"
    (problem,) = problems(manifest)
    assert "checked on gpu, the run queried on cpu" in problem


def test_an_agreement_entry_for_an_index_not_in_the_run_is_stale(run):
    manifest, _ = run
    manifest["agreement"].append({**manifest["agreement"][0], "index_id": str(OTHER_INDEX)})
    (problem,) = problems(manifest)
    assert str(OTHER_INDEX) in problem


# --- 2. the embedder spec ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "value", "named"),
    [
        ("embedder_id", "other-embedder", "embedder id"),
        ("compat_hash", "0" * 64, "compatibility hash"),
        ("query_placement", "gpu", "query placement"),
        ("query_prefix", "Query:", "query prefix"),
    ],
)
def test_a_stale_embedder_spec_is_stale(run, field, value, named):
    manifest, _ = run
    manifest["embedder"][field] = value
    if field == "query_placement":  # the check entries follow the run's placement
        for entry in manifest["agreement"]:
            entry["check_placement"] = "gpu"
    found = [p for p in problems(manifest) if p.startswith("embedder spec")]
    assert len(found) == 1
    assert named in found[0]


def test_another_served_name_at_the_query_placement_is_stale(run):
    manifest, _ = run
    manifest["embedder"]["query_engine"]["served_name"] = "another-served-name"
    (problem,) = problems(manifest)
    assert "served name of the query placement" in problem


def test_the_query_placement_of_the_settings_counts(run, tmp_path):
    manifest, _ = run
    s = settings(tmp_path, embed_query_placement="gpu")
    exp = expected(manifest)
    exp = Expected(active_spec(s), exp.ready, exp.key_sha256, exp.corpus_sha256)
    found = problems(manifest, exp=exp)
    assert any("query placement is 'cpu', the configuration's 'gpu'" in p for p in found)


def test_the_address_and_the_config_version_do_not_count(run):
    """The host's registry and the jail's differ in the address only (config_version)."""
    manifest, _ = run
    manifest["embedder"]["config_version"] = "f" * 64
    assert problems(manifest) == []


# --- 3. the index ids -------------------------------------------------------------------


def test_an_index_of_the_run_no_longer_ready_is_stale(run):
    manifest, _ = run
    ready = [r for r in ready_of(manifest) if r.index_id != FIXED_INDEX]
    (problem,) = problems(manifest, ready)
    assert f"index {FIXED_INDEX} (fixed-64-16): not a ready index in the store now" in problem


def test_a_ready_index_the_run_did_not_search_is_stale(run):
    manifest, _ = run
    ready = ready_of(manifest)
    ready.append(ReadyIndex(OTHER_INDEX, ready[0].compat_hash, ready[0].corpus_sha256))
    (problem,) = problems(manifest, ready)
    assert f"ready index {OTHER_INDEX}, which the run did not search" in problem


def test_other_index_ids_are_stale(run):
    manifest, _ = run
    ready = [ReadyIndex(OTHER_INDEX, "a" * 64, "b" * 64)]
    assert len(problems(manifest, ready)) == 3


@pytest.mark.parametrize(("field", "named"), [("compat", "compatibility"), ("corpus", "corpus")])
def test_a_ready_index_under_another_hash_is_stale(run, field, named):
    manifest, _ = run
    ready = ready_of(manifest)
    first = ready[0]
    ready[0] = ReadyIndex(
        first.index_id,
        "0" * 64 if field == "compat" else first.compat_hash,
        "0" * 64 if field == "corpus" else first.corpus_sha256,
    )
    (problem,) = problems(manifest, ready)
    assert f"the store holds it under another {named}" in problem


# --- 4. the inputs ----------------------------------------------------------------------


def test_a_changed_key_is_stale(run):
    manifest, _ = run
    manifest["case"]["key"]["sha256"] = "0" * 64
    (problem,) = problems(manifest)
    assert "the key of case-01 changed since the run (000000000000 then" in problem


def test_changed_procedures_are_stale(run):
    manifest, _ = run
    manifest["corpus"]["sha256"] = "0" * 64
    found = problems(manifest)
    assert any("the procedures changed since the run" in p for p in found)


# --- the refusal at start ---------------------------------------------------------------


def test_a_stale_run_stops_the_load_with_every_reason(run, tmp_path):
    manifest, rows = run
    manifest["agreement"][0]["passed"] = False
    manifest["case"]["key"]["sha256"] = "0" * 64
    write_run(tmp_path, manifest, rows)
    with pytest.raises(StaleRunError) as caught:
        load_explorer(settings(tmp_path), RUN_ID, lambda _id: ready_of(manifest))
    assert len(caught.value.problems) == 2
    message = str(caught.value)
    assert f"retrieval run {RUN_ID} is not fresh, the API does not start" in message
    assert "retrieval-sheet" in message


def test_no_run_record_stops_the_load(tmp_path):
    with pytest.raises(RunReadError, match=r"manifest\.json: No such file"):
        load_explorer(settings(tmp_path), RUN_ID, lambda _id: [])


def test_the_command_refuses_a_stale_run_with_exit_2_and_never_listens(run, tmp_path, monkeypatch):
    manifest, rows = run
    manifest["agreement"] = []
    write_run(tmp_path, manifest, rows)
    monkeypatch.setattr(serve, "store_ready_indexes", lambda _s: lambda _id: ready_of(manifest))
    monkeypatch.setattr("uvicorn.Server", _no_server)
    err = io.StringIO()
    args = SimpleNamespace(run=RUN_ID, uds=None)
    assert serve.run_api(args, settings(tmp_path), err) == 2
    assert "no agreement check is recorded" in err.getvalue()


def test_the_command_serves_a_fresh_run(run, tmp_path, monkeypatch):
    manifest, rows = run
    write_run(tmp_path, manifest, rows)
    served = []
    monkeypatch.setattr(serve, "store_ready_indexes", lambda _s: lambda _id: ready_of(manifest))
    monkeypatch.setattr("uvicorn.Server", lambda config: _Recording(config, served))
    sock = tmp_path / "api.sock"
    err = io.StringIO()
    assert serve.run_api(SimpleNamespace(run=RUN_ID, uds=sock), settings(tmp_path), err) == 0
    ((config, names, mode),) = served
    # Security review L1: the command binds the socket itself, 0600, and uvicorn (whose own
    # bind sets 0666) only serves it; the file is gone once the server stops.
    assert config.uds is None
    assert names == [str(sock)]
    assert mode == 0o600
    assert not sock.exists()
    assert config.log_config is None
    assert config.access_log is True
    assert config.proxy_headers is False
    assert f"retrieval run {RUN_ID} (fresh)" in err.getvalue()


def test_the_command_refuses_a_bind_beyond_loopback(tmp_path, monkeypatch):
    monkeypatch.setattr("uvicorn.Server", _no_server)
    err = io.StringIO()
    s = settings(tmp_path, bind_host="192.0.2.7")
    assert serve.run_api(SimpleNamespace(run=RUN_ID, uds=None), s, err) == 2
    assert "loopback" in err.getvalue()


@pytest.mark.parametrize("value", ["../../etc", "20261114T040000Z-ABC123", "latest", ""])
def test_the_command_line_takes_a_run_id_only(value, capsys):
    with pytest.raises(SystemExit) as caught:
        cli._parser().parse_args(["api", "--run", value])
    assert caught.value.code == 2


def test_the_command_line_takes_an_absolute_socket_path_in_an_existing_directory(tmp_path):
    parser = cli._parser()
    args = parser.parse_args(["api", "--run", RUN_ID, "--uds", str(tmp_path / "a.sock")])
    assert args.uds == tmp_path / "a.sock"
    for bad in ["a.sock", str(tmp_path / "missing" / "a.sock")]:
        with pytest.raises(SystemExit):
            parser.parse_args(["api", "--run", RUN_ID, "--uds", bad])


class _Recording:
    def __init__(self, config, served):
        self.config = config
        self.served = served

    def run(self, sockets=None):
        names = [s.getsockname() for s in sockets or []]
        mode = stat.S_IMODE(Path(names[0]).stat().st_mode) if names else None
        self.served.append((self.config, names, mode))


# --- the unix socket (security review L1, 2026-11-17) -------------------------------------------


def test_the_socket_is_0600_and_this_users_whatever_the_umask(tmp_path):
    path = tmp_path / "a.sock"
    previous = os.umask(0)
    try:
        sock = serve.bind_socket(path)
    finally:
        os.umask(previous)
    try:
        found = path.lstat()
        assert stat.S_ISSOCK(found.st_mode)
        assert (stat.S_IMODE(found.st_mode), found.st_uid) == (0o600, os.geteuid())
        assert os.umask(previous) == previous  # the process's umask is put back
    finally:
        sock.close()


def test_a_stale_socket_is_replaced_and_any_other_file_refused(tmp_path):
    path = tmp_path / "a.sock"
    serve.bind_socket(path).close()  # left behind, as by a killed server
    serve.bind_socket(path).close()
    regular = tmp_path / "file.sock"
    regular.write_text("x", encoding="utf-8")
    link = tmp_path / "link.sock"
    link.symlink_to(path)
    for taken in (regular, link):
        with pytest.raises(serve.SocketError, match="not a socket"):
            serve.bind_socket(taken)
    assert regular.read_text(encoding="utf-8") == "x"
    assert link.is_symlink()


def test_a_socket_that_cannot_be_bound_is_a_configuration_error(run, tmp_path, monkeypatch):
    manifest, rows = run
    write_run(tmp_path, manifest, rows)
    monkeypatch.setattr(serve, "store_ready_indexes", lambda _s: lambda _id: ready_of(manifest))
    monkeypatch.setattr("uvicorn.Server", _no_server)
    taken = tmp_path / "taken.sock"
    taken.write_text("x", encoding="utf-8")
    err = io.StringIO()
    assert serve.run_api(SimpleNamespace(run=RUN_ID, uds=taken), settings(tmp_path), err) == 2
    assert f"error: --uds {taken}: exists and is not a socket" in err.getvalue()


def _no_server(_config):
    raise AssertionError("the server was started")


# --- reading the run back -------------------------------------------------------------------


@pytest.mark.parametrize(
    "run_id",
    [
        "../x",
        "20261114T040000Z-abc12",
        "x/../y",
        "",
        "\u0662\u0660\u0662\u0666\u0661\u0661\u0661\u0664T040000Z-abc123",
    ],  # Arabic-Indic
)
def test_a_run_id_that_is_not_the_sheets_is_refused_before_any_path(tmp_path, run_id):
    with pytest.raises(RunReadError, match="a run id is"):
        run_dir(tmp_path, run_id)


def test_a_manifest_behind_a_symbolic_link_is_refused(run, tmp_path):
    manifest, rows = run
    directory = write_run(tmp_path / "elsewhere", manifest, rows)
    (tmp_path / "runs" / RUN_ID).mkdir(parents=True)
    (tmp_path / "runs" / RUN_ID / "manifest.json").symlink_to(directory / "manifest.json")
    with pytest.raises(RunReadError, match="a symbolic link"):
        read_manifest(tmp_path / "runs", RUN_ID)


def test_a_manifest_of_another_run_is_refused(run, tmp_path):
    manifest, rows = run
    write_run(tmp_path, manifest, rows, run_id="20261114T050000Z-def456")
    with pytest.raises(RunReadError, match="its run_id is not"):
        read_manifest(tmp_path, "20261114T050000Z-def456")


def test_a_bad_manifest_names_the_field_not_the_value(run, tmp_path):
    manifest, rows = run
    manifest["embedder"]["compat_hash"] = "SECRET-LOOKING-VALUE"
    write_run(tmp_path, manifest, rows)
    with pytest.raises(RunReadError) as caught:
        read_manifest(tmp_path, RUN_ID)
    assert "embedder.compat_hash" in str(caught.value)
    assert "SECRET-LOOKING-VALUE" not in str(caught.value)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda row: row.update(run_id="20261114T050000Z-def456"), "a row of another run"),
        (lambda row: row.update(index_id=str(OTHER_INDEX)), "an index the manifest does not"),
        (lambda row: row.update(ef_search=40), "a search the manifest does not list"),
    ],
)
def test_a_row_that_does_not_fit_the_manifest_is_refused(run, tmp_path, change, message):
    manifest, rows = run
    change(rows[0])
    write_run(tmp_path, manifest, rows)
    with pytest.raises(RunReadError, match=message):
        read_run(tmp_path, RUN_ID)


def test_a_row_given_twice_is_refused(run, tmp_path):
    manifest, rows = run
    write_run(tmp_path, manifest, [*rows, rows[0]])
    with pytest.raises(RunReadError, match="given twice"):
        read_run(tmp_path, RUN_ID)


def test_the_run_keeps_the_fact_rows_only(run, tmp_path):
    manifest, rows = run
    write_run(tmp_path, manifest, rows)
    stored = read_run(tmp_path, RUN_ID)
    assert len(stored.fact_rows) == len(rows) - 1
    assert all(row.query_set == "fact" for row in stored.fact_rows.values())


def test_an_oversized_results_file_is_refused(run, tmp_path, monkeypatch):
    manifest, rows = run
    write_run(tmp_path, manifest, rows)
    monkeypatch.setattr("hugin.api.run.MAX_RESULTS_BYTES", 1000)
    with pytest.raises(RunReadError, match="larger than 1000 bytes"):
        read_run(tmp_path, RUN_ID)


# --- the inputs must fit together ----------------------------------------------------------


def test_a_run_that_left_out_a_fact_with_clauses_is_refused(run, tmp_path):
    manifest, rows = run
    dropped = rows[0]["query_id"]
    write_run(tmp_path, manifest, [r for r in rows if r.get("query_id") != dropped])
    with pytest.raises(ExplorerDataError, match=f"did not search {dropped}"):
        load_explorer(settings(tmp_path), RUN_ID, lambda _id: ready_of(manifest))


def test_a_run_whose_gold_is_not_the_keys_is_refused(run, tmp_path):
    manifest, rows = run
    rows[0]["gold"]["strict"] = ["ST-PR-01.1.1"]
    write_run(tmp_path, manifest, rows)
    with pytest.raises(ExplorerDataError, match="the run's gold is not the key's"):
        load_explorer(settings(tmp_path), RUN_ID, lambda _id: ready_of(manifest))


def test_a_hit_on_a_clause_the_procedures_lack_is_refused(run, tmp_path):
    manifest, rows = run
    rows[0]["top"][0]["clause_ids"] = ["ST-PR-99.1.1"]
    write_run(tmp_path, manifest, rows)
    with pytest.raises(ExplorerDataError, match="no clause"):
        load_explorer(settings(tmp_path), RUN_ID, lambda _id: ready_of(manifest))


def test_a_row_with_no_hit_is_refused_at_load(run, tmp_path):
    """Review F7: the depth served is the shortest row's, so one empty row made every k
    request answer 422."""
    manifest, rows = run
    rows[0]["top"] = []
    write_run(tmp_path, manifest, rows)
    with pytest.raises(ExplorerDataError, match=f"{rows[0]['query_id']}: no hit for "):
        load_explorer(settings(tmp_path), RUN_ID, lambda _id: ready_of(manifest))


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("SOURCE_ID_PATTERN", "source s01: an id the API's routes do not take"),
        ("FACT_ID_PATTERN", "key fact f.001: an id the API's routes do not take"),
    ],
)
def test_an_id_the_routes_do_not_take_is_refused_at_load(run, tmp_path, monkeypatch, name, message):
    """Review F7: such an id loaded, then answered 422 on every route that names it."""
    manifest, rows = run
    write_run(tmp_path, manifest, rows)
    monkeypatch.setattr(data_module, name, r"^x$")
    with pytest.raises(ExplorerDataError, match=message):
        load_explorer(settings(tmp_path), RUN_ID, lambda _id: ready_of(manifest))


def test_the_routes_take_the_patterns_the_load_checks():
    from hugin.api import app as app_module  # noqa: PLC0415

    assert app_module.SOURCE_ID_PATTERN is data_module.SOURCE_ID_PATTERN
    assert app_module.FACT_ID_PATTERN is data_module.FACT_ID_PATTERN


def test_the_api_holds_the_manifest_it_checked_not_a_second_read(run, tmp_path, monkeypatch):
    """Review F6: the manifest was read and checked fresh, then read again from the
    jail-writable ``var/``; a writer in between was served unchecked."""
    manifest, rows = run
    directory = write_run(tmp_path, manifest, rows)
    checked = data_module.require_fresh

    def check_then_swap(found, expected):
        checked(found, expected)
        swapped = copy.deepcopy(manifest)
        swapped["agreement"] = []  # stale: the check would refuse it
        (directory / "manifest.json").write_text(json.dumps(swapped), encoding="utf-8")

    monkeypatch.setattr(data_module, "require_fresh", check_then_swap)
    data = load_explorer(settings(tmp_path), RUN_ID, lambda _id: ready_of(manifest))
    assert data.run.manifest.agreement  # the checked manifest, not the file as it is now
    assert data.run.manifest == RunManifest.model_validate(manifest)


def test_the_run_files_are_only_read(run, tmp_path):
    manifest, rows = run
    directory = write_run(tmp_path, manifest, rows)
    before = {p.name: (p.stat().st_mtime_ns, p.stat().st_size) for p in directory.iterdir()}
    load_explorer(settings(tmp_path), RUN_ID, lambda _id: ready_of(manifest))
    after = {p.name: (p.stat().st_mtime_ns, p.stat().st_size) for p in directory.iterdir()}
    assert before == after
    assert sorted(p.name for p in directory.iterdir()) == ["manifest.json", "results.jsonl"]
    assert json.loads((directory / "manifest.json").read_text())["run_id"] == RUN_ID
