"""The retrieval-sheet command's options and the no-query-text rule, with a stricter probe than
a prefix of the text: any four consecutive words of any query, in every file, the terminal, the
error stream and the application log at DEBUG. Runs on the fake embedder and the fake store.
"""

import logging

import pytest

from tests.test_retrieval_sheet import Sheet, all_queries, read_run, run_dir

pytestmark = pytest.mark.unit


def windows(text, size=4):
    words = text.split()
    return {" ".join(words[i : i + size]) for i in range(max(1, len(words) - size + 1))}


def outputs(sheet, out, err, caplog):
    places = {"stdout": out, "stderr": err, "log": caplog.text}
    for directory in sheet.run_dirs():
        for path in directory.iterdir():
            places[f"{directory.name}/{path.name}"] = path.read_text(encoding="utf-8")
    return places


def test_no_four_consecutive_words_of_any_query_leave_the_call_log(monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    sheet = Sheet(monkeypatch, tmp_path)
    sheet.build("clause-none", "fixed-128-32")
    code, out, err = sheet.run(
        "retrieval-sheet", "case-01", "--allow-evict", "--variant", "clause-none",
        "--variant", "fixed-128-32", "--ef-search", "10", "--ef-search", "100",
    )  # fmt: skip
    assert code == 0, err
    places = outputs(sheet, out, err, caplog)
    assert len(places) >= 6
    for name, text in places.items():
        for item in all_queries():
            leaked = [w for w in windows(item.text) if w in text]
            assert not leaked, (name, item.id)


def test_a_key_id_is_how_every_table_names_a_query(monkeypatch, tmp_path):
    sheet = Sheet(monkeypatch, tmp_path)
    sheet.build("clause-none")
    code, out, err = sheet.run(
        "retrieval-sheet", "case-01", "--allow-evict", "--variant", "clause-none"
    )
    assert code == 0, err
    for query_id in ("f.017", "dev.14", "p-01", "n-01"):
        assert query_id in out


def test_one_set_leaves_the_others_and_the_paraphrase_file_unread(monkeypatch, tmp_path):
    sheet = Sheet(monkeypatch, tmp_path)
    sheet.settings = sheet.settings.model_copy(
        update={"retrieval_paraphrases_path": tmp_path / "missing.yaml"}
    )
    sheet.build("clause-none")
    code, out, err = sheet.run(
        "retrieval-sheet", "case-01", "--allow-evict", "--variant", "clause-none",
        "--set", "deviation",
    )  # fmt: skip
    assert code == 0, err
    rows, summary, manifest = read_run(run_dir(sheet, out))
    assert {r["query_set"] for r in rows} == {"deviation"}
    assert len(rows) == 14 * 2
    assert set(manifest["query_sets"]) == {"deviation"}
    # The key set is facts and deviations together: with no fact asked for, only deviations.
    assert {e["query_set"] for e in summary["metrics"]} <= {"deviation", "key"}
    assert {e["summary"]["n"] for e in summary["metrics"] if e["gold"] != "no_st_pr_09"} == {14}


def test_ef_search_is_repeatable_and_a_repeat_runs_once(monkeypatch, tmp_path):
    sheet = Sheet(monkeypatch, tmp_path)
    sheet.build("clause-none")
    code, out, err = sheet.run(
        "retrieval-sheet", "case-01", "--allow-evict", "--variant", "clause-none",
        "--set", "deviation", "--ef-search", "100", "--ef-search", "10", "--ef-search", "100",
    )  # fmt: skip
    assert code == 0, err
    rows, _, manifest = read_run(run_dir(sheet, out))
    assert {(r["search"], r["ef_search"]) for r in rows} == {
        ("exact", None), ("hnsw", 10), ("hnsw", 100)
    }  # fmt: skip
    assert len(rows) == 14 * 3
    assert [s["ef_search"] for s in manifest["searches"]] == [None, 100, 10]


@pytest.mark.parametrize("ef_search", ["0", "-5", "1001"])
def test_an_ef_search_out_of_range_embeds_no_query_and_writes_nothing(
    monkeypatch, tmp_path, ef_search
):
    sheet = Sheet(monkeypatch, tmp_path)
    sheet.build("clause-none")
    code, out, err = sheet.run(
        "retrieval-sheet", "case-01", "--allow-evict", "--variant", "clause-none",
        "--ef-search", ef_search,
    )  # fmt: skip
    assert code != 0
    assert out == ""
    assert "ef_search" in err
    texts = {q.text for q in all_queries()}
    (query_embedder,) = [e for e in sheet.embedders if e.placement == "cpu"]
    assert not {t for _, batch in query_embedder.calls for t in batch} & texts
    assert sheet.run_dirs() == []


def test_the_sheet_embeds_on_the_query_placement_only(monkeypatch, tmp_path):
    sheet = Sheet(monkeypatch, tmp_path)
    sheet.build("clause-none")
    before = len(sheet.embedders)
    code, _, err = sheet.run(
        "retrieval-sheet", "case-01", "--allow-evict", "--variant", "clause-none",
        "--set", "deviation",
    )  # fmt: skip
    assert code == 0, err
    opened = sheet.embedders[before:]
    assert [e.placement for e in opened] == [sheet.settings.embed_query_placement]
    assert opened[0].closed
