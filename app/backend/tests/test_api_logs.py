"""The explorer's own log lines carry no case text (``error-handling.md``, ``security.md``).

A real server runs on a unix socket; a user asks for every fact, every cited fragment, the
clauses and some bad requests; every record every logger emitted at INFO and above (uvicorn's
access lines included) is scanned for the key's quotes, the facts' statements, the canary
placeholders and markers. The access line holds the method, the path and the status, ids and
offsets only.
"""

import logging

import pytest
from fastapi.testclient import TestClient

from hugin.api.app import create_app
from hugin.api.data import load_explorer
from tests.api_live import Records, raw_get, serving
from tests.api_runs import CASE_ID, RUN_ID, build_run, ready_of, settings, write_run

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    runs = tmp_path_factory.mktemp("runs")
    manifest, rows = build_run()
    write_run(runs, manifest, rows)
    return load_explorer(settings(runs), RUN_ID, lambda _id: ready_of(manifest))


def test_no_log_line_holds_case_text_after_a_session(data, tmp_path, monkeypatch):
    sink = Records()
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [sink])
    monkeypatch.setattr(root, "level", logging.INFO)
    facts = TestClient(create_app(data), base_url="http://127.0.0.1").get(
        f"/api/cases/{CASE_ID}/facts"
    )
    facts = facts.json()["facts"]
    quotes = {c["quote"] for f in facts for c in f["citations"] if len(c["quote"]) >= 8}
    statements = {f["statement_pl"] for f in facts}
    assert len(quotes) > 50
    assert len(statements) > 30

    with serving(create_app(data), tmp_path) as sock:
        base = f"/api/cases/{CASE_ID}"
        for fact in facts:
            status, _ = raw_get(sock, f"{base}/facts/{fact['fact_id']}".encode())
            assert status == 200
            status, _ = raw_get(sock, f"{base}/facts/{fact['fact_id']}/clauses?k=3".encode())
            assert status == 200
            for c in fact["citations"][:2]:
                target = (
                    f"{base}/sources/{c['source_id']}/text"
                    f"?start={c['char_start']}&end={c['char_end']}"
                )
                assert raw_get(sock, target.encode())[0] == 200
        raw_get(sock, f"{base}/sources/s01/text?start=9&end=1".encode())
        raw_get(sock, b"/api/cases/nope")
        raw_get(sock, f"{base}/facts".encode(), method=b"POST")
        raw_get(sock, b"/api/health", host=b"evil.example")
    log = sink.text()
    assert "GET" in log  # the access lines were captured
    assert "/facts/f." in log
    for text in (*quotes, *statements):
        assert text not in log
    assert "HM-CANARY-" not in log
    assert "${" not in log
    for record in sink.records:
        assert record.levelno >= logging.INFO or record.name.startswith("uvicorn")
