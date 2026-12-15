"""D110: the API makes no embedder or model call, at startup or on a request (offline).

Every way to open a connection is broken (sockets, name lookups); loading the explorer data
and every route of the API still answer. A request that tried a call would raise here.
"""

import socket

import pytest
from fastapi.testclient import TestClient

from hugin.api.app import create_app
from hugin.api.data import load_explorer
from tests.api_runs import CASE_ID, RUN_ID, build_run, ready_of, settings, write_run

pytestmark = pytest.mark.unit


class CalledError(AssertionError):
    """A network call was tried."""


def test_loading_and_every_route_make_no_network_call(tmp_path, monkeypatch):
    manifest, rows = build_run()
    write_run(tmp_path, manifest, rows)

    def refuse(*_args, **_kwargs):
        raise CalledError("a network call")

    for owner, name in [
        (socket.socket, "connect"),
        (socket.socket, "connect_ex"),
        (socket, "create_connection"),
        (socket, "getaddrinfo"),
        (socket, "gethostbyname"),
    ]:
        monkeypatch.setattr(owner, name, refuse)
    data = load_explorer(settings(tmp_path), RUN_ID, lambda _id: ready_of(manifest))
    client = TestClient(create_app(data), base_url="http://127.0.0.1")
    base = f"/api/cases/{CASE_ID}"
    for path in [
        "/api/health",
        "/api/cases",
        base,
        f"{base}/sources",
        f"{base}/sources/s01",
        f"{base}/sources/s01/text?start=5&end=50",
        f"{base}/facts",
        f"{base}/facts/f.009",
        f"{base}/facts/f.009/clauses?variant=fixed-64-16&search=hnsw&ef_search=10",
        f"{base}/retrieval",
    ]:
        assert client.get(path).status_code == 200, path
