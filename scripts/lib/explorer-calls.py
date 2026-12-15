"""Make the explorer page's own calls for every fact of the served case, on the live API.

    python3 -I scripts/lib/explorer-calls.py BASE_URL CASE_ID [UNIX_SOCKET]

With UNIX_SOCKET every call goes through that socket (the way in of ``hugin-jail --serve``,
user decision D134) and names BASE_URL's host and port as host, as Brave behind
scripts/explorer-view.sh's bridge does.

For each citation of each key fact, the fragment call the page makes (``start``, ``end``,
``context=300``) must mark exactly the citation's quote (offsets in code points: Python's string
indices, as the API's). For each fact with a gold clause, the clause call the page makes for each
variant of the run (exact search, ``k`` = the run's ``max_k``) must give ``k`` hits and the key's
gold ids. Prints counts and fact ids only, never case text. Exit 0 when every call passed, 1
otherwise. Standard library only; used by scripts/check-explorer-api.sh.
"""

import json
import socket
import sys
from http import HTTPStatus
from http.client import HTTPConnection
from typing import Any
from urllib.parse import quote, urlencode, urlsplit

CONTEXT = 300  # FRAGMENT_CONTEXT in app/frontend/src/app/explorer-api.ts
TIMEOUT = 10
UNIX_SOCKET: str | None = None


class UnixConnection(HTTPConnection):
    """HTTP over a unix socket; the host and port are sent in the Host header only."""

    def __init__(self, path: str, host: str) -> None:
        super().__init__(host, timeout=TIMEOUT)
        self.unix_path = path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(TIMEOUT)
        sock.connect(self.unix_path)
        self.sock = sock


def get(url: str) -> dict[str, Any]:
    parts = urlsplit(url)
    target = f"{parts.path}?{parts.query}" if parts.query else parts.path
    if UNIX_SOCKET is None:
        connection = HTTPConnection(parts.netloc, timeout=TIMEOUT)
    else:
        connection = UnixConnection(UNIX_SOCKET, parts.netloc)
    try:
        connection.request("GET", target)
        response = connection.getresponse()
        if response.status != HTTPStatus.OK:
            raise RuntimeError(f"GET {parts.path}: HTTP {response.status}")
        body: dict[str, Any] = json.load(response)
    finally:
        connection.close()
    return body


def main(base: str, case_id: str) -> int:
    case = f"{base}/api/cases/{quote(case_id)}"
    facts = get(f"{case}/facts")["facts"]
    run = get(f"{case}/retrieval")
    k = run["max_k"]
    fragments = rankings = 0
    failed: list[str] = []
    for fact in facts:
        fact_id = fact["fact_id"]
        for citation in fact["citations"]:
            params = urlencode(
                {"start": citation["char_start"], "end": citation["char_end"], "context": CONTEXT}
            )
            text = get(f"{case}/sources/{quote(citation['source_id'])}/text?{params}")
            span = text["highlight"]
            start = span["char_start"] - text["fragment_start"]
            end = span["char_end"] - text["fragment_start"]
            if text["text"][start:end] != citation["quote"]:
                failed.append(f"{fact_id} {citation['source_id']}: the mark is not the quote")
            fragments += 1
        if not fact["clause_refs"]:
            continue
        for variant in run["variants"]:
            params = urlencode({"variant": variant, "search": "exact", "k": k})
            clauses = get(f"{case}/facts/{quote(fact_id)}/clauses?{params}")
            if len(clauses["hits"]) != k or clauses["gold_clause_ids"] != fact["clause_refs"]:
                failed.append(f"{fact_id} {variant}: not {k} hits with the key's gold")
            rankings += 1
    print(f"facts {len(facts)} fragments {fragments} rankings {rankings} k {k}")
    for line in failed:
        print(f"problem {line}")
    return 1 if failed or not fragments or not rankings else 0


if __name__ == "__main__":
    arguments = sys.argv[1:]
    if len(arguments) not in (2, 3):
        print("usage: explorer-calls.py BASE_URL CASE_ID [UNIX_SOCKET]", file=sys.stderr)
        sys.exit(64)
    if arguments[2:]:
        UNIX_SOCKET = arguments[2]
    sys.exit(main(arguments[0], arguments[1]))
