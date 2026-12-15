"""The case explorer's read-only API (plan items 3.1 and 3.2, early slice; step EX-API).

One case, its sources, the facts of its answer key with their citations, and for a fact the
top-k procedure clauses of a stored retrieval sheet run with the key's gold clause marked.
The facts come from the key, not from a model, and every response says so. Started by
``python -m hugin api`` (``hugin.api.serve``); in the network jail through
``scripts/explorer-api.sh``, behind a bridge from a unix socket of the user's on the host
(``deploy/devbox/README.md``).

- ``hugin.api.run``: the stored run (manifest and rows) read back.
- ``hugin.api.freshness``: when a run is fresh enough to serve (user decision D110).
- ``hugin.api.data``: everything the API serves, read and cross-checked before it listens.
- ``hugin.api.models``: the response models.
- ``hugin.api.app``: the FastAPI app, GET routes only.
- ``hugin.api.serve``: the command.
"""
