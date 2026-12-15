"""The graph store: Neo4j Community behind the hugin_poc cut (package 1.3a).

- ``settings``, ``smoke``, ``admin``: where the store is, how to log in, and how to tell that
  the running store is the one the deployment configured. Connection details come from the
  secret source (``NEO4J_URI``, ``NEO4J_PASSWORD`` in ``app/backend/.env``), never from code.
- ``mapping``: the case model as nodes and edges and back (``to_graph``, ``from_graph``,
  mapping ``graph-store-v1``), pure and testable without a server.
- ``store``: ``CaseStore``, which writes a case in one transaction and reads it back.
"""

from hugin.graph.mapping import (
    MAPPING_VERSION,
    CaseGraph,
    GraphEdge,
    GraphMappingError,
    GraphNode,
    from_graph,
    to_graph,
)
from hugin.graph.settings import (
    AUTH_NAME,
    DEFAULT_URI,
    NEO4J_USER,
    URI_NAME,
    GraphConfigError,
    GraphSettings,
    parse_uri,
)
from hugin.graph.smoke import REQUIRED_SETTINGS, GraphCheckError, StoreReport, smoke_check
from hugin.graph.store import (
    CaseExistsError,
    CaseNotFoundError,
    CaseStore,
    GraphStoreError,
)

__all__ = [
    "AUTH_NAME",
    "DEFAULT_URI",
    "MAPPING_VERSION",
    "NEO4J_USER",
    "REQUIRED_SETTINGS",
    "URI_NAME",
    "CaseExistsError",
    "CaseGraph",
    "CaseNotFoundError",
    "CaseStore",
    "GraphCheckError",
    "GraphConfigError",
    "GraphEdge",
    "GraphMappingError",
    "GraphNode",
    "GraphSettings",
    "GraphStoreError",
    "StoreReport",
    "from_graph",
    "parse_uri",
    "smoke_check",
    "to_graph",
]
