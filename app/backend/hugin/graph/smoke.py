"""Is the store up, and is it the one we configured? A login and four reads, nothing else.

Used by ``scripts/neo4j-up.sh`` after each start (from the host) and by
``python -m hugin graph-ping`` (the app's own path, from the jail).
"""

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from neo4j import Driver, GraphDatabase
from neo4j.exceptions import AuthError, ServiceUnavailable, SessionExpired, TransientError

from hugin.graph.settings import NEO4J_USER, GraphSettings

# What the deployment switches off (deploy/devbox/neo4j.env), read back from the server:
# a misspelt variable would fail strict validation, a dropped one shows up here. The calls
# home, then the query log, which would hold case text: a write sends the case as a parameter.
REQUIRED_SETTINGS: Mapping[str, str] = {
    "server.http.enabled": "false",
    "server.https.enabled": "false",
    "dbms.usage_report.enabled": "false",
    "client.allow_telemetry": "false",
    "server.bolt.telemetry.enabled": "false",
    "db.logs.query.enabled": "OFF",
    "db.logs.query.parameter_logging_enabled": "false",
    "db.logs.query.transaction.enabled": "OFF",
}

_SETTINGS_QUERY = "SHOW SETTINGS YIELD name, value WHERE name IN $names RETURN name, value"
# 2026.x has a Fleet Manager that reports to Aura; 5.26 has none. Any such setting means
# another image than the pinned one.
_FLEET_QUERY = "SHOW SETTINGS YIELD name WHERE name CONTAINS 'fleet' RETURN name"
_COMPONENTS_QUERY = "CALL dbms.components() YIELD name, versions, edition RETURN *"
_RETRY_SECONDS = 1.0


class GraphCheckError(Exception):
    """The store could not be reached, refused the login, or is not as configured."""


@dataclass(frozen=True, slots=True)
class StoreReport:
    version: str
    edition: str
    settings: Mapping[str, str]
    fleet_settings: tuple[str, ...]

    def problems(self, version: str | None = None) -> list[str]:
        """What differs from the configuration; empty when the store is as it should be."""
        found = []
        if version is not None and self.version != version:
            found.append(f"version {self.version}, want {version}")
        if self.edition != "community":
            found.append(f"edition {self.edition}, want community")
        for name, want in REQUIRED_SETTINGS.items():
            have = self.settings.get(name)
            if have != want:
                found.append(f"{name} = {have}, want {want}")
        if self.fleet_settings:
            found.append(f"fleet settings present: {', '.join(self.fleet_settings)}")
        return found


def open_driver(settings: GraphSettings, *, connection_timeout: float = 5.0) -> Driver:
    """A driver for the store. Its in-band telemetry (which API a client uses, sent to the
    server) is off here as well as on the server."""
    return GraphDatabase.driver(
        settings.uri,
        auth=(NEO4J_USER, settings.password.get_secret_value()),
        telemetry_disabled=True,
        connection_timeout=connection_timeout,
    )


def read_report(driver: Driver) -> StoreReport:
    components, _, _ = driver.execute_query(_COMPONENTS_QUERY)
    kernel = [record for record in components if record["name"] == "Neo4j Kernel"]
    if len(kernel) != 1:
        raise GraphCheckError(f"dbms.components(): no single Neo4j Kernel in {components!r}")
    settings, _, _ = driver.execute_query(_SETTINGS_QUERY, names=list(REQUIRED_SETTINGS))
    fleet, _, _ = driver.execute_query(_FLEET_QUERY)
    return StoreReport(
        version=str(kernel[0]["versions"][0]),
        edition=str(kernel[0]["edition"]),
        settings={str(r["name"]): str(r["value"]) for r in settings},
        fleet_settings=tuple(sorted(str(r["name"]) for r in fleet)),
    )


def smoke_check(
    settings: GraphSettings,
    *,
    wait: float = 0.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> StoreReport:
    """Log in and read the report, retrying for up to ``wait`` seconds while the store is
    still starting. The Bolt port can answer before the system database is online, so a
    transient error (``DatabaseUnavailable``) is retried like a refused connection. A refused
    login is not retried: the data directory holds another password, which only
    ``ALTER CURRENT USER`` or a new data directory changes."""
    deadline = clock() + wait
    with open_driver(settings) as driver:
        while True:
            try:
                driver.verify_connectivity()
                return read_report(driver)
            except AuthError as exc:
                raise GraphCheckError(
                    f"the store refused the login for {NEO4J_USER}: its data directory "
                    f"was made with another password ({exc.code})"
                ) from exc
            except (ServiceUnavailable, SessionExpired, TransientError) as exc:
                if clock() >= deadline:
                    raise GraphCheckError(
                        f"no store at {settings.uri} after {wait:.0f} s: {exc}"
                    ) from exc
                sleep(_RETRY_SECONDS)
