"""The startup sequence every entry path runs first: CLI from 0.3, API from phase 3."""

import logging
from typing import Final

from hugin.core.config import Settings
from hugin.core.egress import (
    enforce_no_external_tracing,
    install_egress_guard,
    require_no_network,
)

# The Neo4j driver logs every Bolt "C: RUN" with its parameters at DEBUG
# (neo4j/_sync/io/_bolt/_bolt5.py, driver 6.4.1), and the case store passes the case's
# quotes as parameters. Pinning the family at INFO keeps case text out of any DEBUG
# configuration of the app (decision P32, option a); INFO, not WARNING, keeps the
# driver's own warnings and notices. Children such as neo4j.io inherit the level.
# Reverting is deleting the call in startup().
_NEO4J_LOGGER = "neo4j"
# The driver's own loggers (driver 6.4.1: neo4j/_sync/io, _async/io, _work, _auth_management,
# _api), made here before the driver is imported so that each one gets the filter below.
NEO4J_LOGGERS: Final = (
    "neo4j",
    "neo4j.io",
    "neo4j.pool",
    "neo4j.session",
    "neo4j.notifications",
    "neo4j.auth_management",
)


def pin_neo4j_log_level() -> None:
    """Set the ``neo4j`` logger family to INFO; safe to call more than once."""
    logging.getLogger(_NEO4J_LOGGER).setLevel(logging.INFO)


def in_neo4j_family(name: str) -> bool:
    """Whether a logger name is ``neo4j`` or one of its children."""
    return name == _NEO4J_LOGGER or name.startswith(f"{_NEO4J_LOGGER}.")


class DropNeo4jDebug(logging.Filter):
    """Drops every record of the ``neo4j`` family at DEBUG or below; keeps everything else.

    The level pin above holds until something configures logging again (a ``dictConfig``,
    uvicorn's ``--log-level debug``, a ``setLevel`` on ``neo4j.io``); this filter holds
    whatever the level is set to (user decision D102, 2026-11-13).
    """

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno > logging.DEBUG or not in_neo4j_family(record.name)


_DROP_NEO4J_DEBUG: Final = DropNeo4jDebug()


_FILTERS_ITS_FAMILY: Final = "_hugin_filters_neo4j_family"


def _with_family_filter(base: type[logging.Logger]) -> type[logging.Logger]:
    """A subclass of ``base`` whose ``neo4j`` family loggers carry the filter from birth."""

    class FamilyFilteringLogger(base):  # type: ignore[valid-type, misc]
        def __init__(self, name: str, level: int | str = logging.NOTSET) -> None:
            super().__init__(name, level)
            if in_neo4j_family(name):
                self.addFilter(_DROP_NEO4J_DEBUG)

    setattr(FamilyFilteringLogger, _FILTERS_ITS_FAMILY, True)
    return FamilyFilteringLogger


def install_neo4j_debug_filter(*handlers: logging.Handler) -> None:
    """Make every logger of the ``neo4j`` family carry the one ``DropNeo4jDebug`` filter,
    those that exist now (``NEO4J_LOGGERS`` made first) and those made later; also put it
    on the root logger's handlers and on ``handlers``. Safe to call more than once.

    A logger's filter runs in ``Logger.handle`` before any handler of the chain, so a
    record is dropped at its own logger: a handler put on ``neo4j.io`` directly, or a new
    root handler from a later ``basicConfig(force=True)`` or ``dictConfig``, never sees it.
    For loggers made later the current logger class (``logging.getLoggerClass()``, a custom
    one set by another library stays the base) is wrapped once in a subclass that adds the
    filter by name; the wrapper marks itself, so a second call does not wrap again.
    The handler filters are a second line only: they catch a ``neo4j`` logger made by a
    logger class that someone sets after this call, replacing the wrapper.
    """
    manager = logging.Logger.manager
    known = {name for name in manager.loggerDict if in_neo4j_family(name)}
    current = logging.getLoggerClass()
    if not getattr(current, _FILTERS_ITS_FAMILY, False):
        logging.setLoggerClass(_with_family_filter(current))
    for name in sorted(known.union(NEO4J_LOGGERS)):
        logging.getLogger(name).addFilter(_DROP_NEO4J_DEBUG)
    for handler in (*logging.getLogger().handlers, *handlers):
        handler.addFilter(_DROP_NEO4J_DEBUG)


def startup(settings: Settings | None = None) -> Settings:
    """Load settings, check the jail if required, pin tracing off and the driver log level,
    drop the driver's DEBUG records, enforce the egress allow-list; return the settings."""
    active = settings if settings is not None else Settings()
    if active.require_no_network:
        require_no_network()
    enforce_no_external_tracing(allow_tracing=active.allow_tracing)
    pin_neo4j_log_level()
    install_neo4j_debug_filter()
    install_egress_guard(active.egress_allow, enforce=True)
    return active
