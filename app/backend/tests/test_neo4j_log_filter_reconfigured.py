"""D102 beyond what ``test_neo4j_log_filter.py`` pins: every logger the installed driver makes,
and logging configured again after ``startup()``.

The first test imports every module of the driver and reads the logger names it made; each
one, set to DEBUG with a handler of its own and with a new root handler that ``startup()`` never
saw, must drop its DEBUG records. The second puts a new root handler in place after
``startup()`` (a ``basicConfig(force=True)`` or a ``dictConfig``) and logs at DEBUG on a
``neo4j`` child made only afterwards.
"""

import importlib
import logging
import logging.config
import pkgutil

import neo4j
import pytest

from hugin.core.config import Settings
from hugin.core.startup import in_neo4j_family, startup

pytestmark = pytest.mark.unit


class Capture(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


@pytest.fixture
def started(monkeypatch, egress_hook):
    root = logging.getLogger()
    monkeypatch.setattr(root, "level", logging.WARNING)
    monkeypatch.setattr(root, "handlers", [])
    for name in list(logging.Logger.manager.loggerDict):
        if in_neo4j_family(name):
            logger = logging.getLogger(name)
            monkeypatch.setattr(logger, "level", logging.NOTSET)
            monkeypatch.setattr(logger, "handlers", [])
            monkeypatch.setattr(logger, "filters", list(logger.filters))
    startup(Settings(_env_file=None))
    return root


def _every_driver_module():
    for module in pkgutil.walk_packages(neo4j.__path__, "neo4j."):
        try:
            importlib.import_module(module.name)
        except Exception:  # noqa: S112 (an optional extra of the driver may be absent)
            continue


def test_every_logger_the_driver_makes_drops_its_debug_after_a_reconfiguration(started):
    _every_driver_module()
    names = sorted(n for n in logging.Logger.manager.loggerDict if in_neo4j_family(n))
    assert {"neo4j.io", "neo4j.pool"} <= set(names)
    # Logging configured again after startup: a new root handler without the filter.
    fresh = Capture()
    logging.basicConfig(level=logging.DEBUG, handlers=[fresh], force=True)
    for name in names:
        logger = logging.getLogger(name)
        own = Capture()
        logger.setLevel(logging.DEBUG)
        logger.addHandler(own)
        logger.debug("C: RUN with a case quote")
        assert own.messages == [], name
    assert fresh.messages == []


def test_debug_of_a_child_made_after_the_reconfiguration_is_dropped(started, monkeypatch):
    # The logger is made by the config below; its level goes back to NOTSET afterwards.
    monkeypatch.setattr(logging.getLogger("neo4j.bolt.made_later"), "level", logging.NOTSET)
    fresh = Capture()
    logging.basicConfig(level=logging.DEBUG, handlers=[fresh], force=True)
    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "handlers": {"h": {"class": "logging.NullHandler"}},
            "loggers": {"neo4j.bolt.made_later": {"level": "DEBUG"}},
        }
    )
    logging.getLogger("neo4j.bolt.made_later").debug("C: RUN with a case quote")
    logging.getLogger("neo4j.bolt.made_later").info("kept")
    assert fresh.messages == ["kept"]
