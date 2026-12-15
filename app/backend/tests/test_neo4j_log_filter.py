"""D102: the ``neo4j`` logger family's DEBUG records are dropped whatever the level is set to.

The Neo4j driver logs every Bolt ``C: RUN`` with its parameters at DEBUG on ``neo4j.io``, and
the case store passes case quotes as parameters (the IN9 leak). ``startup()`` pins the family
at INFO; the filter holds also when something sets a DEBUG level afterwards: a ``dictConfig``,
uvicorn's log level, a ``setLevel`` on a child, a handler on a child, a child made later.
"""

import logging
import logging.config

import pytest
from neo4j._sync.io._bolt import _bolt5

from hugin.core.config import Settings
from hugin.core.startup import (
    NEO4J_LOGGERS,
    DropNeo4jDebug,
    in_neo4j_family,
    install_neo4j_debug_filter,
    startup,
)

pytestmark = pytest.mark.unit


class Capture(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append(record)

    def messages(self):
        return [r.getMessage() for r in self.records]


@pytest.fixture
def root(monkeypatch, egress_hook):
    """The root logger at DEBUG with one capturing handler, the family's levels, handlers and
    filters restored afterwards; ``startup()`` run (``egress_hook`` puts the guard back)."""
    handler = Capture()
    root = logging.getLogger()
    monkeypatch.setattr(root, "level", logging.DEBUG)
    monkeypatch.setattr(root, "handlers", [handler])
    for name in (*NEO4J_LOGGERS, "neo4j.later", "neo4jx", "other.lib"):
        logger = logging.getLogger(name)
        monkeypatch.setattr(logger, "level", logging.NOTSET)
        monkeypatch.setattr(logger, "handlers", list(logger.handlers))
        monkeypatch.setattr(logger, "filters", list(logger.filters))
    startup(Settings(_env_file=None))
    return handler


def test_debug_of_the_family_is_dropped_when_a_child_is_set_to_debug(root):
    logging.getLogger("neo4j.io").setLevel(logging.DEBUG)
    logging.getLogger("neo4j.io").debug("C: RUN with parameters")
    logging.getLogger("neo4j.io").info("kept")
    assert root.messages() == ["kept"]


def test_debug_is_dropped_after_a_dict_config_sets_the_family_to_debug(root):
    logging.config.dictConfig(
        {
            "version": 1,
            "incremental": False,
            "disable_existing_loggers": False,
            "loggers": {"neo4j": {"level": "DEBUG"}, "neo4j.io": {"level": "DEBUG"}},
        }
    )
    assert logging.getLogger("neo4j").level == logging.DEBUG
    logging.getLogger("neo4j.io").debug("C: RUN with parameters")
    logging.getLogger("neo4j").debug("pool debug")
    assert root.messages() == []


def test_debug_is_dropped_by_a_handler_put_on_a_child_directly(root):
    own = Capture()
    child = logging.getLogger("neo4j.io")
    child.setLevel(logging.DEBUG)
    child.addHandler(own)
    child.debug("C: RUN with parameters")
    assert own.messages() == []
    assert root.messages() == []


def test_debug_of_a_child_made_later_is_dropped_by_the_root_handlers(root):
    later = logging.getLogger("neo4j.later")
    later.setLevel(logging.DEBUG)
    later.debug("C: RUN with parameters")
    later.warning("kept")
    assert root.messages() == ["kept"]


def test_the_drivers_bolt_logger_carries_the_filter(root):
    assert any(isinstance(f, DropNeo4jDebug) for f in _bolt5.log.filters)


def test_other_loggers_keep_their_debug(root):
    logging.getLogger("other.lib").debug("kept 1")
    logging.getLogger("neo4jx").debug("kept 2")
    assert root.messages() == ["kept 1", "kept 2"]


def test_installing_twice_adds_one_filter(root):
    install_neo4j_debug_filter()
    install_neo4j_debug_filter()
    for name in NEO4J_LOGGERS:
        assert sum(isinstance(f, DropNeo4jDebug) for f in logging.getLogger(name).filters) == 1
    assert sum(isinstance(f, DropNeo4jDebug) for f in root.filters) == 1


def test_a_handler_given_later_gets_the_filter(root):
    extra = Capture()
    install_neo4j_debug_filter(extra)
    record = logging.LogRecord("neo4j.io", logging.DEBUG, __file__, 1, "C: RUN", None, None)
    assert extra.filter(record) is False


@pytest.mark.parametrize(
    ("name", "inside"),
    [
        ("neo4j", True),
        ("neo4j.io", True),
        ("neo4j.a.b", True),
        ("neo4jx", False),
        ("x.neo4j", False),
    ],
)
def test_the_family_is_neo4j_and_its_children(name, inside):
    assert in_neo4j_family(name) is inside


def test_the_api_command_configures_logging_before_startup_so_its_handler_is_filtered(
    monkeypatch, egress_hook
):
    """``hugin.__main__.main`` configures the root handler, then runs ``startup()``: the
    handler uvicorn's lines go through (log_config=None) carries the filter."""
    from hugin import __main__ as cli  # noqa: PLC0415

    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    monkeypatch.setattr(root, "level", root.level)
    monkeypatch.setattr(cli, "_run", lambda _args, _settings: 0)
    monkeypatch.setattr(cli, "startup", lambda: startup(Settings(_env_file=None)))
    assert cli.main(["api", "--run", "20261114T040000Z-abc123"]) == 0
    assert root.handlers
    assert all(any(isinstance(f, DropNeo4jDebug) for f in h.filters) for h in root.handlers)


@pytest.fixture
def logger_class():
    """The logger class and the manager's cache restored after a test that sets it."""
    before = logging.getLoggerClass()
    yield
    logging.setLoggerClass(before)


def test_installing_twice_wraps_the_logger_class_once(root):
    first = logging.getLoggerClass()
    install_neo4j_debug_filter()
    assert logging.getLoggerClass() is first
    base = first.__mro__[1]
    assert not getattr(base, "_hugin_filters_neo4j_family", False) or base is not first


def test_a_custom_logger_class_set_by_a_library_stays_the_base(root, logger_class):
    class Custom(logging.Logger):
        pass

    logging.setLoggerClass(Custom)
    install_neo4j_debug_filter()
    assert issubclass(logging.getLoggerClass(), Custom)
    name = "neo4j.custom_base_check"
    logging.Logger.manager.loggerDict.pop(name, None)
    made = logging.getLogger(name)
    try:
        assert isinstance(made, Custom)
        assert any(isinstance(f, DropNeo4jDebug) for f in made.filters)
    finally:
        logging.Logger.manager.loggerDict.pop(name, None)


def test_a_logger_outside_the_family_made_later_gets_no_filter(root):
    name = "other.lib.made_later_unfiltered"
    try:
        assert logging.getLogger(name).filters == []
        assert logging.getLogger("neo4jx.made_later").filters == []
    finally:
        for n in (name, "neo4jx.made_later"):
            logging.Logger.manager.loggerDict.pop(n, None)
