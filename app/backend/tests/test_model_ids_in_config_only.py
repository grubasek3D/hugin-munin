"""Plans poc/03 and night-2026-12-12 step 2: the chat model's id is written in
``config/models.toml`` and nowhere else, the embedder's in ``config/embedders.toml``.

Changing the chat model is then a change of one value there, ``[roles] chat``; choosing the
embedder is one value too, ``[roles] retrieval``. The guard reads every registry id and served
name from the registries themselves, so it follows the next model without an edit. It looks in
the code, the tests, the scripts and the deployment files, and in the config files that must
not repeat a registry; docs, ``.ai/`` and ``var/`` may name an id as history.

One exception, for the embedder: ``VECTOR_TABLES`` in the retrieval store names each embedder's
vector table, the mirror of the migration that made it. A SQL identifier never comes from
configuration, so that line stays in code, and a switch of embedder is a migration and a line
there besides the role.
"""

from collections.abc import Iterable
from pathlib import Path

import pytest

from hugin.core.config import REPO_ROOT
from hugin.provider import EmbedderRegistry, Registry
from hugin.retrieval.store import VECTOR_TABLES

pytestmark = pytest.mark.unit

REGISTRY = REPO_ROOT / "config" / "models.toml"
EMBEDDER_REGISTRY = REPO_ROOT / "config" / "embedders.toml"
ROOTS = (
    REPO_ROOT / "app" / "backend" / "hugin",
    REPO_ROOT / "app" / "backend" / "tests",
    REPO_ROOT / "scripts",
    REPO_ROOT / "deploy",
)
FILES = (
    REPO_ROOT / "config" / "models.offline.toml",
    REPO_ROOT / "app" / "backend" / ".env.example",
)
EMBEDDER_FILES = (
    REPO_ROOT / "config" / "embedders.offline.toml",
    REPO_ROOT / "app" / "backend" / ".env.example",
)
STORE = REPO_ROOT / "app" / "backend" / "hugin" / "retrieval" / "store.py"
# (file, text on the line): a line of that file holding that text may name an embedder.
VECTOR_TABLE_LINES = ((STORE, "VectorTable("),)
SKIPPED_DIRECTORIES = {"__pycache__", "node_modules", ".venv", ".pytest_cache", ".mypy_cache"}


def registry_names(path: Path = REGISTRY) -> set[str]:
    """Every id and served name the registry holds."""
    names: set[str] = set()
    for entry in Registry.load(path).entries.values():
        names |= {entry.id, entry.served_name}
    return names


def embedder_names(path: Path = EMBEDDER_REGISTRY) -> set[str]:
    """Every embedder id and every placement's served name the embedder registry holds."""
    names: set[str] = set()
    for entry in EmbedderRegistry.load(path).entries.values():
        names |= {entry.id, *(where.served_name for where in entry.placements.values())}
    return names


def files_under(roots: Iterable[Path]) -> Iterable[Path]:
    for root in roots:
        for path in sorted(root.rglob("*")):
            if path.is_file() and not SKIPPED_DIRECTORIES & set(path.parts):
                yield path


def find_names(
    names: Iterable[str],
    roots: Iterable[Path],
    files: Iterable[Path] = (),
    allowed: Iterable[tuple[Path, str]] = (),
) -> list[str]:
    """``path:line`` for every line of the files that holds one of ``names``, except a line of
    a file in ``allowed`` that holds the text paired with it."""
    wanted = sorted(set(names))
    exceptions = list(allowed)
    hits: list[str] = []
    for path in [*files_under(roots), *files]:
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue  # a binary file or one that cannot be read holds no model name
        hits += [
            f"{path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path}:{number}"
            for number, line in enumerate(text.splitlines(), start=1)
            if any(name in line for name in wanted)
            and not any(path == where and mark in line for where, mark in exceptions)
        ]
    return hits


def test_the_registry_has_ids_to_guard():
    names = registry_names()
    assert names
    assert all(len(name) >= 8 for name in names), "a short id would match ordinary words"


def test_no_model_id_is_written_in_code_tests_scripts_or_deployment_files():
    hits = find_names(registry_names(), ROOTS, FILES)
    assert hits == [], "model ids belong in config/models.toml only; found in " + ", ".join(
        hits[:10]
    )


def test_the_embedder_registry_has_ids_to_guard():
    names = embedder_names()
    assert names
    assert all(len(name) >= 8 for name in names), "a short id would match ordinary words"


def test_no_embedder_id_is_written_in_code_tests_scripts_or_deployment_files():
    hits = find_names(embedder_names(), ROOTS, EMBEDDER_FILES, VECTOR_TABLE_LINES)
    assert hits == [], (
        "embedder ids belong in config/embedders.toml (and a vector table's line in"
        " VECTOR_TABLES) only; found in " + ", ".join(hits[:10])
    )


def test_the_store_names_an_embedder_only_on_its_vector_table_line():
    """The exception is as narrow as it reads: each id of ``VECTOR_TABLES`` is on one line of
    the store, and that line makes its ``VectorTable``."""
    lines = STORE.read_text(encoding="utf-8").splitlines()
    for embedder_id in VECTOR_TABLES:
        holding = [line for line in lines if f'"{embedder_id}"' in line]
        assert len(holding) == 1, embedder_id
        assert "VectorTable(" in holding[0]


def test_the_guard_reports_file_and_line_of_a_registry_id(tmp_path):
    registry = tmp_path / "models.toml"
    registry.write_text(
        """
[[models]]
id = "guard-model-one"
served_name = "guard-served-one"
endpoint = "http://127.0.0.1:8081/v1"
context_window = 4096
adapter = "openai_compat"
modes = ["chat"]
""",
        encoding="utf-8",
    )
    src = tmp_path / "src"
    src.mkdir()
    (src / "clean.py").write_text("MODEL = None\n", encoding="utf-8")
    (src / "dirty.py").write_text("x = 1\nMODEL = 'guard-model-one'\n", encoding="utf-8")
    (src / "served.sh").write_text("echo guard-served-one\n", encoding="utf-8")
    (src / "blob.bin").write_bytes(b"\xff\xfe guard-model-one")
    (src / "node_modules").mkdir()
    (src / "node_modules" / "skipped.js").write_text("guard-model-one\n", encoding="utf-8")
    extra = tmp_path / "extra.toml"
    extra.write_text("# a copy\nid = 'guard-model-one'\n", encoding="utf-8")

    hits = find_names(registry_names(registry), [src], [extra])

    assert hits == [f"{src / 'dirty.py'}:2", f"{src / 'served.sh'}:1", f"{extra}:2"]


def test_the_guard_reports_file_and_line_of_an_embedder_id_and_served_name(tmp_path):
    registry = tmp_path / "embedders.toml"
    registry.write_text(
        """
[[embedders]]
id = "guard-embedder-one"
revision = "owner/repo@1111111111111111111111111111111111111111"
file_sha256 = "2222222222222222222222222222222222222222222222222222222222222222"
quant = "Q8_0"
dimensions = 8
pooling = "last"
normalisation = "l2"
max_input_tokens = 512
file = "m.gguf"
adapter = "openai_compat_embeddings"

[embedders.placements.gpu]
served_name = "guard-preset-gpu"
endpoint = "http://127.0.0.1:8081/v1"
""",
        encoding="utf-8",
    )
    src = tmp_path / "src"
    src.mkdir()
    store = src / "store.py"
    store.write_text(
        'TABLES = {"guard-embedder-one": VectorTable("retrieval_vec_x", 8)}\n'
        'DEFAULT = "guard-embedder-one"\n',
        encoding="utf-8",
    )
    (src / "probe.sh").write_text("x=1\ny=2\nprobe guard-preset-gpu\n", encoding="utf-8")

    hits = find_names(embedder_names(registry), [src], allowed=[(store, "VectorTable(")])

    assert hits == [f"{src / 'probe.sh'}:3", f"{store}:2"]


def test_the_guard_passes_a_tree_that_names_no_model(tmp_path):
    (tmp_path / "a.py").write_text("print('hello')\n", encoding="utf-8")
    assert find_names(["guard-model-one"], [tmp_path]) == []
