"""A stored retrieval run written for the explorer's tests: case 1's key and procedures, the
offline embedder registry, two variants and two searches, made-up rankings.

The real runs live under ``var/retrieval/`` (gitignored, absent in a fresh clone), so the tests
write their own: the manifest has the fields and the shape the retrieval sheet writes
(``hugin.retrieval.sheet_report.build_manifest``), with the hashes of the files as they are
now, so the run is fresh against them; the rankings put each fact's first gold clause at rank 2
of the clause variant and leave the gold out of the fixed variant's top 5. Nothing here is
case text; the statements stay in the key.
"""

import json
from pathlib import Path
from typing import Any
from uuid import UUID

from hugin.api.freshness import ReadyIndex
from hugin.core.config import REPO_ROOT, Settings
from hugin.eval.key import read_key
from hugin.provider.embed_registry import EmbedderRegistry, compat_hash
from hugin.provider.registry import config_version
from hugin.retrieval.index import corpus_sha256
from hugin.retrieval.procedures import load_procedures

EXPLORER_RUN_FILE = REPO_ROOT / "testdata" / "retrieval" / "explorer-run.txt"
RUN_ID = "20261114T040000Z-abc123"
CASE_ID = "case-01"
OFFLINE_REGISTRY = REPO_ROOT / "config" / "embedders.offline.toml"
CLAUSE_INDEX = UUID("11111111-1111-4111-8111-111111111111")
FIXED_INDEX = UUID("22222222-2222-4222-8222-222222222222")


def explorer_run_id() -> str:
    """The id of the real retrieval run the explorer and its tests use (one line in
    ``testdata/retrieval/explorer-run.txt``; the run itself is under the gitignored ``var/``).
    After a new run of the sheet on case 1, change that one file."""
    return EXPLORER_RUN_FILE.read_text().strip()


INDEXES = (("clause-title_section", CLAUSE_INDEX), ("fixed-64-16", FIXED_INDEX))
SEARCHES = (("exact", None), ("hnsw", 10))
TOP = 5


def settings(runs_dir: Path, **extra: Any) -> Settings:
    """Settings for the tests: no .env, the offline embedder registry, ``runs_dir``."""
    return Settings(
        _env_file=None,
        embedder_registry_path=OFFLINE_REGISTRY,
        retrieval_runs_dir=runs_dir,
        **extra,
    )


def build_run() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The manifest and the ``fact`` rows of a fresh run of case 1 (plus one deviation row,
    which the explorer skips)."""
    registry = EmbedderRegistry.load(OFFLINE_REGISTRY)
    entry = registry.entry(registry.role("retrieval"))
    procedures = load_procedures(REPO_ROOT / "testdata" / "procedures")
    key = read_key(REPO_ROOT / "testdata" / "cases", CASE_ID)
    clause_ids = [clause.id for procedure in procedures for clause in procedure.clauses]
    manifest = {
        "run_id": RUN_ID,
        "created_at": "2026-11-14T04:00:00+00:00",
        "command": "python -m hugin retrieval-sheet",
        "case": {
            "case_id": CASE_ID,
            "data_origin": "synthetic",
            "key": {
                "path": "testdata/cases/case-01/key/key.yaml",
                "sha256": key.sha256,
                "key_format": 2,
                "author": key.author,
            },
        },
        "query_sets": {
            "fact": {"n": 0, "source": "statements of the answer key", "author": key.author},
        },
        "corpus": {"path": "testdata/procedures", "sha256": corpus_sha256(procedures)},
        "embedder": {
            "embedder_id": entry.id,
            "config_version": config_version(entry),
            "compat_hash": compat_hash(entry),
            "query_placement": "cpu",
            "query_prefix": entry.query_prefix,
            "query_engine": {"served_name": entry.placements["cpu"].served_name, "args": {}},
        },
        "indexes": [
            {
                "variant": variant,
                "index_id": str(index_id),
                "build_placement": "gpu",
                "n_chunks": 125,
            }
            for variant, index_id in INDEXES
        ],
        "searches": [{"search": search, "ef_search": ef} for search, ef in SEARCHES],
        "depth": {"exact": "every chunk of the index", "hnsw": 10},
        "ks": [1, 3, 5],
        "agreement": [
            {
                "index_id": str(index_id),
                "build_placement": "gpu",
                "check_placement": "cpu",
                "min_cosine": 0.9992,
                "level": 0.9987,
                "passed": True,
                "nearest_in_same_order": 4,
                "query_canaries": 4,
            }
            for _, index_id in INDEXES
        ],
    }
    rows = []
    facts = [fact for fact in key.facts if fact.clause_refs]
    manifest["query_sets"]["fact"]["n"] = len(facts)
    for fact in facts:
        others = [c for c in clause_ids if c not in fact.clause_refs]
        for variant, index_id in INDEXES:
            for search, ef in SEARCHES:
                if variant.startswith("clause"):
                    ranked = [[others[0]], [fact.clause_refs[0]], *([c] for c in others[1:4])]
                    ranks = {"chunk_rank": 2, "clause_rank": 2}
                else:
                    ranked = [others[i : i + 2] for i in range(0, 2 * TOP, 2)]
                    ranks = {"chunk_rank": None, "clause_rank": None}
                rows.append(
                    {
                        "run_id": RUN_ID,
                        "query_id": fact.id,
                        "query_set": "fact",
                        "kind": fact.kind,
                        "variant": variant,
                        "index_id": str(index_id),
                        "search": search,
                        "ef_search": ef,
                        "depth": 125 if search == "exact" else 10,
                        "gold": {"strict": list(fact.clause_refs)},
                        "ranks": {"strict": ranks, "no_st_pr_09": None},
                        "top": [
                            {
                                "doc_code": ids[0].rsplit(".", 2)[0],
                                "chunk_no": number,
                                "clause_ids": ids,
                                "distance": 0.3 + number / 100,
                            }
                            for number, ids in enumerate(ranked)
                        ],
                    }
                )
    rows.append({"run_id": RUN_ID, "query_id": "dev.001", "query_set": "deviation"})
    return manifest, rows


def write_run(
    runs_dir: Path, manifest: dict[str, Any], rows: list[dict[str, Any]], run_id: str = RUN_ID
) -> Path:
    directory = runs_dir / run_id
    directory.mkdir(parents=True)
    (directory / "manifest.json").write_text(json.dumps(manifest))
    (directory / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return directory


def ready_of(manifest: dict[str, Any]) -> list[ReadyIndex]:
    """The store's ready indexes as a fresh run expects them."""
    return [
        ReadyIndex(
            UUID(index["index_id"]),
            manifest["embedder"]["compat_hash"],
            manifest["corpus"]["sha256"],
        )
        for index in manifest["indexes"]
    ]
