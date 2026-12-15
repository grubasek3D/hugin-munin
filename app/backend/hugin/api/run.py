"""A stored run of the retrieval sheet (``python -m hugin retrieval-sheet``), read back for the
explorer: its manifest and the rows of its ``fact`` query set.

The sheet writes ``var/retrieval/<run_id>/`` (``hugin.retrieval.sheet_report.write_run``):
``manifest.json`` (what made the numbers, the agreement check of every index included),
``results.jsonl`` (one row per query, index and search) and ``summary.json``. This module reads
the first two and validates the parts the explorer uses; any other field is ignored. Nothing
here calls a model or the store.

The run directory is under ``var/``, which the jailed app may write, so it is read as
untrusted input: the run id must be a plain name of the sheet's form, each file is opened
without following a symbolic link, its size is capped, and errors name the file and the
field, never a value.
"""

import errno
import json
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Final, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from hugin.retrieval.sheet_report import MANIFEST_NAME, RESULTS_NAME

# <UTC time>-<6 hex digits>, as hugin.retrieval.commands names a run.
RUN_ID_PATTERN: Final = r"^[0-9]{8}T[0-9]{6}Z-[0-9a-f]{6}$"
# Case 1's run: a 45 KB manifest and 1.3 MB of results; the caps stop a runaway file.
MAX_MANIFEST_BYTES: Final = 1024 * 1024
MAX_RESULTS_BYTES: Final = 64 * 1024 * 1024
_HEX64 = r"^[0-9a-f]{64}$"


class RunReadError(Exception):
    """The stored run cannot be read. The message names the file and field, never a value."""


class _RunPart(BaseModel):
    # The sheet writes more than the explorer reads: other fields are ignored, not refused.
    model_config = ConfigDict(frozen=True, extra="ignore", hide_input_in_errors=True)


class RunKey(_RunPart):
    path: str
    sha256: str = Field(pattern=_HEX64)


class RunCase(_RunPart):
    case_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")
    data_origin: str
    key: RunKey


class RunCorpus(_RunPart):
    path: str
    sha256: str = Field(pattern=_HEX64)


class RunEngine(_RunPart):
    served_name: str
    build: str | None = None


class RunEmbedder(_RunPart):
    embedder_id: str
    compat_hash: str = Field(pattern=_HEX64)
    config_version: str
    query_placement: Literal["cpu", "gpu"]
    query_prefix: str
    query_engine: RunEngine


class RunIndex(_RunPart):
    variant: str
    index_id: UUID
    build_placement: Literal["cpu", "gpu"]
    n_chunks: int | None = None


class RunAgreement(_RunPart):
    """One index's CPU/GPU agreement check, as the sheet recorded it before its queries."""

    index_id: UUID
    build_placement: Literal["cpu", "gpu"]
    check_placement: Literal["cpu", "gpu"]
    min_cosine: float
    level: float
    passed: bool


class RunSearch(_RunPart):
    search: Literal["exact", "hnsw"]
    ef_search: int | None = None


class RunQuerySet(_RunPart):
    n: int = Field(ge=0)
    source: str
    author: str | None = None


class RunManifest(_RunPart):
    run_id: str = Field(pattern=RUN_ID_PATTERN)
    created_at: datetime
    command: str
    case: RunCase
    corpus: RunCorpus
    embedder: RunEmbedder
    indexes: tuple[RunIndex, ...] = Field(min_length=1)
    searches: tuple[RunSearch, ...] = Field(min_length=1)
    ks: tuple[int, ...]
    agreement: tuple[RunAgreement, ...]
    query_sets: Mapping[str, RunQuerySet]

    @model_validator(mode="after")
    def _distinct(self) -> "RunManifest":
        variants = [index.variant for index in self.indexes]
        ids = [index.index_id for index in self.indexes]
        if len(set(variants)) != len(variants) or len(set(ids)) != len(ids):
            raise ValueError("an index or a variant is listed twice")
        return self


class RunHit(_RunPart):
    """One ranked chunk: its document, its number in the index and the clauses it hits."""

    doc_code: str
    chunk_no: int = Field(ge=0)
    clause_ids: tuple[str, ...]
    distance: float


class RunRanks(_RunPart):
    chunk_rank: int | None = None
    clause_rank: int | None = None


class RunGold(_RunPart):
    strict: tuple[str, ...]


class RunRow(_RunPart):
    """One query searched in one index (a row of ``results.jsonl``)."""

    run_id: str
    query_id: str
    query_set: Literal["fact", "deviation", "paraphrase"]
    variant: str
    index_id: UUID
    search: Literal["exact", "hnsw"]
    ef_search: int | None = None
    depth: int = Field(ge=1)
    gold: RunGold
    ranks: Mapping[str, RunRanks | None]
    top: tuple[RunHit, ...]


@dataclass(frozen=True, slots=True)
class StoredRun:
    """The manifest of a run and its ``fact`` rows by (query id, variant, search, ef_search)."""

    manifest: RunManifest
    fact_rows: Mapping[tuple[str, str, str, int | None], RunRow]

    @property
    def run_id(self) -> str:
        return self.manifest.run_id


def run_dir(runs_dir: Path, run_id: str) -> Path:
    """``<runs_dir>/<run_id>``; refuses a run id that is not of the sheet's form."""
    if not re.fullmatch(RUN_ID_PATTERN, run_id):
        raise RunReadError("a run id is <UTC time>-<6 hex digits>, as the sheet names it")
    return runs_dir / run_id


def read_manifest(runs_dir: Path, run_id: str) -> RunManifest:
    """The validated manifest of ``run_id``; ``RunReadError`` when it is missing or bad."""
    path = run_dir(runs_dir, run_id) / MANIFEST_NAME
    where = f"{run_id}/{MANIFEST_NAME}"
    data = _json(_read(path, where, MAX_MANIFEST_BYTES), where)
    try:
        manifest = RunManifest.model_validate(data)
    except ValidationError as exc:
        raise RunReadError(f"{where}: {_fields(exc)}") from exc
    if manifest.run_id != run_id:
        raise RunReadError(f"{where}: its run_id is not {run_id}")
    return manifest


def read_run(runs_dir: Path, run_id: str, manifest: RunManifest | None = None) -> StoredRun:
    """The manifest and the ``fact`` rows of ``run_id``. Refuses a row of another run, of an
    index or a search the manifest does not list, and a row given twice. ``manifest``: the
    one the caller read and checked already, which the rows are checked against and the
    result holds; read from the file only when it is not given (review F6, 2026-11-17: a
    second read could serve a file changed after the freshness check)."""
    if manifest is None:
        manifest = read_manifest(runs_dir, run_id)
    elif manifest.run_id != run_id:
        raise RunReadError(f"{run_id}/{MANIFEST_NAME}: its run_id is not {run_id}")
    where = f"{run_id}/{RESULTS_NAME}"
    raw = _read(run_dir(runs_dir, run_id) / RESULTS_NAME, where, MAX_RESULTS_BYTES)
    indexes = {index.variant: index.index_id for index in manifest.indexes}
    searches = {(search.search, search.ef_search) for search in manifest.searches}
    rows: dict[tuple[str, str, str, int | None], RunRow] = {}
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise RunReadError(f"{where}: not UTF-8") from exc
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        data = _json(line.encode(), f"{where} line {number}")
        if not isinstance(data, dict) or data.get("query_set") != "fact":
            continue
        try:
            row = RunRow.model_validate(data)
        except ValidationError as exc:
            raise RunReadError(f"{where} line {number}: {_fields(exc)}") from exc
        if row.run_id != run_id:
            raise RunReadError(f"{where} line {number}: a row of another run")
        if indexes.get(row.variant) != row.index_id:
            raise RunReadError(f"{where} line {number}: an index the manifest does not list")
        if (row.search, row.ef_search) not in searches:
            raise RunReadError(f"{where} line {number}: a search the manifest does not list")
        key = (row.query_id, row.variant, row.search, row.ef_search)
        if key in rows:
            raise RunReadError(f"{where} line {number}: {row.query_id} given twice")
        rows[key] = row
    return StoredRun(manifest, rows)


def _json(raw: bytes, where: str) -> Any:  # noqa: ANN401 (JSON of any shape, validated next)
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        # The parser's message may quote the file; its class is enough.
        raise RunReadError(f"{where}: not UTF-8 JSON ({type(exc).__name__})") from exc


def _fields(exc: ValidationError) -> str:
    places = sorted(
        {".".join(str(part) for part in error["loc"]) or "(top)" for error in exc.errors()}
    )
    return f"invalid field(s): {', '.join(places[:5])}"


def _read(path: Path, where: str, limit: int) -> bytes:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as exc:
        reason = "a symbolic link" if exc.errno == errno.ELOOP else exc.strerror
        raise RunReadError(f"{where}: {reason or 'cannot be opened'}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise RunReadError(f"{where}: not a regular file")
        parts: list[bytes] = []
        size = 0
        while part := os.read(fd, 64 * 1024):
            size += len(part)
            if size > limit:
                raise RunReadError(f"{where}: larger than {limit} bytes")
            parts.append(part)
    finally:
        os.close(fd)
    return b"".join(parts)
