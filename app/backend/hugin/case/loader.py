"""Load a case from ``testdata/cases/<case-id>/`` into the input schema.

The case directory holds ``manifest.yaml``, ``sources/`` and ``key/``. The loader opens the
case directory, the manifest, ``sources/`` and the files the manifest names under it, and
nothing else: it never lists a directory and never opens, lists or resolves anything under
``key/`` (V14). A key that leaks into the input would make every score meaningless.

Case files are untrusted input (.ai/rules/security.md): ``yaml.safe_load``, size limits per
file and per case, paths that cannot leave ``sources/`` (the schema refuses absolute paths
and ``..``; the loader opens each path component relative to its parent directory with
``O_NOFOLLOW``, so no symbolic link is followed and none can be swapped in between a check
and the open), no file with a second hard link, and errors that name the file or field,
never the text. Every failure is a ``CaseLoadError``.

Two limits remain: a bind mount under ``sources/`` cannot be told apart from a directory,
and the case directory itself may be reached through a link (``case_id`` is compared with
the name of the directory it resolves to).
"""

import errno
import logging
import os
import stat
from pathlib import Path, PurePosixPath

import yaml
from pydantic import ValidationError

from hugin.case.manifest import CaseInput, CaseManifest, oversized_sources
from hugin.case.text import TextError, placeholders_in, render_source

logger = logging.getLogger(__name__)

MANIFEST_NAME = "manifest.yaml"
SOURCES_DIR = "sources"
MAX_MANIFEST_BYTES = 256 * 1024
# One source file. A text document of the style sheet is well under 200 KB; the limit stops
# a runaway file, not a long chart.
MAX_SOURCE_BYTES = 1024 * 1024
# All the source files of one case together.
MAX_CASE_BYTES = 16 * 1024 * 1024

_READ_CHUNK = 64 * 1024


class CaseLoadError(Exception):
    """The case cannot be loaded. The message names the file or field, never case text."""


def load_case(
    case_dir: Path,
    *,
    max_source_bytes: int = MAX_SOURCE_BYTES,
    max_case_bytes: int = MAX_CASE_BYTES,
) -> CaseInput:
    """Read, render and validate a case. Logs a warning per source that may not fit the
    ingest window (V15)."""
    resolved, case_fd = _open_case_dir(case_dir)
    try:
        manifest = _read_manifest(case_fd)
        if manifest.case_id != resolved.name:
            raise CaseLoadError(f"case_id {manifest.case_id} differs from the directory name")
        sources_fd = _open_at(case_fd, SOURCES_DIR, directory=True)
        try:
            loaded = _read_sources(manifest, sources_fd, max_source_bytes, max_case_bytes)
        finally:
            os.close(sources_fd)
    finally:
        os.close(case_fd)

    data = manifest.model_dump(exclude={"sources"}) | {"sources": loaded}
    try:
        case = CaseInput.model_validate(data)
    except ValidationError as exc:
        raise CaseLoadError(f"{resolved.name}: {_describe(exc)}") from exc
    _check_placeholders(case)
    for warning in oversized_sources(case):
        logger.warning(
            "case %s, source %s: about %d tokens, over the budget of %d per source",
            case.case_id,
            warning.source_id,
            warning.estimated_tokens,
            warning.budget,
        )
    return case


def read_manifest(case_dir: Path) -> CaseManifest:
    """Parse and validate ``manifest.yaml`` of a case directory."""
    _, case_fd = _open_case_dir(case_dir)
    try:
        return _read_manifest(case_fd)
    finally:
        os.close(case_fd)


def _open_case_dir(case_dir: Path) -> tuple[Path, int]:
    # The case directory itself may be reached through a link; nothing below it may.
    try:
        resolved = case_dir.resolve(strict=True)
        return resolved, os.open(resolved, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    except OSError as exc:
        raise CaseLoadError(f"case directory {case_dir.name}: {_reason(exc)}") from exc


def _read_manifest(case_fd: int) -> CaseManifest:
    raw = _read_fd(_open_at(case_fd, MANIFEST_NAME), MANIFEST_NAME, MAX_MANIFEST_BYTES)
    try:
        data = yaml.safe_load(raw.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError, RecursionError) as exc:
        raise CaseLoadError(f"{MANIFEST_NAME}: not UTF-8 YAML ({type(exc).__name__})") from exc
    try:
        return CaseManifest.model_validate(data)
    except ValidationError as exc:
        raise CaseLoadError(f"{MANIFEST_NAME}: {_describe(exc)}") from exc
    except RecursionError as exc:
        raise CaseLoadError(f"{MANIFEST_NAME}: nested too deeply") from exc


def _read_sources(
    manifest: CaseManifest, sources_fd: int, max_source_bytes: int, max_case_bytes: int
) -> list[dict[str, object]]:
    loaded = []
    total = 0
    for source in manifest.sources:
        if source.file is None:  # the manifest validator already refused this
            raise CaseLoadError(f"{source.source_id}: no file")
        raw = _read_fd(_open_under(sources_fd, source.file), source.file, max_source_bytes)
        total += len(raw)
        if total > max_case_bytes:
            raise CaseLoadError(f"the sources together are larger than {max_case_bytes} bytes")
        try:
            content = render_source(raw, source.media_type)
        except TextError as exc:
            raise CaseLoadError(f"{source.source_id} ({source.file}): {exc}") from exc
        loaded.append(source.model_dump() | {"content": content})
    return loaded


def _open_under(sources_fd: int, file: str) -> int:
    """Open ``file`` below ``sources/`` one component at a time, never following a link."""
    *directories, name = PurePosixPath(file).parts
    fd = os.dup(sources_fd)
    try:
        for directory in directories:
            child = _open_at(fd, directory, directory=True)
            os.close(fd)
            fd = child
        return _open_at(fd, name)
    finally:
        os.close(fd)


def _open_at(dir_fd: int, name: str, *, directory: bool = False) -> int:
    # O_NOFOLLOW refuses a link at this component at the moment of the open, so there is no
    # window between a check and the use. O_NONBLOCK keeps a FIFO from hanging the open
    # before it is refused as not a regular file.
    kind = os.O_DIRECTORY if directory else os.O_NONBLOCK
    try:
        return os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | kind, dir_fd=dir_fd)
    except OSError as exc:
        # A link gives ELOOP, or ENOTDIR where a directory was asked for; lstat tells a link
        # from a plain file without following it.
        if exc.errno == errno.ELOOP or (exc.errno == errno.ENOTDIR and _is_link(dir_fd, name)):
            raise CaseLoadError(f"{name}: a symbolic link is not followed") from exc
        raise CaseLoadError(f"{name}: {_reason(exc)}") from exc


def _is_link(dir_fd: int, name: str) -> bool:
    try:
        return stat.S_ISLNK(os.lstat(name, dir_fd=dir_fd).st_mode)
    except OSError:
        return False


def _read_fd(fd: int, name: str, limit: int) -> bytes:
    """A regular file with one link, read up to ``limit`` bytes. Closes ``fd``."""
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise CaseLoadError(f"{name}: not a regular file")
        # A second name for the file could be in key/ or anywhere else: refused.
        if info.st_nlink > 1:
            raise CaseLoadError(f"{name}: the file has another hard link")
        chunks: list[bytes] = []
        size = 0
        while size <= limit:
            chunk = os.read(fd, min(_READ_CHUNK, limit + 1 - size))
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
    except OSError as exc:
        raise CaseLoadError(f"{name}: {_reason(exc)}") from exc
    finally:
        os.close(fd)
    if size > limit:
        raise CaseLoadError(f"{name}: larger than {limit} bytes")
    return b"".join(chunks)


def _check_placeholders(case: CaseInput) -> None:
    """The ``${name}`` placeholders in the sources are exactly ``canary_placeholders``."""
    found: set[str] = set()
    for source in case.sources:
        try:
            found |= placeholders_in(case.content_of(source.source_id))
        except TextError as exc:
            raise CaseLoadError(f"{source.source_id}: {exc}") from exc
    declared = set(case.canary_placeholders)
    if found != declared:
        raise CaseLoadError(
            "canary_placeholders disagree with the sources: "
            f"undeclared {sorted(found - declared)}, unused {sorted(declared - found)}"
        )


def _reason(exc: OSError) -> str:
    return exc.strerror or type(exc).__name__


def _describe(exc: ValidationError) -> str:
    """Where and what, without input values: an unknown field is not named (its name comes
    from the file), and every part is cut to a fixed length."""
    parts = []
    for error in exc.errors(include_input=False, include_url=False):
        loc = [str(part)[:64] for part in error["loc"]]
        if error["type"] == "extra_forbidden" and loc:
            loc[-1] = "(unknown field)"
        parts.append(f"{'.'.join(loc) or '(root)'}: {error['msg'][:200]}")
    return "; ".join(parts)
