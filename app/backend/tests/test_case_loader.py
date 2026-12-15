"""Package 1.0: the case loader — the fixture case, V14 (key/ is never read), untrusted paths
and files, limits, canary placeholders and markers, the V15 warning."""

import logging
import os
import shutil
import sys
from pathlib import Path

import pytest
import yaml

from hugin.case import CaseLoadError, load_case, read_manifest
from hugin.case.canary import fresh_markers, substitute_markers
from hugin.case.loader import MAX_MANIFEST_BYTES
from hugin.case.manifest import SOURCE_TOKEN_BUDGET
from hugin.case.text import CHARS_PER_TOKEN, MARKER_PREFIX, sha256_text

pytestmark = pytest.mark.unit

FIXTURE = Path(__file__).parent / "fixtures" / "cases" / "case-t01"
SOURCE_FILES = (
    "s01-karta-obserwacji.txt",
    "s02-historia-choroby.txt",
    "s03-email.eml",
    "s04-odpowiedz-operatora.txt",
)


# --- A trap for every file the process opens or lists ------------------------------------------
# An audit hook cannot be removed once added, so one hook records into a list that a test arms
# and disarms. "open" covers open(), io.open, os.open and pathlib; the listing events cover
# os.listdir, os.scandir and os.walk. The loader opens each component relative to its parent
# directory, so the trap records names, not paths.

_recorded: list[str] | None = None


def _audit(event: str, args: tuple[object, ...]) -> None:
    if _recorded is not None and event in ("open", "os.listdir", "os.scandir"):
        target = args[0]
        _recorded.append(os.fsdecode(target) if isinstance(target, str | bytes) else repr(target))


sys.addaudithook(_audit)


@pytest.fixture
def opened():
    global _recorded  # noqa: PLW0603 - the hook reads a module-level list
    # The first load in a process also reads zoneinfo data and vocabularies.yaml lazily; load once
    # before arming so the trap records the case files only, whichever test runs first.
    load_case(FIXTURE)
    _recorded = []
    try:
        yield _recorded
    finally:
        _recorded = None


@pytest.fixture
def case_dir(tmp_path):
    target = tmp_path / "case-t01"
    shutil.copytree(FIXTURE, target)
    return target


@pytest.fixture
def locked_key(case_dir):
    """``key/`` with no permissions: opening, listing or resolving inside it fails."""
    key = case_dir / "key"
    key.chmod(0)
    yield key
    key.chmod(0o755)


def touches_key(names):
    return [name for name in names if name == "key" or "key/" in name or name.endswith("key.yaml")]


def edit_manifest(case_dir, change):
    path = case_dir / "manifest.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")


def add_source(case_dir, name, text, **fields):
    (case_dir / "sources" / name).write_text(text, encoding="utf-8")
    entry = {
        "source_id": fields.pop("source_id", "s09"),
        "source_kind": "record",
        "doc_type": "doc.historia_choroby",
        "file": name,
        "content_sha256": sha256_text(text),
        "text_normalisation": "nfc-lf-v1",
    } | fields
    edit_manifest(case_dir, lambda data: data["sources"].append(entry))


def open_fds():
    return len(list(Path("/proc/self/fd").iterdir()))


# --- The fixture case ------------------------------------------------------------------------


def test_fixture_case_loads(case_dir):
    case = load_case(case_dir)
    assert case.case_id == "case-t01"
    assert [s.source_id for s in case.sources] == ["s01", "s02", "s03", "s04"]
    assert case.content_of("s03").startswith("From: Lekarz dyżurny <${nadawca_email}>\n")
    assert "PESEL: ${pesel}" in case.content_of("s01")
    assert all(sha256_text(case.content_of(s.source_id)) == s.content_sha256 for s in case.sources)
    # The alias in the manifest is stored as its canonical role id.
    assert case.sources[3].relayed_from.role_id == "role.pielegniarka_opiekujaca_sie_pacjentem"
    assert case.sources[3].doc_type == "src.odpowiedz_operatora"


def test_fixture_in_the_repo_loads_unchanged():
    assert load_case(FIXTURE).sources[2].media_type == "message/rfc822"


def test_read_manifest_alone():
    assert read_manifest(FIXTURE).case_id == "case-t01"


# --- V14: the loader never reads key/ --------------------------------------------------------


def test_v14_loader_opens_exactly_the_case_files(case_dir, locked_key, opened):
    case = load_case(case_dir)
    assert case.case_id == "case-t01"
    assert not touches_key(opened)
    # Positive control: the trap sees every open, and these are all of them.
    assert sorted(opened) == sorted(
        [str(case_dir.resolve()), "manifest.yaml", "sources", *SOURCE_FILES]
    )


def test_v14_manifest_cannot_name_a_key_file(case_dir, locked_key, opened):
    edit_manifest(case_dir, lambda data: data["sources"][0].update(file="../key/key.yaml"))
    with pytest.raises(CaseLoadError, match="pattern"):
        load_case(case_dir)
    assert not touches_key(opened)


def test_v14_symlink_into_key_is_not_followed(case_dir, locked_key, opened):
    (case_dir / "sources" / "s01-karta-obserwacji.txt").unlink()
    (case_dir / "sources" / "s01-karta-obserwacji.txt").symlink_to("../key/key.yaml")
    with pytest.raises(CaseLoadError, match="symbolic link"):
        load_case(case_dir)
    assert not touches_key(opened)


def test_v14_symlinked_directory_into_key_is_not_followed(case_dir, locked_key, opened):
    (case_dir / "sources" / "sub").symlink_to("../key")
    edit_manifest(case_dir, lambda data: data["sources"][0].update(file="sub/key.yaml"))
    with pytest.raises(CaseLoadError, match="symbolic link"):
        load_case(case_dir)
    assert not touches_key(opened)


def test_v14_hard_link_to_a_key_file_is_refused_before_reading(case_dir, monkeypatch):
    source = case_dir / "sources" / "s04-odpowiedz-operatora.txt"
    source.unlink()
    os.link(case_dir / "key" / "key.yaml", source)
    reads = []
    real_read = os.read
    monkeypatch.setattr(os, "read", lambda fd, n: reads.append(n) or real_read(fd, n))
    with pytest.raises(CaseLoadError, match="another hard link"):
        load_case(case_dir)
    # Two reads per file (one chunk, then the empty read at its end) for the manifest and
    # s01-s03; s04 is refused after fstat, before any read.
    assert len(reads) == 2 + 3 * 2


# --- Untrusted paths and files ---------------------------------------------------------------


def test_symlink_inside_sources_is_refused_too(case_dir):
    sources = case_dir / "sources"
    (sources / "kopia.txt").symlink_to("s02-historia-choroby.txt")
    edit_manifest(case_dir, lambda data: data["sources"][1].update(file="kopia.txt"))
    with pytest.raises(CaseLoadError, match="symbolic link"):
        load_case(case_dir)


def test_sources_directory_as_a_symlink_is_refused(case_dir, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    (case_dir / "sources").rename(elsewhere)
    (case_dir / "sources").symlink_to(elsewhere)
    with pytest.raises(CaseLoadError, match="sources: a symbolic link"):
        load_case(case_dir)


def test_manifest_as_a_symlink_is_refused(case_dir, tmp_path):
    real = tmp_path / "manifest.yaml"
    (case_dir / "manifest.yaml").rename(real)
    (case_dir / "manifest.yaml").symlink_to(real)
    with pytest.raises(CaseLoadError, match=r"manifest\.yaml: a symbolic link"):
        load_case(case_dir)


def test_case_directory_reached_through_a_symlink_is_fine(case_dir, tmp_path):
    link = tmp_path / "links" / "case-t01"
    link.parent.mkdir()
    link.symlink_to(case_dir)
    assert load_case(link).case_id == "case-t01"


@pytest.mark.parametrize("file", ["/etc/passwd", "../manifest.yaml", "./s01.txt"])
def test_manifest_paths_outside_sources_are_refused(case_dir, file):
    edit_manifest(case_dir, lambda data: data["sources"][0].update(file=file))
    with pytest.raises(CaseLoadError, match="pattern"):
        load_case(case_dir)


def test_missing_file(case_dir):
    (case_dir / "sources" / "s02-historia-choroby.txt").unlink()
    with pytest.raises(CaseLoadError, match="No such file"):
        load_case(case_dir)


def test_fifo_is_refused_without_hanging(case_dir):
    path = case_dir / "sources" / "s02-historia-choroby.txt"
    path.unlink()
    os.mkfifo(path)
    with pytest.raises(CaseLoadError, match="not a regular file"):
        load_case(case_dir)


def test_directory_as_a_source_is_refused_without_leaking_a_descriptor(case_dir):
    path = case_dir / "sources" / "s04-odpowiedz-operatora.txt"
    path.unlink()
    path.mkdir()
    before = open_fds()
    with pytest.raises(CaseLoadError, match="not a regular file"):
        load_case(case_dir)
    assert open_fds() == before


def test_every_failure_closes_its_descriptors(case_dir):
    before = open_fds()
    for change in (
        lambda: (case_dir / "sources" / "s02-historia-choroby.txt").unlink(),
        lambda: (case_dir / "manifest.yaml").write_text("[unclosed\n"),
    ):
        change()
        with pytest.raises(CaseLoadError, match=r"No such file|YAML"):
            load_case(case_dir)
        assert open_fds() == before


def test_size_limit_per_source_reads_no_more_than_the_limit(case_dir, monkeypatch):
    big = case_dir / "sources" / "s02-historia-choroby.txt"
    with big.open("r+b") as file:
        file.truncate(100 * 1024 * 1024)  # sparse: 100 MiB that costs nothing on disk
    requested = []
    real_read = os.read
    monkeypatch.setattr(os, "read", lambda fd, n: requested.append(n) or real_read(fd, n))
    with pytest.raises(CaseLoadError, match="larger than 4096 bytes"):
        load_case(case_dir, max_source_bytes=4096)
    # The manifest's reads, then s01 and s02: never more than limit + 1 bytes per file.
    assert max(requested) <= MAX_MANIFEST_BYTES + 1
    assert sum(requested[-2:]) <= 4096 + 1 + 4096


def test_size_limit_of_the_whole_case(case_dir):
    with pytest.raises(CaseLoadError, match="together are larger than 2000 bytes"):
        load_case(case_dir, max_case_bytes=2000)


def test_manifest_size_limit(case_dir):
    path = case_dir / "manifest.yaml"
    path.write_text(path.read_text(encoding="utf-8") + "#" * (256 * 1024), encoding="utf-8")
    with pytest.raises(CaseLoadError, match="larger than"):
        load_case(case_dir)


def test_manifest_is_safe_yaml_only(case_dir):
    (case_dir / "manifest.yaml").write_text("!!python/object/apply:os.system ['true']\n")
    with pytest.raises(CaseLoadError, match="not UTF-8 YAML"):
        load_case(case_dir)


def test_deeply_nested_manifest_is_a_load_error(case_dir):
    (case_dir / "manifest.yaml").write_text("[" * 100_000 + "]" * 100_000)
    with pytest.raises(CaseLoadError, match="RecursionError"):
        load_case(case_dir)


def test_missing_manifest(tmp_path):
    (tmp_path / "case-x").mkdir()
    with pytest.raises(CaseLoadError, match=r"manifest\.yaml"):
        load_case(tmp_path / "case-x")


def test_missing_case_directory(tmp_path):
    with pytest.raises(CaseLoadError, match="case directory"):
        load_case(tmp_path / "nie-ma")


def test_case_id_must_match_the_directory(case_dir, tmp_path):
    renamed = case_dir.rename(tmp_path / "case-t02")
    with pytest.raises(CaseLoadError, match="differs from the directory name"):
        load_case(renamed)


def test_source_not_utf8(case_dir):
    (case_dir / "sources" / "s02-historia-choroby.txt").write_bytes("Gorączka".encode("cp1250"))
    with pytest.raises(CaseLoadError, match=r"s02.*not UTF-8"):
        load_case(case_dir)


def test_changed_source_fails_its_hash_without_echoing_the_text(case_dir):
    path = case_dir / "sources" / "s02-historia-choroby.txt"
    path.write_text(path.read_text(encoding="utf-8") + "Dopisek tajny.\n", encoding="utf-8")
    with pytest.raises(CaseLoadError, match="V5") as caught:
        load_case(case_dir)
    assert "tajny" not in str(caught.value)
    assert "Gorączka" not in str(caught.value)


def test_unknown_kind_and_unknown_field_names_are_not_echoed(case_dir):
    def change(data):
        data["sources"][0]["source_kind"] = "TAJNY-RODZAJ"
        data["sources"][1]["TAJNE_POLE"] = "x"

    edit_manifest(case_dir, change)
    with pytest.raises(CaseLoadError, match=r"eight kinds.*\(unknown field\)") as caught:
        load_case(case_dir)
    assert "TAJN" not in str(caught.value)


def test_crlf_source_loads_with_the_same_hash(case_dir):
    path = case_dir / "sources" / "s02-historia-choroby.txt"
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    loaded = load_case(case_dir).sources[1].content_sha256
    assert loaded == load_case(FIXTURE).sources[1].content_sha256


# --- Canary placeholders -----------------------------------------------------------------------


def test_undeclared_placeholder_is_refused(case_dir):
    add_source(case_dir, "s09.txt", "Pacjent: ${pacjent_nazwisko}, tel. ${telefon}\n")
    with pytest.raises(CaseLoadError, match=r"undeclared \['telefon'\]"):
        load_case(case_dir)


def test_declared_but_unused_placeholder_is_refused(case_dir):
    edit_manifest(case_dir, lambda data: data["canary_placeholders"].append("adres"))
    with pytest.raises(CaseLoadError, match=r"unused \['adres'\]"):
        load_case(case_dir)


def test_malformed_placeholder_is_refused(case_dir):
    add_source(case_dir, "s09.txt", "Pacjent: ${Nazwisko}\n")
    with pytest.raises(CaseLoadError, match="well-formed"):
        load_case(case_dir)


def test_markers_replace_placeholders_and_hashes_are_recomputed(case_dir):
    case = load_case(case_dir)
    markers = fresh_markers(case)
    marked = substitute_markers(case, markers)
    for before, after in zip(case.sources, marked.sources, strict=True):
        text = marked.content_of(after.source_id)
        assert "${" not in text
        assert after.content_sha256 == sha256_text(text)
        had_placeholders = "${" in case.content_of(before.source_id)
        assert (after.content_sha256 != before.content_sha256) == had_placeholders
    email = marked.content_of("s03")
    assert email.startswith(f"From: Lekarz dyżurny <{markers['nadawca_email']}>\n")
    joined = "".join(marked.content_of(s.source_id) for s in marked.sources)
    assert all(marker in joined for marker in markers.values())
    assert all(m.startswith(MARKER_PREFIX) for m in markers.values())


def test_markers_must_be_complete_prefixed_and_distinct(case_dir):
    case = load_case(case_dir)
    markers = fresh_markers(case)
    with pytest.raises(ValueError, match="exactly"):
        substitute_markers(case, {k: v for k, v in markers.items() if k != "pesel"})
    with pytest.raises(ValueError, match=MARKER_PREFIX):
        substitute_markers(case, dict.fromkeys(case.canary_placeholders, "x"))
    with pytest.raises(ValueError, match="share one marker"):
        substitute_markers(case, dict.fromkeys(case.canary_placeholders, f"{MARKER_PREFIX}1"))


def written_at_s02(quote, start, **span):
    """``written_at`` of s02 with a span on its approval line."""
    return {
        "as_written": quote,
        "start": "2026-03-15T23:10:00+01:00",
        "end": "2026-03-15T23:10:59+01:00",
        "precision": "minute",
        "basis": "stated_in_text",
        "span": {
            "source_id": "s02",
            "char_start": start,
            "char_end": start + len(quote),
            "quote": quote,
        }
        | span,
    }


def test_markers_move_the_spans_in_the_case_fields(case_dir):
    text = load_case(case_dir).content_of("s02")
    quote = "15.03.2026 23:10"
    start = text.index(quote)
    written = written_at_s02(quote, start, content_sha256=sha256_text(text), prefix=", ")
    edit_manifest(case_dir, lambda data: data["sources"][1].update(written_at=written))
    case = load_case(case_dir)
    marked = substitute_markers(case, fresh_markers(case))
    span = marked.sources[1].written_at.span
    marked_text = marked.content_of("s02")
    # Four placeholders stand before the approval line; the span moved past them.
    assert span.char_start > start
    assert marked_text[span.char_start : span.char_end] == quote
    assert span.content_sha256 == sha256_text(marked_text)


def test_markers_refuse_a_span_whose_context_holds_part_of_a_placeholder(case_dir):
    text = load_case(case_dir).content_of("s02")
    quote = "PWZ"
    start = text.index(quote)
    # V13 keeps "${" out of a span on disk, but a suffix may still end inside "${pwz_1}":
    # " $" is its first character. That span cannot be moved with the text.
    written = written_at_s02(quote, start, suffix=" $")
    edit_manifest(case_dir, lambda data: data["sources"][1].update(written_at=written))
    case = load_case(case_dir)
    with pytest.raises(ValueError, match="placeholder"):
        substitute_markers(case, fresh_markers(case))


def test_markers_refuse_a_span_whose_prefix_starts_inside_a_placeholder(case_dir):
    text = load_case(case_dir).content_of("s02")
    quote = "PWZ"
    start = text.index(quote)
    # The prefix "_1}, " begins inside "${lekarz_1}": the quote itself is clear of it.
    written = written_at_s02(quote, start, prefix="_1}, ")
    edit_manifest(case_dir, lambda data: data["sources"][1].update(written_at=written))
    case = load_case(case_dir)
    with pytest.raises(ValueError, match="placeholder"):
        substitute_markers(case, fresh_markers(case))


# --- V15: the warning is logged, ids and numbers only ---------------------------------------


def test_v15_oversized_source_is_logged_not_refused(case_dir, caplog):
    text = "Wpis bez zmian.\n" * (SOURCE_TOKEN_BUDGET * CHARS_PER_TOKEN // 16 + 1)
    add_source(case_dir, "s09.txt", text)
    with caplog.at_level(logging.WARNING, logger="hugin.case.loader"):
        case = load_case(case_dir)
    assert case.sources[-1].source_id == "s09"
    (record,) = caplog.records
    assert "source s09" in record.getMessage()
    assert "Wpis" not in record.getMessage()


def test_v15_no_warning_for_the_fixture(case_dir, caplog):
    with caplog.at_level(logging.WARNING, logger="hugin.case.loader"):
        load_case(case_dir)
    assert caplog.records == []
