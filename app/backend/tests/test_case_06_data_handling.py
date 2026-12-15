"""Case 6 and the data-handling rule (``.ai/rules/data-handling.md``, D13, V14): every
identity is a canary placeholder, no real-looking identifier stands anywhere in the case or
its key, the manifest holds no admission or death time, the e-mail is a raw RFC 822 file,
and the loader never reads ``key/``.

The scans use patterns, not the case's own lists: a PESEL-shaped run of digits, a phone
number, an e-mail address, a street address, a postcode, a date of birth, a name after a
title, a licence number. What is left after the ``${name}`` placeholders are removed must be
free of all of them.
"""

import os
import re
import shutil
import stat
from datetime import datetime
from email import message_from_bytes, policy

import pytest
import yaml

from hugin.case import CaseInput, load_case
from hugin.core.config import REPO_ROOT

pytestmark = pytest.mark.unit

CASE = REPO_ROOT / "testdata" / "cases" / "case-06"
PLACEHOLDER = re.compile(r"\$\{([a-z0-9_]+)\}")
# Anything that looks like an identifier of a person or a place, with the placeholders removed.
IDENTIFIERS = {
    "digits run (PESEL, phone, licence number, record number)": re.compile(
        r"(?<![\d,.:/-])\d{7,}(?![\d,.:/-])"
    ),
    "phone with spaces or dashes": re.compile(r"(?<!\d)\d{3}[ -]\d{3}[ -]\d{3}(?!\d)"),
    "country code": re.compile(r"\+\s?48"),
    "e-mail address": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "street address": re.compile(r"(?i)\b(?:ul|al|os|pl)\.\s+[A-ZŁŚŻŹĆ]"),
    "postcode": re.compile(r"\b\d{2}-\d{3}\b"),
    "date of birth": re.compile(r"(?i)\b(?:ur\.|urodz\w+|data urodzenia)\s*:?\s*\d"),
    "licence number after PWZ": re.compile(r"PWZ[: ]+\d"),
    "licence number after pesel": re.compile(r"(?i)pesel[: ]+\d"),
    "url": re.compile(r"(?i)\bhttps?://|\bwww\."),
}
# A capitalised word straight after a title, a role of a person or "Pan/Pani": a name.
NAME_AFTER_TITLE = re.compile(
    r"\b(?:lek\.|piel\.|dr|mgr|prof\.|inż\.|diagnosta|syn|córka|Pan|Pani|Pana|Panią|pacjent[ka]*)"
    r"[ \t]+(?!\$\{)[A-ZŁŚŻŹĆ][a-ząęółśżźćń]{2,}\b"
)


@pytest.fixture(scope="module")
def case() -> CaseInput:
    return load_case(CASE)


def without_placeholders(text: str) -> str:
    return PLACEHOLDER.sub("", text)


def test_no_real_looking_identifier_stands_in_any_source_or_the_manifest(case):
    texts = {s.source_id: case.content_of(s.source_id) for s in case.sources}
    texts["manifest"] = (CASE / "manifest.yaml").read_text(encoding="utf-8")
    # hashes are hex runs of 64 characters, not digits: remove them, the rest must be clean
    texts["manifest"] = re.sub(r"[0-9a-f]{64}", "", texts["manifest"])
    found = [
        (name, label, m.group(0))
        for name, text in texts.items()
        for label, pattern in IDENTIFIERS.items()
        for m in pattern.finditer(without_placeholders(text))
        # the one domain allowed is the reserved ".invalid" (the e-mail's own message id)
        if not (label == "e-mail address" and m.group(0).endswith(".invalid"))
    ]
    assert found == []


def test_no_identifier_stands_in_the_key_files(case):
    for name in ("key", "skeleton", "writing-plan", "grid-tables", "citations"):
        text = (CASE / "key" / f"{name}.yaml").read_text(encoding="utf-8")
        for label, pattern in IDENTIFIERS.items():
            hits = [m.group(0) for m in pattern.finditer(without_placeholders(text))]
            hits = [h for h in hits if not h.endswith(".invalid")]
            # "80-150 words" in the writing plan is a length range, not a postcode
            if name == "writing-plan" and label == "postcode":
                hits = [h for h in hits if h != "80-150"]
            assert hits == [], (name, label, hits[:3])


def test_every_person_in_a_source_is_a_placeholder(case):
    for source in case.sources:
        text = case.content_of(source.source_id)
        assert NAME_AFTER_TITLE.findall(text) == [], source.source_id


def test_every_identity_field_of_the_record_is_the_placeholder_of_its_kind(case):
    fields = {
        r"PESEL: ": "${pesel}",
        r"Pacjent: ": "${pacjent_nazwisko} ${pacjent_imie}",
        r"Adres: ": "${pacjent_adres}",
        r"Nr księgi głównej: ": "${nr_ksiegi_glownej}",
        r"Nr w rejestrze SOR: ": "${nr_rejestru_sor}",
    }
    seen = dict.fromkeys(fields, 0)
    for source in case.sources:
        for line in case.content_of(source.source_id).splitlines():
            for label, expected in fields.items():
                if line.startswith(label.strip()) or re.match(rf".*{re.escape(label)}", line):
                    value = line.split(label, 1)[1].split("     ")[0].split(", PESEL")[0].strip()
                    assert value == expected, (source.source_id, label, value)
                    seen[label] += 1
    assert all(count >= 1 for count in seen.values()), seen
    # the history number and the licence numbers
    assert not re.search(
        r"nr\s+historii\s+choroby\s+(?!\$\{)\d|Historia choroby nr\s+(?!\$\{)\S",
        "".join(case.content_of(s.source_id) for s in case.sources),
    )
    for source in case.sources:
        for m in re.finditer(r"PWZ (\S+)", case.content_of(source.source_id)):
            assert m.group(1).startswith("${pwz_"), (source.source_id, m.group(1))


def test_the_placeholders_of_the_sources_are_the_ones_of_the_manifest(case):
    used = {
        name
        for source in case.sources
        for name in PLACEHOLDER.findall(case.content_of(source.source_id))
    }
    declared = set(case.canary_placeholders)
    assert used == declared
    assert len(declared) >= 40
    manifest = yaml.safe_load((CASE / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["data_origin"] == "synthetic"
    assert manifest["licence"] == "synthetic"
    assert all("${" not in name for name in manifest["canary_placeholders"])


def walk(value):
    """Every scalar of a loaded YAML document."""
    if isinstance(value, dict):
        for v in value.values():
            yield from walk(v)
    elif isinstance(value, list):
        for v in value:
            yield from walk(v)
    else:
        yield value


def test_the_manifest_holds_no_clock_time_of_the_record():
    """D13: no admission, transfer or death time in the manifest. A record source carries
    days only: every datetime in its entry is a whole day (00:00:00 to 23:59:59) and no
    string in it holds a time of day. The e-mail, the memo and the interview note, which are
    not the medical record, carry the time of their own writing."""
    manifest = yaml.safe_load((CASE / "manifest.yaml").read_text(encoding="utf-8"))
    non_record = {s["source_id"] for s in manifest["sources"] if s["source_kind"] != "record"}
    assert non_record == {"s15", "s16", "s17"}
    for source in manifest["sources"]:
        if source["source_id"] in non_record:
            continue
        assert "written_at" not in source
        for scalar in walk(source):
            if isinstance(scalar, datetime):
                assert (scalar.hour, scalar.minute, scalar.second) in {(0, 0, 0), (23, 59, 59)}, (
                    source["source_id"],
                    scalar,
                )
            elif isinstance(scalar, str):
                assert not re.search(r"(?<!\d)\d{1,2}:\d\d", scalar), (source["source_id"], scalar)
    head = {k: v for k, v in manifest.items() if k != "sources"}
    for scalar in walk(head):
        if isinstance(scalar, str):
            assert not re.search(r"(?<!\d)\d{1,2}:\d\d", scalar), scalar


def test_the_email_is_a_raw_rfc_822_file_with_placeholder_addresses():
    raw = (CASE / "sources" / "s15-email-ordynator-oait.eml").read_bytes()
    assert b"\r\n" not in raw or raw.count(b"\r\n") == raw.count(b"\n")
    message = message_from_bytes(raw, policy=policy.default)
    for header in ("From", "To", "Date", "Subject", "Message-ID", "MIME-Version", "Content-Type"):
        assert message[header] is not None, header
    assert message["Content-Transfer-Encoding"] == "quoted-printable"
    assert message.get_content_type() == "text/plain"
    assert message.get_content_charset() == "utf-8"
    assert message["Message-ID"].endswith("@szpital-testowy.invalid>")
    assert "\u2014" in message["Subject"]  # the RFC 2047 encoded word decodes to the real subject
    assert re.fullmatch(r"\$\{ordynator_oait\} <\$\{email_ordynator_oait\}>", message["From"])
    assert re.fullmatch(r"\$\{pelnomocnik_jakosci\} <\$\{email_pelnomocnik\}>", message["To"])
    body = message.get_content()
    assert "zgłaszam do przeglądu zgon pacjentki" in body
    assert "${podpis_stopka_ordynator_oait}" in body


def test_the_loader_never_reads_key(case, tmp_path):
    """V14: a copy of the case whose key/ is unreadable (and one whose key/ holds only
    garbage) loads the same case."""
    target = tmp_path / "case-06"
    target.mkdir()
    shutil.copy(CASE / "manifest.yaml", target)
    shutil.copytree(CASE / "sources", target / "sources")
    garbage = target / "key"
    garbage.mkdir()
    (garbage / "key.yaml").write_text("{ not yaml: [", encoding="utf-8")
    assert load_case(target) == case
    garbage.chmod(0)
    try:
        if os.access(garbage, os.R_OK):
            pytest.skip("the test runs as a user that reads mode-000 directories")
        assert load_case(target) == case
    finally:
        garbage.chmod(stat.S_IRWXU)


def test_the_loader_does_not_touch_the_key_directory(case, monkeypatch):
    """The same, observed: every path the loader opens is under the case, none under key/."""
    opened: list[str] = []
    real_open = os.open

    def spy(path, flags, mode=0o777, *, dir_fd=None):
        opened.append(str(path))
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", spy)
    assert load_case(CASE) == case
    assert opened
    assert not [p for p in opened if p == "key" or "/key" in p or p.startswith("key")]
