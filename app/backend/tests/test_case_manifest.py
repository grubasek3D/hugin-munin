"""Package 1.0: the input schema — the manifest on disk, the loaded case, V1-V5, V10, V13, V15."""

from datetime import date

import pytest
from pydantic import ValidationError

from hugin.case.manifest import (
    MAX_CONTENT_CHARS,
    MAX_SOURCES,
    SOURCE_TOKEN_BUDGET,
    CaseInput,
    CaseManifest,
    CorrespondenceSource,
    oversized_sources,
)
from hugin.case.text import CHARS_PER_TOKEN, sha256_text

pytestmark = pytest.mark.unit

TEXT = "KARTA OBSERWACJI — 15.03.2026\nPacjent: ${pacjent_nazwisko}\nGodzina 06:00\n"
SENT = {
    "as_written": "Mon, 16 Mar 2026 07:48:00 +0100",
    "start": "2026-03-16T07:48:00+01:00",
    "end": "2026-03-16T07:48:00+01:00",
    "precision": "second",
    "basis": "stated_in_text",
}
ROLE = {"role_id": "role.lekarz_dyzurny", "role_basis": "stated_in_text"}


def source(source_id="s01", content=None, **changes):
    """A record source on disk, or loaded when ``content`` is given."""
    fields = {
        "source_id": source_id,
        "source_kind": "record",
        "doc_type": "doc.karta_obserwacji",
        "file": f"{source_id}.txt",
        "content_sha256": sha256_text(content if content is not None else TEXT),
        "text_normalisation": "nfc-lf-v1",
    }
    if content is not None:
        fields["content"] = content
    fields.update(changes)
    return fields


def case(*sources, **changes):
    fields = {
        "schema_version": 1,
        "case_id": "case-x",
        "language": "pl",
        "data_origin": "synthetic",
        "author": "test",
        "created": date(2026, 10, 26),
        "canary_placeholders": ["pacjent_nazwisko"],
        "sources": list(sources) or [source()],
    }
    fields.update(changes)
    return fields


def manifest(*sources, **changes):
    return CaseManifest.model_validate(case(*sources, **changes))


def loaded(*sources, **changes):
    return CaseInput.model_validate(case(*(sources or [source(content=TEXT)]), **changes))


def time_span(quote, start, **changes):
    """A second-precision time quoted from TEXT at ``start``."""
    span = {"source_id": "s01", "char_start": start, "char_end": start + len(quote), "quote": quote}
    return SENT | {"as_written": quote, "span": span | changes}


# --- The manifest and the loaded case ------------------------------------------------------


def test_minimal_manifest():
    m = manifest()
    assert m.timezone == "Europe/Warsaw"
    assert m.sources[0].media_type == "text/plain"
    assert m.sources[0].origin_medium == "unknown"


def test_manifest_source_needs_a_file_and_no_content():
    with pytest.raises(ValidationError, match="needs its file"):
        manifest(source(file=None))
    with pytest.raises(ValidationError, match="carries no content"):
        manifest(source(content=TEXT))


def test_manifest_file_named_by_two_sources_is_refused():
    with pytest.raises(ValidationError, match="named by two sources"):
        manifest(source("s01"), source("s02", file="s01.txt"))


def test_loaded_source_needs_content():
    assert loaded().content_of("s01") == TEXT
    with pytest.raises(ValidationError, match="needs its content"):
        CaseInput.model_validate(case(source()))


def test_empty_or_oversized_content_is_refused():
    with pytest.raises(ValidationError, match="at least 1"):
        loaded(source(content=""))
    huge = "a" * (MAX_CONTENT_CHARS + 1)
    with pytest.raises(ValidationError, match=f"at most {MAX_CONTENT_CHARS}"):
        loaded(source(content=huge))


def test_content_stays_out_of_repr():
    shown = repr(loaded().sources[0])
    assert "Pacjent" not in shown
    assert "s01" in shown


def test_loaded_source_without_a_file_is_fine():
    # At an API boundary the text arrives in the body; there is no file.
    assert loaded(source(content=TEXT, file=None)).sources[0].file is None


def test_no_known_frame_in_the_manifest():
    # D13: no admission or death times anywhere in the manifest.
    with pytest.raises(ValidationError, match="Extra inputs"):
        manifest(known_frame={"admission_at": SENT})
    assert "known_frame" not in CaseManifest.model_fields


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"schema_version": 2}, "Input should be 1"),
        ({"language": "en"}, "Input should be 'pl'"),
        ({"timezone": "Europe/Atlantis"}, "IANA"),
        ({"case_id": "../case"}, "pattern"),
        ({"sources": []}, "at least 1"),
        ({"canary_placeholders": ["pesel", "pesel"]}, "repeats"),
        ({"canary_placeholders": ["${pesel}"]}, "pattern"),
        ({"canary_placeholders": []}, "at least one canary placeholder"),
        ({"author": ""}, "at least 1"),
        ({"title": "x" * 257}, "at most 256"),
        ({"unknown_field": 1}, "Extra inputs"),
    ],
)
def test_manifest_rejected(changes, message):
    with pytest.raises(ValidationError, match=message):
        manifest(**changes)


def test_open_source_case_needs_no_placeholders():
    assert manifest(data_origin="open_source", licence="CC BY 4.0", canary_placeholders=[])


def test_placeholder_count_is_bounded():
    names = [f"p{i}" for i in range(MAX_SOURCES + 1)]
    with pytest.raises(ValidationError, match=f"at most {MAX_SOURCES}"):
        manifest(canary_placeholders=names)


def test_source_count_is_bounded():
    many = [source(f"s{i:03d}") for i in range(MAX_SOURCES + 1)]
    with pytest.raises(ValidationError, match=f"at most {MAX_SOURCES}"):
        manifest(*many)


@pytest.mark.parametrize("file", ["/etc/passwd", "../key/key.yaml", "a/../../x", ".hidden", "a\\b"])
def test_source_file_cannot_leave_sources(file):
    with pytest.raises(ValidationError, match="pattern"):
        manifest(source(file=file))


def test_source_file_may_sit_in_a_subdirectory():
    assert manifest(source(file="dzien-1/s01.txt")).sources[0].file == "dzien-1/s01.txt"


@pytest.mark.parametrize("rendering", ["grid_long_v1", "email_text", "wide"])
def test_rendering_values(rendering):
    assert manifest(source(rendering="grid_wide_v1")).sources[0].rendering == "grid_wide_v1"
    with pytest.raises(ValidationError, match="rendering"):
        manifest(source(rendering=rendering))


# --- V1: data origin and licence ------------------------------------------------------------


def test_v1_open_source_needs_a_licence():
    with pytest.raises(ValidationError, match="licence"):
        manifest(data_origin="open_source")
    assert manifest(data_origin="open_source", licence="CC BY 4.0").licence == "CC BY 4.0"


@pytest.mark.parametrize("origin", [None, "real", "anonymised"])
def test_v1_data_origin_is_synthetic_or_open_source(origin):
    with pytest.raises(ValidationError, match="data_origin"):
        manifest(data_origin=origin)


# --- V2: unique source ids -----------------------------------------------------------------


def test_v2_source_ids_are_unique():
    with pytest.raises(ValidationError, match="V2"):
        manifest(source("s01"), source("s01", file="other.txt"))


# --- V3: doc_type -------------------------------------------------------------------------


def test_v3_doc_type_known_or_other_with_label():
    assert manifest(source(doc_type="src.grafik_dyzurow")).sources[0].doc_type
    assert manifest(source(doc_type="other", doc_type_label="Notatka z odprawy")).sources[0]
    with pytest.raises(ValidationError, match="V3"):
        manifest(source(doc_type="doc.nie_ma_takiego"))
    with pytest.raises(ValidationError, match="needs doc_type_label"):
        manifest(source(doc_type="other"))


# --- V4: the fields of each kind ------------------------------------------------------------


def correspondence(**changes):
    fields = source(
        source_kind="correspondence",
        doc_type="src.korespondencja_elektroniczna_personelu",
        media_type="message/rfc822",
        text_normalisation="eml-v1+nfc-lf-v1",
        file="s01.eml",
        sender=ROLE,
        sent_at=SENT,
    )
    fields.update(changes)
    return fields


def interview(**changes):
    fields = source(
        source_kind="interview_note",
        doc_type="src.notatki_z_wywiadow",
        interviewer={"role_id": "role.pelnomocnik_ds_jakosci", "role_basis": "stated_in_text"},
        interviewee=ROLE,
        interview_at=SENT,
        interviewee_saw_record="unknown",
    )
    fields.update(changes)
    return fields


def answer(**changes):
    fields = source(
        source_kind="operator_answer",
        doc_type="src.odpowiedz_operatora",
        operator={"role_id": "role.pelnomocnik_ds_jakosci", "role_basis": "stated_in_text"},
        question_text="Kto został powiadomiony?",
        answered_at=SENT,
        knowledge_basis="first_hand",
    )
    fields.update(changes)
    return fields


def test_v4_every_kind_validates():
    kinds = [
        source("s01"),
        source("s02", source_kind="certificate", doc_type="doc.karta_zgonu", issued_by=ROLE),
        correspondence(source_id="s03", file="s03.eml"),
        interview(source_id="s04", file="s04.txt"),
        source(
            "s05",
            source_kind="staff_statement",
            doc_type="doc.notatka_sluzbowa",
            statement_type="notatka_sluzbowa",
        ),
        answer(source_id="s06", file="s06.txt", gap_id="g01"),
        source(
            "s07", source_kind="quality_record", doc_type="doc.zgloszenie_zdarzenia_niepozadanego"
        ),
        source("s08", source_kind="other", doc_type="src.grafik_dyzurow", doc_type_label="Grafik"),
    ]
    m = manifest(*kinds)
    assert [s.source_kind for s in m.sources] == [
        "record",
        "certificate",
        "correspondence",
        "interview_note",
        "staff_statement",
        "operator_answer",
        "quality_record",
        "other",
    ]
    assert isinstance(m.sources[2], CorrespondenceSource)
    assert m.sources[5].gap_id == "g01"


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (correspondence(sender=None), "sender"),
        (correspondence(sent_at=None), "sent_at"),
        (correspondence(rendering="printout"), "e-mail has no rendering"),
        (interview(interviewee_saw_record=None), "interviewee_saw_record"),
        (interview(interviewee=None), "interviewee"),
        (answer(question_text=None), "question_text"),
        (answer(knowledge_basis="relayed"), "relayed_from"),
        (answer(knowledge_basis="from_document"), "from_source_id"),
        (answer(question_ref="g01"), "Extra inputs"),  # renamed to gap_id
        (source(source_kind="staff_statement", doc_type="doc.notatka_sluzbowa"), "statement_type"),
        (source(source_kind="other"), "doc_type_label"),
        (source(source_kind="letter"), "not one of the eight kinds"),
        (source(source_kind=None), "not one of the eight kinds"),
        (source(source_kind="record", sender=ROLE), "Extra inputs"),
    ],
)
def test_v4_kind_specific_fields(bad, message):
    with pytest.raises(ValidationError, match=message):
        manifest(bad)


def test_v4_unknown_kind_is_not_echoed():
    with pytest.raises(ValidationError, match="eight kinds") as caught:
        manifest(source(source_kind="TAJNY-TEKST-Z-DOKUMENTU"))
    assert "TAJNY" not in str(caught.value)


def test_interviewee_saw_record_has_no_default():
    fields = interview()
    del fields["interviewee_saw_record"]
    with pytest.raises(ValidationError, match="interviewee_saw_record"):
        manifest(fields)


@pytest.mark.parametrize(
    ("written", "stored"), [(True, "yes"), (False, "no"), ("unknown", "unknown")]
)
def test_interviewee_saw_record_reads_yaml_booleans(written, stored):
    m = manifest(interview(interviewee_saw_record=written))
    assert m.sources[0].interviewee_saw_record == stored


def test_operator_answer_relayed_and_from_document():
    m = manifest(
        source("s01"),
        answer(source_id="s02", file="s02.txt", knowledge_basis="relayed", relayed_from=ROLE),
        answer(
            source_id="s03", file="s03.txt", knowledge_basis="from_document", from_source_id="s01"
        ),
    )
    assert m.sources[2].from_source_id == "s01"


# --- V5: content matches its hash -----------------------------------------------------------


def test_v5_hash_must_match_the_content():
    with pytest.raises(ValidationError, match="V5"):
        loaded(source(content=TEXT, content_sha256=sha256_text(TEXT + " ")))


def test_v5_content_must_be_normalised():
    crlf = TEXT.replace("\n", "\r\n")
    with pytest.raises(ValidationError, match="not normalised"):
        loaded(source(content=crlf, content_sha256=sha256_text(crlf)))
    decomposed = "ge\u0328s\u0301 ${pacjent_nazwisko}"  # ę and ś as base letter + combining mark
    with pytest.raises(ValidationError, match="not normalised"):
        loaded(source(content=decomposed, content_sha256=sha256_text(decomposed)))


def test_v5_text_normalisation_names_the_current_rendering():
    with pytest.raises(ValidationError, match="nfc-lf-v1"):
        manifest(source(text_normalisation="nfc-lf-v0"))
    with pytest.raises(ValidationError, match="eml-v1"):
        manifest(correspondence(text_normalisation="nfc-lf-v1"))


# --- V10 within the input --------------------------------------------------------------------


def test_v10_relation_targets_resolve():
    relation = {"target_source_id": "s01", "relation": "corrects"}
    m = manifest(source("s01"), source("s02", file="s02.txt", relations=[relation]))
    assert m.sources[1].relations[0].relation == "corrects"
    with pytest.raises(ValidationError, match="V10"):
        manifest(source("s02", relations=[relation]))
    with pytest.raises(ValidationError, match="itself"):
        manifest(source("s01", relations=[relation]))


def test_v10_from_source_id_resolves():
    with pytest.raises(ValidationError, match="V10"):
        manifest(answer(knowledge_basis="from_document", from_source_id="s09"))


def test_v10_a_span_in_the_input_resolves():
    with pytest.raises(ValidationError, match="V10"):
        manifest(
            source(
                written_at=time_span("06:00", TEXT.index("06:00"))
                | {"span": {"source_id": "s09", "char_start": 0, "char_end": 5, "quote": "06:00"}}
            )
        )


def test_v10_a_span_with_another_hash_is_refused_on_disk():
    written = time_span("06:00", TEXT.index("06:00"), content_sha256="0" * 64)
    with pytest.raises(ValidationError, match="another text"):
        manifest(source(written_at=written))


def test_input_span_is_checked_against_the_loaded_text():
    start = TEXT.index("06:00")
    good = time_span(
        "06:00", start, prefix="Godzina ", suffix="\n", content_sha256=sha256_text(TEXT)
    )
    assert loaded(source(content=TEXT, written_at=good)).sources[0].written_at is not None
    for bad in (
        time_span("06:00", start + 1),  # offsets one off
        time_span("06:00", start, prefix="Minuta "),  # context that is not there
        time_span("06:00", start, suffix="x"),
    ):
        with pytest.raises(ValidationError, match="does not match its text"):
            loaded(source(content=TEXT, written_at=bad))
    beyond = time_span("06:00", 10_000)
    with pytest.raises(ValidationError, match="does not match its text"):
        loaded(source(content=TEXT, written_at=beyond))


# --- V13: no identity outside content --------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"title_as_written": "Karta ${pacjent_nazwisko}"}, "placeholder"),
        ({"title_as_written": "Karta HM-CANARY-0b9e"}, "marker"),
        ({"title_as_written": "PESEL 44051401359"}, "PESEL"),
        ({"author": {"as_written": "lek. ${lekarz_1}"}}, "placeholder"),
        ({"doc_type_label": "x 12345678901", "doc_type": "other"}, "PESEL"),
    ],
)
def test_v13_identity_outside_content_is_refused(changes, message):
    with pytest.raises(ValidationError, match=message):
        manifest(source(**changes))


def test_v13_names_the_field_and_not_the_value():
    with pytest.raises(ValidationError, match="title_as_written holds") as caught:
        manifest(source(title_as_written="Karta ${pacjent_nazwisko}"))
    assert "case.sources[0].title_as_written" in str(caught.value)
    assert "pacjent_nazwisko" not in str(caught.value)


def test_v13_covers_the_case_header():
    with pytest.raises(ValidationError, match=r"case\.title holds"):
        manifest(title="Przypadek ${pacjent_nazwisko}")


def test_v13_allows_identity_placeholders_in_content():
    assert "${pacjent_nazwisko}" in loaded().content_of("s01")


def test_v13_eleven_digits_only_as_a_run():
    # A date, a time and a 10-digit number are not PESEL-like.
    assert manifest(title="Przypadek 2026-03-16 0213 1234567890").title


# --- V15: the ingest window (a warning) ------------------------------------------------------


def test_v15_small_source_gives_no_warning():
    assert oversized_sources(loaded()) == ()


def test_v15_warns_only_above_the_budget():
    at_budget = "a" * (SOURCE_TOKEN_BUDGET * CHARS_PER_TOKEN)
    assert oversized_sources(loaded(source(content=at_budget))) == ()
    over = at_budget + "a"
    (warning,) = oversized_sources(loaded(source(content=over)))
    assert warning.estimated_tokens == SOURCE_TOKEN_BUDGET + 1


def test_v15_large_source_gives_a_warning_even_as_a_part():
    big = "a" * (SOURCE_TOKEN_BUDGET * CHARS_PER_TOKEN + 1)
    case_input = loaded(
        source(content=big, part={"index": 1, "total": 2}),
        source("s02", content=TEXT, file="s02.txt"),
    )
    (warning,) = oversized_sources(case_input)
    assert warning.source_id == "s01"
    assert warning.declares_part


def test_v15_budget_is_a_parameter():
    assert oversized_sources(loaded(), budget=1)[0].source_id == "s01"


# --- Value checks inside sources -------------------------------------------------------------


def test_part_index_within_total():
    with pytest.raises(ValidationError, match="greater than total"):
        manifest(source(part={"index": 3, "total": 2}))


def test_covers_start_after_end_is_refused():
    later = SENT | {"start": "2026-03-17T00:00:00+01:00", "end": "2026-03-17T00:00:00+01:00"}
    with pytest.raises(ValidationError, match="covers starts after it ends"):
        manifest(source(covers={"start": later, "end": SENT}))
