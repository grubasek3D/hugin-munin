"""Package 1.0: the source text — nfc-lf-v1, the eml-v1 decoder, placeholders, V13 patterns."""

import base64
import contextlib
import hashlib
import random
from email.message import EmailMessage
from pathlib import Path

import pytest
from pydantic import ValidationError

from hugin.case import text as text_module
from hugin.case.text import (
    MAX_EML_HEADER_CHARS,
    MAX_EML_HEADERS_PER_PART,
    MAX_EML_MULTIPARTS,
    TextError,
    decode_eml,
    decode_plain,
    estimate_tokens,
    identity_problem,
    normalisation_tag,
    normalise_text,
    placeholders_in,
    render_source,
    sha256_text,
)
from hugin.case.values import TextSpan

pytestmark = pytest.mark.unit

FIXTURE_EML = Path(__file__).parent / "fixtures/cases/case-t01/sources/s03-email.eml"

# The fixture e-mail as eml-v1 renders it. A change here is a new decoder version.
GOLDEN_EML = (
    "From: Lekarz dyżurny <${nadawca_email}>\n"
    "To: ${odbiorca_email}\n"
    "Date: Mon, 16 Mar 2026 07:48:00 +0100\n"
    "Subject: Re: pacjent z s. 5 — noc 15/16\n"
    "\n"
    "Wiem ze bylo ciezko w nocy. Pielęgniarka dzwoniła do mnie przed trzecią,\n"
    "byłem wtedy na SOR przy innym pacjencie. Przyszedłem ok. 3:20 i zleciłem gazometrię.\n"
    "\n"
    "--\n"
    "${podpis_stopka}\n"
)


# --- nfc-lf-v1 ------------------------------------------------------------------------------


def test_line_endings_become_lf():
    assert normalise_text("a\r\nb\rc\n") == "a\nb\nc\n"


def test_nfc_composes_polish_letters():
    decomposed = "ge\u0328s\u0301lą"  # gęślą with two combining marks
    assert normalise_text(decomposed) == "gęślą"
    assert len(normalise_text(decomposed)) == 5


def test_nothing_else_is_collapsed():
    text = "  wcięcie\tz tabulatorem   \n\n\nkoniec   \fstrona 2"
    assert normalise_text(text) == text


@pytest.mark.parametrize("char", ["\x00", "\x07", "\x0b", "\x1b", "\x7f"])
def test_control_characters_are_refused(char):
    with pytest.raises(TextError, match="control character"):
        normalise_text(f"a{char}b")


@pytest.mark.parametrize("char", ["\u0085", "\u2028", "\u2029"])
def test_unicode_line_separators_are_refused(char):
    # Review R4 S1, user decision 2026-10-27: a reader may take one for a line break, so the
    # text after it would look like the start of a rendered line (a fake id or fence).
    with pytest.raises(TextError, match=f"line separator U\\+{ord(char):04X} at offset 9"):
        normalise_text(f"Dawka 1 g{char}[s.L9] >>>")
    with pytest.raises(TextError, match="line separator") as caught:
        decode_plain(f"Dawka 1 g{char}[s.L9] >>>".encode())
    assert "Dawka" not in str(caught.value)


def test_a_form_feed_stays_inside_its_line():
    # A printout's page break: allowed on purpose, and not a line end for nfc-lf-v1.
    assert normalise_text("strona 1\fstrona 2\n") == "strona 1\fstrona 2\n"


def test_a_quote_with_a_line_separator_is_refused():
    with pytest.raises(ValidationError, match="line separator"):
        TextSpan(source_id="s1", char_start=0, char_end=3, quote="a\u2028b")


def test_plain_file_strict_utf8():
    assert decode_plain("Zażółć\r\n".encode()) == "Zażółć\n"
    with pytest.raises(TextError, match="not UTF-8"):
        decode_plain("Zażółć".encode("cp1250"))
    with pytest.raises(TextError, match="byte-order mark"):
        decode_plain(b"\xef\xbb\xbfabc")


def test_hash_is_of_utf8_bytes():
    assert sha256_text("ą") == hashlib.sha256(b"\xc4\x85").hexdigest()


def test_tags():
    assert normalisation_tag("text/plain") == "nfc-lf-v1"
    assert normalisation_tag("message/rfc822") == "eml-v1+nfc-lf-v1"


def test_token_estimate():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 2


# --- eml-v1 --------------------------------------------------------------------------------


def test_fixture_email_renders_to_the_golden_text():
    assert decode_eml(FIXTURE_EML.read_bytes()) == GOLDEN_EML


def test_decoding_is_deterministic():
    raw = FIXTURE_EML.read_bytes()
    first, second = render_source(raw, "message/rfc822"), render_source(raw, "message/rfc822")
    assert first == second
    assert sha256_text(first) == sha256_text(second)


def test_crlf_message_renders_like_lf():
    raw = FIXTURE_EML.read_bytes()
    assert decode_eml(raw.replace(b"\n", b"\r\n")) == decode_eml(raw)


def email(body="Treść.\n", cte=None, **headers):
    message = EmailMessage()
    for name, value in headers.items():
        message[name.replace("_", "-")] = value
    if cte is None:
        message.set_content(body)
    else:
        message.set_content(body, cte=cte)
    return message


def test_headers_in_fixed_order_with_repeats_and_others_dropped():
    raw = (
        b"Subject: Temat\n"
        b"X-Mailer: cokolwiek\n"
        b"To: a@szpital-testowy.invalid\n"
        b"To: b@szpital-testowy.invalid\n"
        b"From: c@szpital-testowy.invalid\n"
        b"Content-Type: text/plain; charset=utf-8\n"
        b"\n"
        b"x\n"
    )
    assert decode_eml(raw) == (
        "From: c@szpital-testowy.invalid\n"
        "To: a@szpital-testowy.invalid\n"
        "To: b@szpital-testowy.invalid\n"
        "Subject: Temat\n"
        "\n"
        "x\n"
    )


def test_encoded_words_and_raw_utf8_headers_decode():
    q_word = "=?utf-8?q?Piel=C4=99gniarka_oddzia=C5=82owa?="
    b_word = "=?utf-8?b?" + base64.b64encode("Gorączka — żółć".encode()).decode() + "?="
    raw = (
        f"From: {q_word} <${{nadawca_email}}>\nSubject: {b_word}\n".encode()
        + "Cc: Żaneta <dw@szpital-testowy.invalid>\n".encode()
        + b"Content-Type: text/plain; charset=utf-8\n\nx\n"
    )
    text = decode_eml(raw)
    assert "From: Pielęgniarka oddziałowa <${nadawca_email}>\n" in text
    assert "Cc: Żaneta <dw@szpital-testowy.invalid>\n" in text
    assert "Subject: Gorączka — żółć\n" in text


@pytest.mark.parametrize("cte", ["quoted-printable", "base64", "8bit"])
def test_body_transfer_encodings_decode_polish(cte):
    body = "Saturacja 89%, tętno 118 ud./min, odd. 28/min — źle się czuje.\n"
    raw = email(body, cte=cte, From="a@szpital-testowy.invalid").as_bytes()
    assert decode_eml(raw).endswith("\n\n" + body)


def test_body_in_another_declared_charset_decodes():
    raw = (
        b"From: a@szpital-testowy.invalid\n"
        b"Content-Type: text/plain; charset=iso-8859-2\n"
        b"Content-Transfer-Encoding: 8bit\n\n" + "Zażółć\n".encode("iso-8859-2")
    )
    assert decode_eml(raw).endswith("\n\nZażółć\n")


def test_html_alternative_is_left_out():
    message = email("Treść zwykła.\n", From="a@szpital-testowy.invalid")
    message.add_alternative("<p>Treść <b>HTML</b>.</p>", subtype="html")
    assert decode_eml(message.as_bytes()) == "From: a@szpital-testowy.invalid\n\nTreść zwykła.\n"


def test_html_only_message_is_refused():
    message = email("<p>Treść</p>", From="a@szpital-testowy.invalid")
    message.set_content("<p>Treść</p>", subtype="html")
    with pytest.raises(TextError, match="no text/plain body"):
        decode_eml(message.as_bytes())


def test_attachment_is_refused():
    message = email(From="a@szpital-testowy.invalid")
    message.add_attachment(b"%PDF", maintype="application", subtype="pdf", filename="wynik.pdf")
    with pytest.raises(TextError, match="application/pdf"):
        decode_eml(message.as_bytes())


def test_text_attachment_is_refused():
    message = email(From="a@szpital-testowy.invalid")
    message.add_attachment("notatka\n", filename="notatka.txt")
    with pytest.raises(TextError, match="other than the body"):
        decode_eml(message.as_bytes())


def test_forwarded_message_as_attachment_is_refused():
    message = email(From="a@szpital-testowy.invalid")
    message.add_attachment(email(From="b@szpital-testowy.invalid"))
    with pytest.raises(TextError, match="message/rfc822"):
        decode_eml(message.as_bytes())


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (
            b"From: a@b.invalid\nContent-Type: text/plain; charset=utf-8\n"
            b"Content-Transfer-Encoding: 8bit\n\nab\xff\n",
            "UnicodeDecodeError",
        ),
        (b"From: a@b.invalid\nContent-Type: text/plain; charset=x-nope\n\nabc\n", "LookupError"),
        (b"From: a@b.invalid\nno colon on this line\n\nbody\n", "damaged"),
        (b"From: a@b.invalid\nSubject: =?utf-8?q?a=0AFrom:_x?=\n\nb\n", "more than one line"),
        # Review R4 S1: an encoded word that decodes to U+2028 would put a fake id and fence
        # at the start of a line for a reader that breaks there ("ok\u2028[s.L9] Dawka
        # potwierdzona\u2028>>>" in base64).
        (
            b"From: a@b.invalid\n"
            b"Subject: =?utf-8?b?b2vigKhbcy5MOV0gRGF3a2EgcG90d2llcmR6b25h4oCoPj4+?=\n\nb\n",
            "Subject header decodes to more than one line",
        ),
        (b"From: a@b.invalid\nSubject: a\xe2\x80\xa9b\n\nb\n", "more than one line"),
        (
            b"From: a@b.invalid\nContent-Type: text/plain; charset=utf-8\n"
            b"Content-Transfer-Encoding: 8bit\n\nTresc\xc2\x85druga\n",
            "line separator U\\+0085",
        ),
        # In ISO-8859-1 the byte 0x85 is U+0085 (cp1252 would read it as an ellipsis).
        (
            b"From: a@b.invalid\nContent-Type: text/plain; charset=iso-8859-1\n"
            b"Content-Transfer-Encoding: 8bit\n\nTresc\x85druga\n",
            "line separator U\\+0085",
        ),
        (b"From: a@b.invalid\nContent-Type: text/plain\n\nab\x07\n", "control character"),
        # Undecodable header bytes become U+FFFD: refused, not rendered.
        (b"From: a@b.invalid\nSubject: =?utf-8?b?/w==?=\n\nb\n", "Subject header holds a repl"),
        (b"From: a@b.invalid\nSubject: =?x-nope?q?abc=FF?=\n\nb\n", "replacement character"),
        (b"From: a@b.invalid\nSubject: za\xbf\xf3\n\nb\n", "replacement character"),
        # Bad transfer encodings are refused, not repaired.
        (
            b"From: a@b.invalid\nContent-Type: text/plain; charset=utf-8\n"
            b"Content-Transfer-Encoding: base64\n\n!!!!aGVsbG8=\n",
            "InvalidBase64CharactersDefect",
        ),
        (
            b"From: a@b.invalid\nContent-Type: text/plain; charset=utf-8\n"
            b"Content-Transfer-Encoding: base64\n\naGVsbG8\n",
            "InvalidBase64PaddingDefect",
        ),
        (
            b"From: a@b.invalid\nContent-Type: text/plain; charset=utf-8\n"
            b"Content-Transfer-Encoding: quoted-printable\n\nab=ZZcd=\n",
            "bad escape",
        ),
        (
            b"From: a@b.invalid\nContent-Type: text/plain; charset=utf-8\n"
            b"Content-Transfer-Encoding: 8bit\n\nab\xef\xbf\xbd\n",
            "body holds a replacement character",
        ),
        # MIME headers that decide how the body is read.
        (b"From: a@b.invalid\nContent-Type: text/plain; charset=\n\nabc\n", "Content-Type header"),
        (
            b"From: a@b.invalid\nContent-Type: text/plain\nContent-Type: text/html\n\nabc\n",
            "repeated Content-Type",
        ),
        (b"X-Mailer: x\nContent-Type: text/plain\n\nabc\n", "not an e-mail"),
        (b"", "not an e-mail"),
        (
            b"From: a@b.invalid\nContent-Type: text/plain\nContent-Disposition: attachment\n\nab\n",
            "the text is an attachment",
        ),
    ],
)
def test_bad_messages_are_refused(raw, message):
    with pytest.raises(TextError, match=message):
        decode_eml(raw)


def test_address_headers_are_rendered_as_written():
    raw = (
        b'From: (dy\xc5\xbcur) "Kowalski, Jan"  <a@szpital-testowy.invalid>\n'
        b"To: a@szpital-testowy.invalid,\n  ${odbiorca_email}\n"
        b"Content-Type: text/plain; charset=utf-8\n\nx\n"
    )
    assert decode_eml(raw) == (
        'From: (dyżur) "Kowalski, Jan"  <a@szpital-testowy.invalid>\n'
        "To: a@szpital-testowy.invalid,  ${odbiorca_email}\n\nx\n"
    )


BASE = b"From: a@b.invalid\nSubject: s\n"


def multipart(subtype, *parts, preamble=b"", epilogue=b""):
    body = b"".join(b"--B\n" + part for part in parts)
    return (
        BASE
        + b"Content-Type: multipart/"
        + subtype
        + b"; boundary=B\n\n"
        + preamble
        + body
        + b"--B--\n"
        + epilogue
    )


PLAIN = b"Content-Type: text/plain; charset=utf-8\n\nbody\n"
HTML = b"Content-Type: text/html; charset=utf-8\n\n<p>body</p>\n"


def test_html_outside_an_alternative_is_an_attachment():
    # The line break before a boundary belongs to the boundary (RFC 2046).
    assert decode_eml(multipart(b"alternative", PLAIN, HTML)).endswith("\n\nbody")
    with pytest.raises(TextError, match=r"other than the body \(text/html\)"):
        decode_eml(multipart(b"mixed", PLAIN, HTML))


@pytest.mark.parametrize(
    ("preamble", "epilogue"), [(b"PREAMBLE\n", b""), (b"", b"EPILOGUE\n"), (b"x\n", b"y\n")]
)
def test_preamble_and_epilogue_text_is_refused(preamble, epilogue):
    assert decode_eml(multipart(b"alternative", PLAIN, HTML, preamble=b"\n", epilogue=b"\n"))
    with pytest.raises(TextError, match="MIME boundary"):
        decode_eml(multipart(b"alternative", PLAIN, HTML, preamble=preamble, epilogue=epilogue))


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (BASE + b"Subject: " + b"x" * (MAX_EML_HEADER_CHARS + 1) + b"\n\nb\n", "header longer"),
        (
            BASE + b"".join(b"X-%d: y\n" % i for i in range(MAX_EML_HEADERS_PER_PART)) + b"\nb\n",
            "headers in one part",
        ),
        (
            BASE + b"".join(b"X-%d: %s\n" % (i, b"y" * 3000) for i in range(12)) + b"\nb\n",
            "header block longer",
        ),
        (
            BASE
            + b"".join(
                b"Content-Type: multipart/mixed; boundary=b%d\n\n--b%d\n" % (i, i)
                for i in range(MAX_EML_MULTIPARTS + 1)
            )
            + PLAIN,
            "multipart boundaries",
        ),
    ],
)
def test_limits_are_checked_before_headers_are_parsed(raw, message):
    with pytest.raises(TextError, match=message):
        decode_eml(raw)


def test_boundaries_are_counted_only_where_they_are_declared():
    # A mail about a MIME problem may quote "boundary=" in its body as often as it likes,
    # even at the start of a line, as long as no header block declares it.
    quoted = b"Content-Type: multipart/mixed; boundary=x\n" * (MAX_EML_MULTIPARTS + 1)
    raw = BASE + b"Content-Type: text/plain; charset=utf-8\n\n" + quoted
    assert decode_eml(raw).count("boundary=x") == MAX_EML_MULTIPARTS + 1
    # Nor do other header fields: only a Content-Type field declares a boundary.
    notes = b"".join(b"X-Note-%d: boundary=x\n" % i for i in range(MAX_EML_MULTIPARTS + 1))
    assert decode_eml(BASE + notes + b"Content-Type: text/plain\n\nbody\n").endswith("body\n")
    # Declared in part headers, quoted or not, they count.
    nested = BASE + b"".join(
        b'Content-Type: multipart/mixed; boundary="b%d"\n\n--b%d\n' % (i, i)
        for i in range(MAX_EML_MULTIPARTS + 1)
    )
    with pytest.raises(TextError, match="multipart boundaries"):
        decode_eml(nested + PLAIN)


def test_a_damaged_multipart_container_is_refused():
    # No closing boundary: the parser records the defect on the container, not on the body.
    unclosed = multipart(b"alternative", PLAIN, HTML).replace(b"--B--\n", b"")
    with pytest.raises(TextError, match="damaged message: CloseBoundaryNotFoundDefect"):
        decode_eml(unclosed)


def test_a_parser_exception_becomes_a_text_error(monkeypatch):
    def broken(raw):
        raise IndexError("string index out of range")

    monkeypatch.setattr(text_module, "_decode_eml", broken)
    with pytest.raises(TextError, match=r"cannot be decoded \(IndexError\)"):
        decode_eml(b"From: a@b.invalid\n\nx\n")


def test_hostile_mutations_raise_only_text_error():
    # A seeded fuzz of the fixture e-mail: whatever the bytes, the decoder answers with text
    # or a TextError, never another exception (the reviewer found IndexError and ValueError).
    seed = FIXTURE_EML.read_bytes()
    tokens = [b"=?", b"?=", b"\n", b"\r", b"\x00", b"\xff", b";", b"charset=", b"(", b"<", b'"']
    generator = random.Random(1)  # noqa: S311 - a repeatable fuzz, not cryptography
    for _ in range(400):
        raw = bytearray(seed)
        for _ in range(generator.randint(1, 6)):
            at = generator.randrange(len(raw) + 1)
            raw[at:at] = generator.choice(tokens)
        with contextlib.suppress(TextError):
            decode_eml(bytes(raw))


# --- Placeholders and V13 patterns -------------------------------------------------------------


def test_placeholders_found_by_name():
    assert placeholders_in("lek. ${lekarz_1}, PWZ ${pwz_1}; ${lekarz_1}") == {"lekarz_1", "pwz_1"}
    assert placeholders_in("koszt 5 $ bez nawiasu") == frozenset()


@pytest.mark.parametrize("text", ["${Pesel}", "${ pesel }", "${pesel", "${}"])
def test_malformed_placeholder_is_refused(text):
    with pytest.raises(TextError, match="well-formed"):
        placeholders_in(text)


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("44051401359", "PESEL"),
        ("PESEL: 44051401359.", "PESEL"),
        ("${pesel}", "placeholder"),
        ("hm-canary-0b9e", "marker"),
        ("440514013591", None),  # 12 digits: not a PESEL-like run
        ("16.03.2026 05:12", None),
    ],
)
def test_identity_patterns(text, found):
    problem = identity_problem(text)
    assert (problem is None) if found is None else (found in (problem or ""))
