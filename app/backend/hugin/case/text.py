"""The text a source's offsets are counted on, and the patterns the schema looks for in text.

A source file is turned into its text by a fixed, versioned rendering (D6, D11, plan 1.5):

- ``text/plain``: strict UTF-8, then ``nfc-lf-v1``.
- ``message/rfc822``: the ``eml-v1`` decoder renders the raw message as text, then
  ``nfc-lf-v1``.

``nfc-lf-v1`` turns ``\\r\\n`` and a lone ``\\r`` into ``\\n`` and applies Unicode NFC. Nothing
else is collapsed: no trimming, no tab expansion, no whitespace folding. Only ``\\n`` ends a
line: the Unicode line separators U+0085, U+2028 and U+2029 are refused. Offsets are code
points on the result. The tag of the rendering is the source's ``text_normalisation``; a new
version of any step is a new tag, so a citation computed on an older text is recognised.

Every rendering refuses what it cannot render faithfully; none repairs. A failure is always a
``TextError`` whose message names the problem, never the text.

The module also holds the text patterns of the canary convention (``${name}`` placeholders,
``HM-CANARY-`` markers) and of rule V13 (no identity outside ``content``).
"""

import hashlib
import math
import re
import unicodedata
from collections.abc import Sequence
from email import policy
from email.headerregistry import HeaderRegistry, UnstructuredHeader
from email.message import EmailMessage, Message
from email.parser import BytesParser
from typing import Literal

type MediaType = Literal["text/plain", "message/rfc822"]

TEXT_NORMALISATION = "nfc-lf-v1"
# nfc-lf-v1 was tightened on 2026-10-27 (it refuses U+0085, U+2028 and U+2029; user decision
# after review R4) without a new tag, as eml-v1 was: it refuses more, and every text it
# accepts is unchanged, so no committed hash moves.
# eml-v1 was tightened on 2026-10-26 (refuse rather than repair) without a new tag: no
# e-mail hash had been committed yet. From now on a change of output is a new tag.
EML_DECODER = "eml-v1"

# Headers of an e-mail rendered as text lines, in this order (eml-v1). Others are dropped.
EML_HEADERS = ("From", "To", "Cc", "Date", "Subject")
# MIME headers whose value decides how a part is read: a damaged or repeated one is refused.
_MIME_HEADERS = ("Content-Type", "Content-Transfer-Encoding", "Content-Disposition")


def _eml_policy() -> "policy.EmailPolicy[EmailMessage]":  # generic only in the stubs
    # The rendered headers are read as unstructured text: encoded words decoded, folding
    # removed, everything else as written. An address header is not re-formatted (its
    # comments, quotes and spacing stay), and a placeholder such as <${nadawca_email}> is
    # not a damaged address. MIME headers keep their structured classes.
    registry = HeaderRegistry()
    for name in EML_HEADERS:
        # The stubs type UnstructuredHeader as a plain mixin; the registry joins it with
        # BaseHeader at run time, which is what the stdlib's own default map does.
        registry.map_to_type(name.lower(), UnstructuredHeader)  # type: ignore[arg-type]
    return policy.default.clone(header_factory=registry)


_EML_POLICY = _eml_policy()

# Limits checked before any header is parsed: the stdlib header parser is quadratic on long
# address lists and encoded words, and recursive on nested parts and comments. Each limit is
# well above what a staff e-mail needs.
MAX_EML_MULTIPARTS = 8
MAX_EML_HEADERS_PER_PART = 100
MAX_EML_HEADER_CHARS = 4_000
MAX_EML_HEADER_BLOCK_CHARS = 32_000

# C0 controls other than tab, line feed and form feed (a printout's page break), and DEL.
# No document needs them, and a NUL cannot be stored in a Postgres text column.
_FORBIDDEN_CONTROLS = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f]")
# Unicode line separators: NEL, LINE SEPARATOR, PARAGRAPH SEPARATOR. A reader (a model among
# them) may take one for a line break, so the text after it would look like the start of a
# line, such as a fake line id or fence of the ingest rendering (ingest-v1 §3.1). Refused,
# not turned into "\n", which would move every later offset. The form feed stays allowed.
_LINE_SEPARATORS = re.compile("[\u0085\u2028\u2029]")
# "=" in quoted-printable that is neither an escape (two hex digits) nor a soft line break.
_BAD_QP_ESCAPE = re.compile(r"=(?![0-9A-Fa-f]{2})(?!\r?\n)(?!\Z)")
_BOUNDARY_PARAM = re.compile(rb'boundary\s*=\s*(?:"([^"]*)"|([^\s;"]+))', re.IGNORECASE)

# A rough token estimate for the ingest-window warning (V15): code points divided by this.
# The real ratio depends on the model's tokenizer and is measured in package 1.4; 3 is a
# guess for Polish clinical text that errs towards warning early.
CHARS_PER_TOKEN = 3

MARKER_PREFIX = "HM-CANARY-"
# ``${name}`` as in testdata/canary and the style sheet (1.7). Lower case, digits, underscore.
PLACEHOLDER = re.compile(r"\$\{([a-z_][a-z0-9_]*)\}")
PLACEHOLDER_NAME = r"^[a-z_][a-z0-9_]*$"

# Rule V13: what must not appear in any field other than a source's ``content``. Names and
# addresses have no reliable pattern; the canary convention keeps them inside ``content``.
_IDENTITY_PATTERNS = (
    ("a PESEL-like run of 11 digits", re.compile(r"(?<!\d)\d{11}(?!\d)")),
    ("a canary placeholder", re.compile(r"\$\{")),
    ("a canary marker", re.compile(re.escape(MARKER_PREFIX), re.IGNORECASE)),
)


class TextError(ValueError):
    """A file cannot be turned into source text by the declared rendering."""


def normalise_text(text: str) -> str:
    """``nfc-lf-v1``: line endings to ``\\n``, then NFC. Raises ``TextError`` on a control
    character no document needs and on a Unicode line separator, instead of dropping it."""
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    found = _FORBIDDEN_CONTROLS.search(text)
    if found is not None:
        raise TextError(f"control character U+{ord(found.group()):04X} at offset {found.start()}")
    found = _LINE_SEPARATORS.search(text)
    if found is not None:
        raise TextError(
            f"line separator U+{ord(found.group()):04X} at offset {found.start()}; "
            "only a line feed ends a line"
        )
    return text


def decode_plain(raw: bytes) -> str:
    """A ``text/plain`` file: strict UTF-8, then ``nfc-lf-v1``.

    A byte-order mark is refused rather than stripped: it would sit at offset 0 unseen.
    """
    if raw.startswith(b"\xef\xbb\xbf"):
        raise TextError("the file starts with a UTF-8 byte-order mark; save it without one")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TextError(f"not UTF-8 at byte {exc.start}") from exc
    return normalise_text(text)


def decode_eml(raw: bytes) -> str:
    """A raw RFC 822 message rendered as text (``eml-v1``), then ``nfc-lf-v1``.

    The rendering is the headers of ``EML_HEADERS`` that the message has, one line each as
    ``Name: value`` (encoded words decoded, line folding removed, the value otherwise as
    written; a repeated header gives one line per occurrence), an empty line, and the
    ``text/plain`` body with its transfer encoding and charset decoded. Parsed by the stdlib
    ``email`` package (``policy.default``, the five headers as unstructured text); the golden
    test pins the output, so a Python upgrade that changes it shows as a failing test and a
    new decoder version.

    Refused, never repaired: more declared multipart boundaries or longer headers than the
    limits above; a message with none of the five headers; any defect the parser records on
    a part or on a rendered or MIME header; a repeated MIME header; a header value that
    decodes to a line break or a Unicode line separator (it would fake a line of the
    rendering); a replacement character
    (U+FFFD) in a header or the body, which is what undecodable bytes become; base64 with
    bad characters or padding, and quoted-printable with a bad escape; body bytes that do not
    decode in the declared charset, or an unknown charset; no ``text/plain`` body (an
    HTML-only message: turning HTML into text is a rendering of its own, not built); any
    other part, such as an attachment or a forwarded message (save it as its own source with
    the relation ``attachment_to``); text before the first or after the last MIME boundary
    (a preamble or an epilogue). An HTML alternative of the plain body is the same message
    and is left out.
    """
    if _declared_boundaries(raw) > MAX_EML_MULTIPARTS:
        raise TextError(f"more than {MAX_EML_MULTIPARTS} multipart boundaries")
    try:
        return _decode_eml(raw)
    except TextError:
        raise
    except Exception as exc:
        # The email package raises IndexError, ValueError, RecursionError and others on
        # hostile input. Any of them means the message cannot be rendered faithfully.
        raise TextError(f"the message cannot be decoded ({type(exc).__name__})") from exc


def _declared_boundaries(raw: bytes) -> int:
    """How many multipart boundaries the message declares, counted where MIME declares them:
    in the Content-Type header of the message and of each part (a header block opens the
    message and follows each boundary line). Body text that mentions "boundary=" does not
    count. Read before parsing, so a deeply nested message is refused cheaply.
    """
    count = 0
    boundaries: set[bytes] = set()
    header: list[bytes] | None = []
    for line in [*raw.splitlines(), b""]:
        if header is None:
            if line.startswith(b"--") and line.rstrip()[2:] in boundaries:
                header = []  # the header block of the next part
            continue
        if line.strip():
            header.append(line)
            continue
        for value in _content_type_values(header):
            declared = _BOUNDARY_PARAM.search(value)
            if declared is not None:
                count += 1
                boundaries.add(declared.group(1) or declared.group(2))
        header = None
    return count


def _content_type_values(lines: list[bytes]) -> list[bytes]:
    """The values of the Content-Type fields of one raw header block, unfolded."""
    fields: list[bytes] = []
    for line in lines:
        if line[:1] in (b" ", b"\t") and fields:
            fields[-1] += line
        else:
            fields.append(line)
    return [
        value
        for name, _, value in (field.partition(b":") for field in fields)
        if name.strip().lower() == b"content-type"
    ]


def _decode_eml(raw: bytes) -> str:
    message = BytesParser(policy=_EML_POLICY).parsebytes(raw)
    if not isinstance(message, EmailMessage):
        raise TextError("the parser did not return an EmailMessage")
    for part in message.walk():
        _check_part(part)
    lines = _header_lines(message)
    if not lines:
        raise TextError(f"none of the headers {', '.join(EML_HEADERS)}: not an e-mail")
    body = message.get_body(preferencelist=("plain",))
    if not isinstance(body, EmailMessage):
        raise TextError("no text/plain body (HTML only, or the text is an attachment)")
    _refuse_other_parts(message, body)
    if str(body.get("Content-Transfer-Encoding", "")).lower() == "quoted-printable":
        payload = body.get_payload()
        if isinstance(payload, str) and _BAD_QP_ESCAPE.search(payload):
            raise TextError("quoted-printable body with a bad escape")
    try:
        text = body.get_content(errors="strict")
    except (LookupError, UnicodeDecodeError) as exc:
        raise TextError(f"the body does not decode: {type(exc).__name__}") from exc
    if body.defects:  # decoding base64 records bad characters or padding here
        raise TextError(f"damaged body: {type(body.defects[0]).__name__}")
    if not isinstance(text, str):
        raise TextError("the body is not text")
    if "\ufffd" in text:
        raise TextError("the body holds a replacement character (undecodable bytes)")
    return normalise_text("\n".join(lines) + "\n\n" + text)


def _check_part(part: Message) -> None:
    """Limits and defects of one part, checked before its headers are parsed."""
    if part.defects:
        raise TextError(f"damaged message: {type(part.defects[0]).__name__}")
    raw_headers = list(part.raw_items())
    if len(raw_headers) > MAX_EML_HEADERS_PER_PART:
        raise TextError(f"more than {MAX_EML_HEADERS_PER_PART} headers in one part")
    if sum(len(name) + len(str(value)) for name, value in raw_headers) > (
        MAX_EML_HEADER_BLOCK_CHARS
    ):
        raise TextError(f"a header block longer than {MAX_EML_HEADER_BLOCK_CHARS} characters")
    if any(len(str(value)) > MAX_EML_HEADER_CHARS for _, value in raw_headers):
        raise TextError(f"a header longer than {MAX_EML_HEADER_CHARS} characters")
    for edge in (part.preamble, part.epilogue):
        if edge is not None and edge.strip():
            raise TextError("text before the first or after the last MIME boundary")
    for name in _MIME_HEADERS:
        values = part.get_all(name) or []
        if len(values) > 1:
            raise TextError(f"a repeated {name} header")
        _check_header(name, values)


def _check_header(name: str, values: Sequence[object]) -> None:
    for value in values:
        if getattr(value, "defects", ()):
            raise TextError(f"the {name} header is damaged")
        text = str(value)
        if "\n" in text or "\r" in text or _LINE_SEPARATORS.search(text):
            raise TextError(f"the {name} header decodes to more than one line")
        if "\ufffd" in text:
            raise TextError(f"the {name} header holds a replacement character")


def _header_lines(message: EmailMessage) -> list[str]:
    lines: list[str] = []
    for name in EML_HEADERS:
        values = message.get_all(name) or []
        _check_header(name, values)
        lines.extend(f"{name}: {value}" for value in values)
    return lines


def _refuse_other_parts(message: EmailMessage, body: EmailMessage) -> None:
    for part in message.walk():
        # A forwarded message is a container too; it is refused, not searched for a body.
        if part is not message and part.get_content_maintype() == "message":
            raise TextError(f"an attached message ({part.get_content_type()}); save it apart")
        if part.is_multipart() or part is body:
            continue
        if part.get_content_type() == "text/html" and _is_alternative_of(message, part, body):
            continue
        raise TextError(f"a part other than the body ({part.get_content_type()}); save it apart")


def _is_alternative_of(message: Message, part: Message, body: Message) -> bool:
    """``part`` sits next to ``body`` in one ``multipart/alternative``."""
    for container in message.walk():
        if container.get_content_type() == "multipart/alternative":
            children = container.get_payload()
            if isinstance(children, list) and part in children and body in children:
                return True
    return False


def render_source(raw: bytes, media_type: MediaType) -> str:
    """The text of a source file, by its media type."""
    match media_type:
        case "text/plain":
            return decode_plain(raw)
        case "message/rfc822":
            return decode_eml(raw)


def normalisation_tag(media_type: MediaType) -> str:
    """The ``text_normalisation`` a source of this media type is loaded with today."""
    match media_type:
        case "text/plain":
            return TEXT_NORMALISATION
        case "message/rfc822":
            return f"{EML_DECODER}+{TEXT_NORMALISATION}"


def sha256_text(text: str) -> str:
    """The ``content_sha256`` of a text: SHA-256 of its UTF-8 bytes."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def placeholders_in(text: str) -> frozenset[str]:
    """The names of the ``${name}`` placeholders in ``text``.

    A ``${`` that does not open a well-formed placeholder raises ``TextError``: the canary
    test would not replace it, so the value behind it would go out unmarked.
    """
    found = PLACEHOLDER.findall(text)
    if text.count("${") != len(found):
        raise TextError("a '${' that is not a well-formed placeholder ${name}")
    return frozenset(found)


def identity_problem(text: str) -> str | None:
    """What V13 forbids in ``text``, named without quoting it; ``None`` when clean."""
    for what, pattern in _IDENTITY_PATTERNS:
        if pattern.search(text):
            return what
    return None
