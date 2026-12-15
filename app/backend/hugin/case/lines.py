"""Line ids for a source's text (``text-lines-v1``) and the quote locator (``quote-locate-v1``).

Design note ``tech/ingest-v1.md`` §3.2 and §4.2. The model reads a source as its lines, each after
an id in square brackets, and cites a line id with a short verbatim quote; code finds the
quote in that line and stores the source's own text at that place, never the model's string.

``text-lines-v1``: one rendered line per line of the source text (the loader's text, so
``nfc-lf-v1`` and, for an e-mail, ``eml-v1``), in order, verbatim. Line ``n`` (from 1) gets
the id ``<prefix>.L<n>`` and renders as ``[<prefix>.L<n>] <the line>``. A blank line (only
whitespace) gets no id and renders empty; numbering still counts it, so ``L<n>`` is always
the n-th line of the source. Lines are split at ``\\n`` only: a form feed stays inside its
line, and the rendering prints a space in its place (user, 2026-10-27, "popołudnie, 4": a
reader may take it for a line break); the source text, its hash and every span keep it. The
text must be the loader's (``normalise_text`` leaves it unchanged), which also
keeps out the Unicode line separators U+0085, U+2028 and U+2029; other text is refused. The
prefix is the grid parser's (``line_prefix``), so a grid's text lines get the same ids in
``grid-render-v1``. Any change of the printed text or of an id is a new tag.

``quote-locate-v1`` (``SourceLines.locate``):

1. The line must be a non-blank line of the rendering; else ``unknown_line``.
2. No quote (``None``): the span is the whole line without the whitespace at its ends. A
   quote that is empty or only whitespace is ``not_in_line``.
3. A quote, taken as NFC with its ends stripped, is searched in that line: first as an exact
   substring; if absent, with each run of whitespace in the quote matching a run of
   whitespace in the line (Unicode whitespace as ``str.split`` sees it). Nothing else is
   folded: not case, diacritics, quotation marks, dashes, ellipses or digits.
4. Exactly one occurrence in the line: that is the span. Several: ``several_in_line``. None:
   if the same rule finds the quote exactly once in the whole source, that occurrence is the
   span and the reference counts as a corrected line; else ``not_in_line``.
5. The stored quote is ``text[start:end]``. A quote never spans lines.

Occurrences are counted at every start, overlapping ones included: ``aa`` occurs twice in
``aaa``. A match that would cut a letter from its combining marks is no occurrence. Offsets
are code points on the source text (D6), half-open. Nothing here logs or raises with case
text in the message.
"""

import hashlib
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from typing import Final, Literal

from hugin.case.text import TextError, normalise_text, sha256_text
from hugin.case.values import TextSpan

TEXT_LINES: Final = "text-lines-v1"
QUOTE_LOCATE: Final = "quote-locate-v1"

# The grid parser's rule for the start of every id of a source (hugin.grid.cells,
# ``GridText.id_prefix``): the source id as it stands up to 32 characters, else its first 21,
# a dot and 10 hex digits of its SHA-256. Kept equal by a test; the grid package may depend
# on this one, not the other way round.
MAX_PREFIX_CHARS: Final = 32

type LocateFailure = Literal["unknown_line", "several_in_line", "not_in_line"]
type Occurrence = tuple[int, int]


def line_prefix(source_id: str) -> str:
    """The start of every line id of ``source_id`` (``MAX_PREFIX_CHARS``)."""
    if len(source_id) <= MAX_PREFIX_CHARS:
        return source_id
    digest = hashlib.sha256(source_id.encode("utf-8")).hexdigest()[:10]
    return f"{source_id[:21]}.{digest}"


def printable(text: str) -> str:
    """Source text as a rendering prints it: a form feed as a space (the same length, so a
    printed line keeps the offsets of its source line)."""
    return text.replace("\x0c", " ")


def clean_ref(raw: str) -> str:
    """A line id as the model wrote it, ready for lookup: without whitespace and without one
    pair of enclosing square brackets (the model keeps the brackets it sees, B4 probe).

    The same cleaning serves every kind of reference (§4.1), grid ones included.
    """
    ref = "".join(raw.split())
    inner = ref.removeprefix("[")
    if inner != ref and inner.endswith("]"):
        return inner[:-1]
    return ref


def prepare_quote(quote: str) -> str:
    """A model's quote as the locator searches it: NFC, whitespace at the ends stripped."""
    return unicodedata.normalize("NFC", quote).strip()


def occurrences(text: str, quote: str, start: int = 0, end: int | None = None) -> list[Occurrence]:
    """Where ``quote`` occurs in ``text[start:end]`` by the matching rule of
    ``quote-locate-v1``: its exact occurrences if there are any, else its occurrences with
    each run of whitespace in it matching a run of whitespace in the text.

    ``quote`` is searched as given: pass it through ``prepare_quote`` first. An empty quote
    has no occurrence. The caller bounds the search to one line or one span; a whitespace
    run in the quote can match a line break inside the bounds. Every start counts, so
    overlapping occurrences are all returned, in order.
    """
    return _Matcher(quote).find(text, start, len(text) if end is None else end)


@dataclass(frozen=True, slots=True)
class Line:
    """One line of a source: ``text[start:end]`` without its ``\\n``. ``id`` is None for a
    blank line and for a line the rendering does not show."""

    number: int
    start: int
    end: int
    id: str | None


@dataclass(frozen=True, slots=True)
class Located:
    """A quote found: the span ``[start, end)`` lies in line ``line``. ``corrected``: the
    model cited another line, and the quote occurs exactly once in the whole source."""

    line: int
    start: int
    end: int
    corrected: bool = False


@dataclass(frozen=True, slots=True)
class NotLocated:
    """A reference that does not resolve. ``count`` is how often the quote occurs in the
    cited line (for ``several_in_line``; 0 otherwise)."""

    reason: LocateFailure
    count: int = 0


type LocateResult = Located | NotLocated


class SourceLines:
    """The lines of one source, their ids, their rendering and the quote locator.

    ``shown``: the numbers of the lines the rendering shows, by default every line. A grid
    source shows only the lines of its text segments here; its other lines are rendered by
    ``grid-render-v1`` under other ids and cannot be cited as text lines. A blank line among
    the shown ones renders empty and has no id.
    """

    def __init__(self, source_id: str, text: str, *, shown: Iterable[int] | None = None) -> None:
        # Offsets only hold on the loader's text: refuse CRLF, NFD, a control character or a
        # Unicode line separator rather than render or search them (review R4 M7, S1).
        try:
            loaded = normalise_text(text) == text
        except TextError as exc:
            raise ValueError(f"{source_id}: not a loaded source text: {exc}") from exc
        if not loaded:
            raise ValueError(f"{source_id}: not a loaded source text (nfc-lf-v1)")
        self.source_id = source_id
        self.text = text
        self.prefix = line_prefix(source_id)
        pieces = text.split("\n") if text else []
        if text.endswith("\n"):
            pieces.pop()  # a final line break ends the last line; it does not open one
        bounds: list[tuple[int, int]] = []
        offset = 0
        for piece in pieces:
            bounds.append((offset, offset + len(piece)))
            offset += len(piece) + 1
        count = len(bounds)
        self.shown: tuple[int, ...] = (
            tuple(range(1, count + 1)) if shown is None else tuple(sorted(set(shown)))
        )
        if self.shown and not 1 <= self.shown[0] <= self.shown[-1] <= count:
            raise ValueError(f"{source_id}: a shown line number outside 1..{count}")
        self._shown_set = frozenset(self.shown)
        lines: list[Line] = []
        for number, (start, end) in enumerate(bounds, start=1):
            cited = number in self._shown_set and bool(text[start:end].strip())
            lines.append(Line(number, start, end, f"{self.prefix}.L{number}" if cited else None))
        self.lines: tuple[Line, ...] = tuple(lines)
        self._by_id = {line.id: line for line in lines if line.id is not None}

    @cached_property
    def content_sha256(self) -> str:
        return sha256_text(self.text)

    # --- text-lines-v1 -------------------------------------------------------------------

    def render_line(self, number: int) -> str:
        """Line ``number`` as the model reads it: ``[<id>] <the line>``, or empty when blank."""
        if number not in self._shown_set:
            raise ValueError(f"{self.source_id}: line {number} is not shown as a text line")
        line = self.lines[number - 1]
        if line.id is None:
            return ""
        return f"[{line.id}] {printable(self.text[line.start : line.end])}"

    def render(self) -> str:
        """The shown lines, in order, one per rendered line, joined by ``\\n``."""
        return "\n".join(self.render_line(number) for number in self.shown)

    def line(self, ref: str) -> Line | None:
        """The citable line a reference names (``clean_ref`` applied), or None."""
        return self._by_id.get(clean_ref(ref))

    # --- quote-locate-v1 -----------------------------------------------------------------

    def locate(self, ref: str, quote: str | None) -> LocateResult:
        """Resolve a reference ``{line, quote}`` to a span by ``quote-locate-v1``.

        Only ``quote=None`` cites the whole line. A quote that is empty or only whitespace is
        ``not_in_line``: nothing is cited by default (user decision 2026-10-27, review R4).
        """
        line = self.line(ref)
        if line is None:
            return NotLocated("unknown_line")
        if quote is None:
            start, end = _strip_bounds(self.text, line.start, line.end)
            return Located(line.number, start, end)
        needle = prepare_quote(quote)
        if not needle:
            return NotLocated("not_in_line")
        matcher = _Matcher(needle)
        found = matcher.find(self.text, line.start, line.end)
        match found:
            case [(start, end)]:
                return Located(line.number, start, end)
            case [_, _, *_]:
                return NotLocated("several_in_line", count=len(found))
        return self._elsewhere(matcher)

    def _elsewhere(self, matcher: "_Matcher") -> LocateResult:
        """Rule 4's second half: the quote once in the whole source, in a citable line."""
        everywhere = [
            (line, span)
            for line in self.lines
            for span in matcher.exact(self.text, line.start, line.end)
        ]
        if not everywhere:
            everywhere = [
                (line, span)
                for line in self.lines
                for span in matcher.relaxed(self.text, line.start, line.end)
            ]
        match everywhere:
            case [(Line(id=str()) as line, (start, end))]:
                return Located(line.number, start, end, corrected=True)
        return NotLocated("not_in_line")

    def span(self, located: Located) -> TextSpan:
        """The stored citation: the source's own text at the located place, with the hash of
        the text it was found on. Raises ``ValueError`` for a span the case model cannot hold
        (a whole line over ``QUOTE_CHARS``)."""
        return TextSpan(
            source_id=self.source_id,
            char_start=located.start,
            char_end=located.end,
            quote=self.text[located.start : located.end],
            content_sha256=self.content_sha256,
        )


class _Matcher:
    """One prepared quote: its exact form and its whitespace-relaxed pattern."""

    def __init__(self, quote: str) -> None:
        self.quote = quote
        pieces = quote.split()
        # Built from escaped pieces only: the quote is untrusted, no part of it is syntax.
        # \s is str.isspace() (and so str.split()) on str patterns; a test pins it.
        self.pattern = (
            re.compile(r"\s+".join(re.escape(piece) for piece in pieces)) if pieces else None
        )

    def find(self, text: str, start: int, end: int) -> list[Occurrence]:
        return self.exact(text, start, end) or self.relaxed(text, start, end)

    def exact(self, text: str, start: int, end: int) -> list[Occurrence]:
        found: list[Occurrence] = []
        if not self.quote:
            return found
        at = text.find(self.quote, start, end)
        while at >= 0:
            if _whole_clusters(text, at, at + len(self.quote)):
                found.append((at, at + len(self.quote)))
            at = text.find(self.quote, at + 1, end)
        return found

    def relaxed(self, text: str, start: int, end: int) -> list[Occurrence]:
        found: list[Occurrence] = []
        if self.pattern is None:
            return found
        hit = self.pattern.search(text, start, end)
        while hit is not None:
            # The quote starts and ends with a non-space, so one start has one match.
            if _whole_clusters(text, hit.start(), hit.end()):
                found.append((hit.start(), hit.end()))
            hit = self.pattern.search(text, hit.start() + 1, end)
        return found


def _whole_clusters(text: str, start: int, end: int) -> bool:
    """``[start, end)`` does not cut a letter from its combining marks or joiners: neither
    the first character of the span nor the one after it extends the character before it
    (UAX #29 rules GB9 and GB9a: a mark, ZWNJ, ZWJ). A match that would split one is no
    occurrence; NFC composes the Polish letters, so this bites only on marks without a
    composed form (review R4 M8). Hangul, emoji-modifier and regional-indicator sequences
    are not checked."""
    return not _extends(text[start]) and (end == len(text) or not _extends(text[end]))


def _extends(char: str) -> bool:
    return unicodedata.category(char).startswith("M") or char in "\u200c\u200d"


def _strip_bounds(text: str, start: int, end: int) -> Occurrence:
    """``[start, end)`` without the whitespace at its ends (as ``str.strip`` sees it)."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end
