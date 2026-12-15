"""The words of a candidate's statement: the per-language word lists and the lexical check
(design note ``tech/candidates-v1.md`` §3, §5.4, §10 invariant 2; package 1.7, step A3).

Per language, in code (§2.2), never in the typing file:

- ``NEGATION_WORDS``: the matcher's guard (§3). A stem hit with one of them up to
  ``GUARD_WORDS`` words before it, in the same clause of the sentence, does not count
  ("anestezjologa nie wezwano"). Since the second rework (independent test, 2026-12-13) the
  words are ``nie``, ``bez``, ``ani``, ``nigdy``, the forms of ``brak`` (brak, braku, brakuje,
  brakowało) and of ``żaden`` (żaden, żadna, żadne, żadnego, żadnej, żadnych, żadnym, żadną,
  żadnemu). A negation may also follow the stem in Polish ("powiadomienie nie zostało
  wykonane"): ``nie`` up to ``GUARD_WORDS`` words after the hit, in the same clause, followed at
  once by a verbal form of ``NEGATED_AFTER`` (zostało, został, wykonano, odbyło, nastąpiło,
  było and their forms), refuses it too. What the guard cannot see: a negation further away or
  in another clause, a negation by meaning ("odmówiono", "pominięto", "zaniechano"), a ``nie``
  after the stem with another verb, and a double negation ("braku wezwania nie stwierdzono" is
  refused, though it may mean the call was made). A clause ends at a comma, a semicolon, a
  colon, ``!`` or ``?``, a dash (an en or em dash, or a hyphen between spaces), or a full stop
  that ends a sentence: one followed by a capital letter, a digit or the end of the text. A
  full stop after an abbreviation, followed by a small letter ("brak pobr. posiewu"), ends
  nothing. So "Bez poprawy, lekarz zbadał pacjenta" keeps its match (A3 rework, 2026-12-13).
- ``JUDGEMENT_PATTERNS``: the judgement stems of §5.4 (unik, zapobie, przyczyn, win, zaniedb,
  błąd, powin, należał, dopiero, spóźn, za późno), ``błęd``, the stem of błąd's other cases
  (błędu, błędem), which ``błąd`` alone does not start. For event labels and the tool's own
  templates the second rework adds ``EXTENDED_JUDGEMENT_PATTERNS``: opóźn, niedopatrz, zaniech,
  przeocz, spóźn and the phrase "zbyt późn…"; a clause's own conditions and limit word keep the
  §5.4 list, because they quote the procedure ("pobranie opóźniłoby podanie antybiotyku").
- ``ADDRESS_PATTERNS``: forms of address (pan, pani, dr): always person words.
- ``ROLE_PATTERNS``: the role words of ``vocabularies.yaml``, one pattern per noun of the role
  labels that names a person or a body; a pattern leaves out the common words that only start
  like it (``pielęgniarstwo``, ``diagnostyka``, ``badanie patomorfologiczne``, ``osobno``). A
  test keeps every role of the vocabulary covered. ``PERSON_PATTERNS`` is both lists.

``wording_problems`` checks a text the tool writes (a template, an event label, a condition):
V13 (``identity``), the judgement patterns (``judgement``) and, when asked, person words
(``person``). With ``role_words=True`` a role word is a person word (D209, for stage 2's model
sentence). With ``role_words=False`` a role word may stand; a form of address still counts.
With ``names=True`` (event labels, in both settings of the label switch) a word that may be a
name counts too: any word after the first that starts with a capital letter, and any word in
capitals, unless it is a term of ``ALLOWED_CAPITALISED`` (NEWS2, OAiIT, SOR and the like). So
"powiadomienie Kowalskiego", "zbadał Kowalski", "wezwanie lekarza ŻÓŁTEGO" and an initial
("A. K.") are refused, wherever they stand. What it cannot see: a name in small letters, and
a name as the label's first word in sentence case ("Kowalski zbadał"). It names codes only,
never the word it found, so its result can be logged. Stage 2's sentence screen (§5.4:
numbers, form, the case's person keys) builds on it.

Every pattern is matched at the start of a word of ``fold(text)`` (NFC, lower case); a pattern
that ends in ``$`` must match the whole word.
"""

import bisect
import re
import unicodedata
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final, Literal

from hugin.case.text import identity_problem
from hugin.deviations.typing_format import fold

LANGUAGE: Final = "pl"
# §3: "a stem with nie, brak or bez up to three words before it".
GUARD_WORDS: Final = 3
_WORD: Final = re.compile(r"[^\W_]+")
# Where a clause of a sentence ends, for the negation guard (see the module's docstring).
_CLAUSE_END: Final = re.compile(
    r"[,;:!?\u2013\u2014]|(?<=\s)-(?=\s)|\.(?=\s+[A-ZĄĆĘŁŃÓŚŹŻ0-9]|\s*$)"
)
NEGATION_WORDS: Final[Mapping[str, frozenset[str]]] = MappingProxyType(
    {
        "pl": frozenset(
            {
                "nie",
                "bez",
                "ani",
                "nigdy",
                "brak",
                "braku",
                "brakuje",
                "brakowało",
                "żaden",
                "żadna",
                "żadne",
                "żadnego",
                "żadnej",
                "żadnych",
                "żadnym",
                "żadną",
                "żadnemu",
            }
        )
    }
)
# A negation after the stem: "nie" (``NEGATION_AFTER``) followed at once by one of these.
NEGATION_AFTER: Final[Mapping[str, str]] = MappingProxyType({"pl": "nie"})
NEGATED_AFTER: Final[Mapping[str, frozenset[str]]] = MappingProxyType(
    {
        "pl": frozenset(
            {
                "zostało",
                "został",
                "została",
                "zostały",
                "zostali",
                "wykonano",
                "wykonane",
                "wykonany",
                "wykonana",
                "przeprowadzono",
                "dokonano",
                "odbyło",
                "odbył",
                "odbyła",
                "nastąpiło",
                "nastąpił",
                "nastąpiła",
                "było",
                "był",
                "była",
            }
        )
    }
)

# Capitalised words a label may hold: clinical abbreviations and terms of the vocabulary
# (grid parameters, units, scales), never a name. Compared as written.
ALLOWED_CAPITALISED: Final[Mapping[str, frozenset[str]]] = MappingProxyType(
    {
        "pl": frozenset(
            {
                "NEWS",
                "NEWS2",
                "OAiIT",
                "OAIT",
                "OIT",
                "OIOM",
                "SOR",
                "IP",
                "SBAR",
                "AVPU",
                "ACVPU",
                "GCS",
                "Glasgow",
                "RASS",
                "PEEP",
                "BIS",
                "EtCO2",
                "SpO2",
                "FiO2",
                "CO2",
                "CTK",
                "MAP",
                "OCZ",
                "EKG",
                "KTG",
                "RTG",
                "TK",
                "USG",
                "MRI",
                "HIS",
                "IOD",
                "ZRM",
                "SLDS",
                "OKK",
                "Aldrete",
            }
        )
    }
)


def _compiled(patterns: Sequence[str]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(pattern) for pattern in patterns)


# Matched against each word alone; a phrase is in ``JUDGEMENT_PHRASES``.
JUDGEMENT_PATTERNS: Final[Mapping[str, tuple[re.Pattern[str], ...]]] = MappingProxyType(
    {
        "pl": _compiled(
            (
                r"unik",
                r"zapobie",
                r"przyczyn",
                r"win",
                r"zaniedb",
                r"błąd",
                r"błęd",
                r"powin",
                r"należał",
                r"dopiero",
                r"spóźn",
            )
        )
    }
)
# Phrases: each word of the phrase starts the word at its place ("za późno").
JUDGEMENT_PHRASES: Final[Mapping[str, tuple[tuple[str, ...], ...]]] = MappingProxyType(
    {"pl": (("za", "późno"),)}
)
# Added in the second rework for labels and the tool's templates (``extended=True``), not for a
# clause's own words (its conditions and limit word): "pobranie opóźniłoby podanie
# antybiotyku" states a procedure's exception, not a judgement of care.
EXTENDED_JUDGEMENT_PATTERNS: Final[Mapping[str, tuple[re.Pattern[str], ...]]] = MappingProxyType(
    {"pl": _compiled((r"opóźn", r"niedopatrz", r"zaniech", r"przeocz", r"spóźn"))}
)
EXTENDED_JUDGEMENT_PHRASES: Final[Mapping[str, tuple[tuple[str, ...], ...]]] = MappingProxyType(
    {"pl": (("zbyt", "późn"),)}
)

ADDRESS_PATTERNS: Final[Mapping[str, tuple[re.Pattern[str], ...]]] = MappingProxyType(
    {
        "pl": _compiled(
            (
                r"pan(a|u|em|ie|owie|ów|om)?$",
                r"pani(ą|e)?$",
                r"państw(o|a|u|em)$",
                r"dr$",
                r"doktor",
            )
        )
    }
)

ROLE_PATTERNS: Final[Mapping[str, tuple[re.Pattern[str], ...]]] = MappingProxyType(
    {
        "pl": _compiled(
            (
                r"lekarz",
                r"pielęgniar(?!stw|sk)",
                r"położn(?!ictw|icz)",
                r"ordynator",
                r"kierownik",
                r"dyrektor",
                r"prezes",
                r"zastępc",
                r"konsultant",
                r"specjali(st(?!yczn)|ś)",
                r"anestezjolo(g(?!iczn|ii|ia)|dz)",
                r"operator",
                r"patomorfolo(g(?!iczn|ii|ia)|dz)",
                r"farmaceu(?!tyczn)",
                r"inżynier",
                r"informaty(k|c(?!zn))",
                r"administrator",
                r"statysty(k|c(?!zn))",
                r"pracowni(k|cy)",
                r"psycholo(g(?!iczn|ii|ia)|dz)",
                r"inspektor",
                r"zesp[oó][lł]",
                r"rad(a|y|zie|ę|ą)$",
                r"podmiot",
                r"lider",
                r"osob(a|y|ie|ę|ą|om|ami|ach)$",
                r"osób$",
                r"klinicy[sś]",
                r"pełnomocni(k|cy|czk)",
                r"rzeczni(k|cy|czk)",
                r"koordynator",
                r"sekretar(k|ek)",
                r"ratowni(k|cy|czk)",
                r"diagnost(a|y|ę|ą|ów|om|ami|ach)$",
                r"diagnośc",
            )
        )
    }
)
PERSON_PATTERNS: Final[Mapping[str, tuple[re.Pattern[str], ...]]] = MappingProxyType(
    {lang: ADDRESS_PATTERNS[lang] + ROLE_PATTERNS[lang] for lang in ADDRESS_PATTERNS}
)

type WordingCode = Literal["identity", "judgement", "person"]


def words(text: str) -> tuple[str, ...]:
    """The words of ``text`` after ``fold``: runs of letters and digits."""
    return tuple(_WORD.findall(fold(text)))


def clause_words(text: str) -> tuple[tuple[str, int], ...]:
    """Each word of ``text``, folded, with the number of the sentence clause it stands in
    (see the module's docstring for where a clause ends)."""
    plain = unicodedata.normalize("NFC", text)
    ends = [found.start() for found in _CLAUSE_END.finditer(plain)]
    return tuple(
        (fold(found.group()), bisect.bisect_right(ends, found.start()))
        for found in _WORD.finditer(plain)
    )


def may_be_a_name(text: str, language: str = LANGUAGE) -> bool:
    """A word after the first that starts with a capital letter, or a word in capitals
    anywhere, that is not an allowed term (``ALLOWED_CAPITALISED``)."""
    raw = _WORD.findall(unicodedata.normalize("NFC", text))
    allowed = ALLOWED_CAPITALISED[language]
    return any(
        word not in allowed and word[0].isupper() and (at > 0 or (len(word) > 1 and word.isupper()))
        for at, word in enumerate(raw)
    )


def _hits(found: Sequence[str], patterns: Sequence[re.Pattern[str]]) -> bool:
    return any(pattern.match(word) for word in found for pattern in patterns)


def _phrase(found: Sequence[str], phrases: Sequence[Sequence[str]]) -> bool:
    return any(
        all(word.startswith(part) for word, part in zip(found[at:], phrase, strict=False))
        for phrase in phrases
        for at in range(len(found) - len(phrase) + 1)
    )


def wording_problems(
    text: str,
    *,
    person: bool = True,
    role_words: bool = True,
    names: bool = False,
    extended: bool = True,
    language: str = LANGUAGE,
) -> tuple[WordingCode, ...]:
    """What ``text`` holds that the tool's words must not: codes only, in a fixed order.
    ``person``: look for person words at all; ``role_words``: a role word alone is one;
    ``names``: a word that may be a name is one (``may_be_a_name``); ``extended``: the
    judgement stems of the second rework count too (``EXTENDED_JUDGEMENT_PATTERNS``)."""
    found = words(text)
    codes: list[WordingCode] = []
    if identity_problem(text) is not None:
        codes.append("identity")
    patterns = JUDGEMENT_PATTERNS[language]
    phrases = JUDGEMENT_PHRASES[language]
    if extended:
        patterns += EXTENDED_JUDGEMENT_PATTERNS[language]
        phrases += EXTENDED_JUDGEMENT_PHRASES[language]
    if _hits(found, patterns) or _phrase(found, phrases):
        codes.append("judgement")
    if person and (
        _hits(found, ADDRESS_PATTERNS[language])
        or (role_words and _hits(found, ROLE_PATTERNS[language]))
        or (names and may_be_a_name(text, language))
    ):
        codes.append("person")
    return tuple(codes)


def negated(found: Sequence[tuple[str, int]], at: int, language: str = LANGUAGE) -> bool:
    """A negation word stands up to ``GUARD_WORDS`` words before the word at ``at``, or
    ``nie`` and a form of ``NEGATED_AFTER`` follow it within ``GUARD_WORDS`` words, in the same
    sentence clause (``found`` as ``clause_words`` gives it)."""
    clause = found[at][1]
    before = any(
        word in NEGATION_WORDS[language] and where == clause
        for word, where in found[max(0, at - GUARD_WORDS) : at]
    )
    after = any(
        word == NEGATION_AFTER[language]
        and where == clause
        and following < len(found)
        and found[following][0] in NEGATED_AFTER[language]
        and found[following][1] == clause
        for following, (word, where) in enumerate(
            found[at + 1 : at + 1 + GUARD_WORDS], start=at + 2
        )
    )
    return before or after
