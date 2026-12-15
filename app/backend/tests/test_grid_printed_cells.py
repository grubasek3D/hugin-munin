"""``IdTable.printed``, checked a second way (the first is ``check_printed`` in
``tests/test_grid_render.py``): each line of every rendering is rebuilt from the id table alone
(its labels and their printed words) and must equal the line the renderer printed; the
resolution of a reference does not read ``printed``; the printed words hold no form feed.

Rendering text identical to the golden files is pinned by ``test_grid_render.py``.
"""

import dataclasses
import re

import pytest

from hugin.grid.orders import FIXED_HEADERS
from hugin.grid.render import GridRendering, Refused, Resolved
from tests.test_grid_render import canonical_references, cases, line_of, renderings  # noqa: F401

pytestmark = pytest.mark.unit


def expected_line(rendering: GridRendering, line_id: str) -> re.Pattern[str]:
    """A pattern for the whole line, built from the id table alone: its labels in order, each
    with the words printed for its cell. Where the table cannot know them (the line's head, an
    order's number, an entry's ``eN`` mark and planned hour) the pattern allows them."""
    table = rendering.table
    line = table.lines[line_id]
    pieces = []
    for label, slot in line.slots.items():
        words = [table.printed[slot.entries[n]] for n in sorted(slot.entries)]
        if line.kind == "column":
            pieces.append(re.escape(f"{label} {words[0]}"))
        elif label in FIXED_HEADERS:
            pieces.append(re.escape(f"{label}: {words[0]}"))
        else:
            marked = [r"(?:e\d+ )?(?:\([0-9:]+\) )?" + re.escape(w) for w in words]
            pieces.append(re.escape(f"{label}: ") + "; ".join(marked))
    if line.kind == "column":
        return re.compile(re.escape(f"[{line_id}] ") + r".+? \| " + "; ".join(pieces))
    return re.compile(re.escape(f"[{line_id}] ") + r"[^|]+ \| " + " \\| ".join(pieces))


def test_every_line_is_rebuilt_from_the_printed_words_alone(renderings):  # noqa: F811
    checked = 0
    for name, (_, rendering) in renderings.items():
        for line_id, line in rendering.table.lines.items():
            if line.kind not in ("column", "order"):
                continue
            text = line_of(rendering, line_id)
            assert expected_line(rendering, line_id).fullmatch(text), (name, line_id)
            checked += 1
    assert checked > 100  # case 1's five grids, the worked examples and case-t01


def test_every_observation_has_printed_words_that_are_not_empty(renderings):  # noqa: F811
    for name, (result, rendering) in renderings.items():
        printed = rendering.table.printed
        assert set(printed) == {o.observation_id for o in result.observations}, name
        assert all(words.strip() for words in printed.values()), name
        assert not any("\x0c" in words or "\n" in words for words in printed.values()), name


def test_resolution_does_not_read_the_printed_words(renderings):  # noqa: F811
    for name, (_, rendering) in renderings.items():
        table = rendering.table
        bare = dataclasses.replace(table, printed={})
        scrambled = dataclasses.replace(table, printed=dict.fromkeys(table.printed, "x"))
        references = canonical_references(rendering)
        references += [(line, "no such label", None) for line in table.lines]
        references += [("no.such.line", None, None), (next(iter(table.lines)), None, 9)]
        for line_id, label, entry in references:
            found = table.resolve(line_id, label, entry)
            assert isinstance(found, Resolved | Refused)
            assert bare.resolve(line_id, label, entry) == found, name
            assert scrambled.resolve(line_id, label, entry) == found, name
