"""The grid parser ``grid-parser-v1`` (package 1.3a, style sheet section 3).

A wide grid document (``rendering: grid_wide_v1``) is read by code, not by the model, into
``Observation`` objects of the case model, one per cell, each citing the exact span of its
cell; the gaps against the ordered frequency are computed here too. Modules:

- ``cells``: the shared grammar (lines, tables, cells, corrections, signatures, values);
- ``timegrid``: grids with a time axis (G1, the OAiIT variant, G3, G4) and the gaps;
- ``orders``: the order sheet (G2) and its execution checks;
- ``parser``: the entry points; ``result``: what they return;
- ``render``: ``grid-render-v1``, the text the model reads for a grid and the id table that
  resolves its references back to spans of the source (package 1.4).
"""

from hugin.grid.parser import GRID_RENDERING, observations_of, parse_case, parse_source
from hugin.grid.render import (
    RENDERING,
    GridRendering,
    IdTable,
    Refused,
    Resolved,
    Unlocated,
    render_grid,
)
from hugin.grid.result import (
    COMPONENT,
    ColumnRef,
    EntryDelay,
    FrequencySpec,
    GridResult,
    LongestInterval,
    MissedRound,
    NotCharted,
    NotMeasured,
    OrderCheck,
    Period,
    ReportItem,
    WithheldPart,
)

__all__ = [
    "COMPONENT",
    "GRID_RENDERING",
    "RENDERING",
    "ColumnRef",
    "EntryDelay",
    "FrequencySpec",
    "GridRendering",
    "GridResult",
    "IdTable",
    "LongestInterval",
    "MissedRound",
    "NotCharted",
    "NotMeasured",
    "OrderCheck",
    "Period",
    "Refused",
    "ReportItem",
    "Resolved",
    "Unlocated",
    "WithheldPart",
    "observations_of",
    "parse_case",
    "parse_source",
    "render_grid",
]
