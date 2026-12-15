"""Shared helpers of the case-building tools: read a case, render its sources (D6), parse its
grids, find a grid cell. Build-time code, not app code; it uses app/backend read only.
"""

import re
from pathlib import Path

import paths  # noqa: F401  (puts app/backend on sys.path)
import yaml

from hugin.case.manifest import CaseInput
from hugin.case.text import render_source, sha256_text
from hugin.grid.parser import GRID_RENDERING, parse_source

GROUPS = ("facts", "deviations", "defects", "time_disagreements", "traps")
G2_ORDER_COLUMNS = {1: "Zlecenie", 2: "Godz. podania", 3: "Zlecono", 4: "Odstawiono"}


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def manifest(case: Path) -> dict:
    return load_yaml(case / "manifest.yaml")


def rendered(case: Path) -> dict[str, str]:
    """source_id -> the text of render_source (D6), read straight from the files."""
    return {
        s["source_id"]: render_source(
            (case / "sources" / s["file"]).read_bytes(), s.get("media_type", "text/plain")
        )
        for s in manifest(case)["sources"]
    }


def case_input(case: Path) -> CaseInput:
    """The case as the loader would give it, with the hashes computed here, so that it
    works before (or without) the manifest's hashes."""
    man = manifest(case)
    texts = rendered(case)
    for s in man["sources"]:
        s["content"] = texts[s["source_id"]]
        s["content_sha256"] = sha256_text(s["content"])
    return CaseInput.model_validate(man)


def grid_results(case: CaseInput) -> dict:
    """source_id -> GridResult for every grid source; G2 day heads indexed for find_cell."""
    results = {
        s.source_id: parse_source(s, case.timezone)
        for s in case.sources
        if s.rendering == GRID_RENDERING
    }
    for sid, result in results.items():
        if result.convention == "G2":
            DAY_HEADS[sid] = g2_day_heads(case.content_of(sid))
    return results


# G2 day columns by their index in the observation id (c5 is the first day).
DAY_HEADS: dict[str, dict[int, str]] = {}


def g2_day_heads(text: str) -> dict[int, str]:
    """The day heads of a G2 table, from its header row."""
    for line in text.split("\n"):
        if line.startswith("Nr ") and "|" in line:
            cells = [c.strip() for c in line.split("|")]
            return {i: c for i, c in enumerate(cells) if i >= 5}
    return {}


def find_cell(result, row: str, column: str, entry: int | None = None):
    """The observation of a grid cell, by row label (or G2 order number) and column head.

    G1, G3, G4 and the OAiIT variant: ``row`` is the label without its unit, ``column`` the
    column head. G2: ``row`` is the order number (Z-22), ``column`` one of Zlecenie, Godz.
    podania, Zlecono, Odstawiono or a day (12.02.2026), and ``entry`` the 1-based entry of a
    day cell.
    """
    hits = []
    for o in result.observations:
        if o.parameter != row:
            continue
        if result.convention != "G2":
            if o.time.as_written == column:
                hits.append(o)
            continue
        parts = o.observation_id.split(".")
        col = int(parts[3][1:])
        if col in G2_ORDER_COLUMNS:
            if G2_ORDER_COLUMNS[col] == column:
                hits.append(o)
            continue
        e = int(parts[4][1:]) if len(parts) > 4 else 1
        if DAY_HEADS[result.source_id][col] == column and (entry or 1) == e:
            hits.append(o)
    if len(hits) != 1:
        raise LookupError(f"{result.source_id}: {len(hits)} cells for {row!r} / {column!r} / {entry}")
    return hits[0]


def printouts(man: dict) -> set[str]:
    """The electronic printouts of a case: the sources that carry the TESTHIS footer."""
    return {
        s["source_id"]
        for s in man["sources"]
        if s.get("origin_medium") == "electronic"
        and s.get("rendering") in ("printout", GRID_RENDERING)
    }


# D13: the kinds of key fact whose times must not appear in the manifest.
D13_KINDS = ("triage", "admission", "transfer", "death", "resuscitation")
D13_PATTERNS = ("T5", "T6", "T9")  # admission, transfer and death readings (style sheet 4.1)


def clock(value) -> str | None:
    """'H:MM' of a datetime (or of the time part of an ISO string), None for a date."""
    text = value.isoformat() if hasattr(value, "isoformat") else str(value)
    m = re.search(r"T(\d{2}):(\d{2})", text)
    return f"{int(m.group(1))}:{m.group(2)}" if m else None


def d13_times(key: dict) -> set[str]:
    """The admission, transfer and death times the key knows, as 'H:MM'."""
    found = set()
    for f in key["facts"]:
        if f["kind"] in D13_KINDS and f.get("effective"):
            found |= {clock(f["effective"].get(k)) for k in ("start", "end")}
    for t in key["time_disagreements"]:
        if t["pattern"] in D13_PATTERNS:
            found |= {clock(r["time"]) for r in t["readings"] if r.get("time")}
    found.discard(None)
    return found


def manifest_times(text: str) -> set[str]:
    """Every clock time written in a manifest, as 'H:MM' (not a UTC offset, not the bounds
    00:00 and 23:59 of a day-precision interval)."""
    times = {f"{int(h)}:{m}" for h, m in re.findall(r"(?<![\d:+])(\d{1,2}):(\d{2})(?![\d])", text)}
    return times - {"0:00", "23:59"}
