"""What a case's grid data must give under grid-parser-v1, computed from the data itself:
NEWS2 per column, the due rounds and gaps of each frequency spec (style sheet 3.2.9), and
the longest interval per parameter. The case's grid_data module calls these, so that the
cell content and the expected parse of key/grid-tables.yaml come from one data set.

NEWS2 is scored with the published RCP 2017 thresholds (scale 1). No scoring table is
copied into any document or procedure; this build-time helper only applies the numbers, and
NEWS2 scoring is not part of the app code.

Moved on 2026-10-27 (step 4f) from .ai/logs/poc/night-2026-10-27/04a-case1-tools/grids.py.
One change: ``longest_intervals`` gives no entry for a parameter measured in fewer than two
columns, as grid-parser-v1 documents (the old helper wrote 0).
"""

from datetime import datetime, timedelta

D = "—"  # U+2014, the printed empty cell


def dt(s: str) -> datetime:
    return datetime.strptime(s, "%d.%m.%Y %H:%M")  # noqa: DTZ007 (local wall-clock times)


def fmt(d: datetime) -> str:
    return f"{d.day:02d}.{d.month:02d}.{d.year} {d.hour}:{d.minute:02d}"


def news2(t, hr, sbp, rr, spo2, o2, avpu):
    """NEWS2 (RCP 2017, scale 1) from the elements that were measured; None leaves one out,
    as a nurse summing an incomplete round does."""
    s, parts = 0, {}

    def add(k, v):
        nonlocal s
        parts[k] = v
        s += v

    if rr is not None:
        add("rr", 3 if rr <= 8 else 1 if rr <= 11 else 0 if rr <= 20 else 2 if rr <= 24 else 3)
    if spo2 is not None:
        add("spo2", 3 if spo2 <= 91 else 2 if spo2 <= 93 else 1 if spo2 <= 95 else 0)
    add("o2", 2 if o2 else 0)
    if sbp is not None:
        add("sbp", 3 if sbp <= 90 else 2 if sbp <= 100 else 1 if sbp <= 110 else 0 if sbp <= 219 else 3)
    if hr is not None:
        add("hr", 3 if hr <= 40 else 1 if hr <= 50 else 0 if hr <= 90 else 1 if hr <= 110 else 2 if hr <= 130 else 3)
    add("avpu", 0 if avpu == "A" else 3)
    if t is not None:
        add("t", 3 if t <= 35.0 else 1 if t <= 36.0 else 0 if t <= 38.0 else 1 if t <= 39.0 else 2)
    return s, parts


def num(v: str) -> float | None:
    """A cell's current value as a number (after any correction brackets), or None for „—”."""
    return None if v == D else float(v.split("] ")[-1].replace(",", "."))


def due_rounds(specs, period, cols, measured_rows):
    """Due rounds, missed rounds and not_measured gaps of each spec (3.2.9), every end
    excluded. ``measured_rows`` maps a measurement label to its values per column."""
    p0, p1 = dt(period[0]), dt(period[1])
    filled = [any(measured_rows[label][i] != D for label in measured_rows) for i, _ in enumerate(cols)]
    res = {"missed_round": [], "not_measured": [], "due": []}
    for labels, n, od, do in specs:
        end = min(dt(do), p1) if do else p1
        t = dt(od)
        while t < end:
            if t >= p0:
                w1 = min(t + timedelta(minutes=n), end)
                inw = [i for i, c in enumerate(cols) if t <= c < w1]
                res["due"].append(fmt(t))
                if not any(filled[i] for i in inw):
                    before = [c for c in cols if c < t]
                    after = [c for c in cols if c >= w1]
                    every = f"co {n // 60} h" if n % 60 == 0 else f"co {n} min"
                    until = f" do {do}" if do else ""  # the spec as printed (case 2, C2a)
                    res["missed_round"].append(dict(
                        spec=f"{', '.join(labels)} {every} od {od}{until}", due=fmt(t),
                        window=[fmt(t), fmt(w1)], subtype="no_column" if not inw else "empty_column",
                        last_column_before=fmt(before[-1]) if before else None,
                        first_column_after=fmt(after[0]) if after else None))
                else:
                    for label in labels:
                        if all(measured_rows[label][i] == D for i in inw):
                            res["not_measured"].append(dict(
                                parameter=label, due=fmt(t), window=[fmt(t), fmt(w1)],
                                columns=[fmt(cols[i]) for i in inw]))
            t += timedelta(minutes=n)
    return res


def longest_interval(cols, values) -> int | None:
    """Minutes of the longest stretch between two consecutive measured columns, or None when
    fewer than two columns measure the parameter (grid-parser-v1 needs two)."""
    idx = [i for i, v in enumerate(values) if v != D]
    if len(idx) < 2:
        return None
    return max(int((cols[b] - cols[a]).total_seconds() // 60) for a, b in zip(idx, idx[1:]))


def longest_intervals(cols, measured_rows) -> dict[str, int]:
    found = {label: longest_interval(cols, v) for label, v in measured_rows.items()}
    return {label: minutes for label, minutes in found.items() if minutes is not None}
