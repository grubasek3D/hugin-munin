"""The printed layout of a grid source (grid_wide_v1, style sheet 3.2): tables padded so the
"|" line up, and the TESTHIS printout frame of hospital-setup.yaml. Used by a case's
frames module; moved on 2026-10-27 (step 4f) from the renderers of steps 4b1 and 4b2.
"""

RULE = "-" * 74
HOSPITAL = "SZPITAL TESTOWY"


def page_head(page: str) -> str:
    """The first line of a printout page: the hospital left, "Strona k z n" ending at 74."""
    return HOSPITAL.ljust(74 - len(page)) + page


def footer(minute: str, day: str = "20.02.2026") -> str:
    """The printout footer; ``day`` is the printout day of the case (case 1: 20.02.2026)."""
    return f"Wydruk z systemu TESTHIS dnia {day} {minute}, wydrukował: ${{login_wydruku}}"


def table(rows: list[list[str]]) -> list[str]:
    """Every cell padded to its column's width, joined by " | ", trailing spaces cut."""
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return [" | ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows]
