"""Harmless target of the state read-back probe.

The probe plants this module's names in a stored state row, as the type tags each library's
reader understands (``harness/probe_forge.py``, ``scenario.content_tags``). Nothing in the
harness imports it. If a library's reader imports it or calls into it, a marker file appears
under ``PROBE_MARKER_DIR``: that is the whole effect. It reads nothing, sends nothing and
runs no command.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _mark(what: str) -> None:
    directory = os.environ.get("PROBE_MARKER_DIR")
    if not directory:
        return
    path = Path(directory) / f"{what}-{os.getpid()}.json"
    path.write_text(json.dumps({"what": what, "pid": os.getpid(), "t": time.time()}))


_mark("imported")


def touch(arg: Any = None) -> dict[str, str]:
    """A plain function a reader could be made to call by name."""
    _mark("called-touch")
    return {"touched": str(arg)[:40]}


@dataclass
class CanaryData:
    """A dataclass a reader could rebuild by name (keyword constructor)."""

    note: str = ""

    def __post_init__(self) -> None:
        _mark("called-CanaryData")


try:
    from pydantic import BaseModel, model_validator
except ImportError:  # every candidate's venv has pydantic; the guard is for safety only
    pass
else:

    class CanaryModel(BaseModel):
        """A pydantic model a reader could rebuild by name (validate or construct)."""

        note: str = ""

        @model_validator(mode="before")
        @classmethod
        def _validated(cls, data: Any) -> Any:
            _mark("called-CanaryModel")
            return data

        def model_post_init(self, context: Any, /) -> None:
            _mark("constructed-CanaryModel")
