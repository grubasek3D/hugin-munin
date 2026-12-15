"""The case: its controlled vocabularies, the input schema, the loader and the case model.

- ``values``: the provenance contract shared by input and model (``TimeStamp``, ``RoleRef``,
  ``TextSpan``, the provenance block ``Derived``).
- ``manifest``: the input schema, a case on disk (``CaseManifest``) and loaded
  (``CaseInput``).
- ``text``: how a source file becomes the text offsets are counted on.
- ``loader``: ``load_case``, which never reads ``key/``.
- ``canary``: markers in place of the ``${name}`` placeholders, for the egress test.
- ``model``: the case model (``Fact``, ``StaySegment``, ``PersonRef``, ``Gap``,
  ``Observation``, ``CandidateDeviation``, ``CaseModel``).
- ``candidates``: ``propose_candidate`` and ``add_candidates``, the tool's one way to make
  candidate deviations and add them to a case model, as proposals only (plan §1.7).
"""

from hugin.case.candidates import CandidateRefusedError, add_candidates, propose_candidate
from hugin.case.loader import CaseLoadError, load_case, read_manifest
from hugin.case.manifest import (
    CaseInput,
    CaseManifest,
    Source,
    SourceRelation,
    oversized_sources,
)
from hugin.case.model import (
    CandidateDeviation,
    CaseModel,
    Correction,
    Fact,
    FactLink,
    Gap,
    Observation,
    PersonRef,
    PersonRole,
    SourceStamp,
    StaySegment,
    source_stamps,
)
from hugin.case.values import (
    ByHuman,
    ByTool,
    CitedTimeStamp,
    Derived,
    ReviewDecision,
    RoleRef,
    TextSpan,
    TimeStamp,
)

__all__ = [
    "ByHuman",
    "ByTool",
    "CandidateDeviation",
    "CandidateRefusedError",
    "CaseInput",
    "CaseLoadError",
    "CaseManifest",
    "CaseModel",
    "CitedTimeStamp",
    "Correction",
    "Derived",
    "Fact",
    "FactLink",
    "Gap",
    "Observation",
    "PersonRef",
    "PersonRole",
    "ReviewDecision",
    "RoleRef",
    "Source",
    "SourceRelation",
    "SourceStamp",
    "StaySegment",
    "TextSpan",
    "TimeStamp",
    "add_candidates",
    "load_case",
    "oversized_sources",
    "propose_candidate",
    "read_manifest",
    "source_stamps",
]
